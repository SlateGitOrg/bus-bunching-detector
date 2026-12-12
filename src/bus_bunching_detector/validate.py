"""Static validation of the Tableau workbook against the registry and the exported CSVs."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bus_bunching_detector import calc as calc_mod
from bus_bunching_detector.metrics import reference_calcs
from bus_bunching_detector.workbook import (
    GENERATED_FIELDS,
    SEMANTIC_ROLES,
    calcs_for,
    generated_names,
)

REF = re.compile(r"\[([^\]]+)\]\.\[([^\]]+)\]")
TOLERANCE = 1e-9
MAREY_SHEET = "Marey Diagram"


@dataclass
class Report:
    errors: list[str]
    checked: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors


def _source_key(ds: ET.Element) -> str:
    return ds.get("name", "").removeprefix("federated.")


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))


def _levels(df: pd.DataFrame, source: str) -> list[tuple[str, pd.DataFrame]]:
    """Groups the calculations are evaluated on: stop, route and network level."""
    groups: list[tuple[str, pd.DataFrame]] = [("network", df)]
    for route, part in df.groupby("route"):
        groups.append((f"route {route}", part))
    if source == "stop_hour":
        for (route, direction, seq), part in df.groupby(["route", "direction", "stop_seq"]):
            groups.append((f"stop {route} {direction} {seq}", part))
    else:
        for (route, direction, band), part in df.groupby(["route", "direction", "band"]):
            groups.append((f"{route} {direction} {band}", part))
    return groups


def validate_workbook(workbook: Path, data_dir: Path | None = None) -> Report:
    errors: list[str] = []
    checked: list[str] = []
    try:
        root = ET.parse(workbook).getroot()
    except (ET.ParseError, OSError) as exc:
        return Report([f"cannot parse {workbook}: {exc}"], [])
    checked.append("XML parses")

    fields_by_source: dict[str, set[str]] = {}
    for ds in root.findall("./datasources/datasource"):
        key = _source_key(ds)
        conn = ds.find(".//connection[@class='textscan']")
        if conn is None:
            errors.append(f"datasource {key}: no textscan connection")
            continue
        directory, filename = conn.get("directory", ""), conn.get("filename", "")
        if Path(directory).is_absolute():
            errors.append(f"datasource {key}: directory {directory!r} is not relative")
        base = data_dir if data_dir is not None else workbook.parent / directory
        csv_path = base / filename
        if not csv_path.is_file():
            errors.append(f"datasource {key}: {csv_path} does not exist")
            continue
        before = len(errors)
        header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        declared = [c.get("name", "") for c in ds.findall(".//relation/columns/column")]
        for name in declared:
            if name not in header:
                errors.append(f"{filename}: column '{name}' declared in the workbook is missing")
        for name in header:
            if name not in declared:
                errors.append(f"{filename}: column '{name}' is not declared in the workbook")
        calcs = {
            c.get("name", ""): c for c in ds.findall("column") if c.find("calculation") is not None
        }
        names = set(header)
        for internal, col in calcs.items():
            names.add(internal.strip("[]"))
            names.add(col.get("caption", ""))
        fields_by_source[key] = names | {n.strip("[]") for n in calcs} | generated_names(key)
        _check_geo_columns(key, ds, header, errors)
        _check_calcs(key, ds, calcs, names, errors)
        checked.append(f"datasource {key}: {len(header)} columns, {len(calcs)} calculations")
        if calcs and len(errors) == before:
            _check_values(key, csv_path, calcs, errors, checked)

    sheets = {w.get("name", ""): w for w in root.findall("./worksheets/worksheet")}
    for name, ws in sheets.items():
        _check_worksheet(name, ws, root, fields_by_source, errors)
    checked.append(f"{len(sheets)} worksheets")
    for zone in root.findall("./dashboards/dashboard//zone[@name]"):
        if zone.get("name") not in sheets:
            errors.append(f"dashboard zone {zone.get('name')!r} is not a worksheet")
    marey = sheets.get(MAREY_SHEET)
    if marey is None:
        errors.append(f"worksheet {MAREY_SHEET!r} is missing")
    else:
        path = marey.find(".//encodings/path")
        if path is None or ":stop_seq:" not in path.get("column", ""):
            errors.append(f"{MAREY_SHEET}: the path field must be stop_seq")
    return Report(errors, checked)


def _check_calcs(key, ds, calcs, names, errors) -> None:
    registry = {c.caption: c for c in calcs_for(key)}
    captions = {c.get("caption", ""): c for c in calcs.values()}
    for caption in registry:
        if caption not in captions:
            errors.append(f"datasource {key}: calculation '{caption}' from the registry is missing")
    for caption, col in captions.items():
        formula = col.find("calculation").get("formula", "")  # type: ignore[union-attr]
        if caption not in registry:
            errors.append(f"datasource {key}: calculation '{caption}' is not in the registry")
        elif registry[caption].formula != formula:
            errors.append(f"datasource {key}: formula of '{caption}' differs from the registry")
        try:
            refs = calc_mod.field_refs(calc_mod.parse(formula))
        except calc_mod.CalcError as exc:
            errors.append(f"datasource {key}: calculation '{caption}': {exc}")
            continue
        for ref in sorted(refs):
            if ref not in names:
                errors.append(
                    f"datasource {key}: [{ref}] in calculation '{caption}' is not a CSV column "
                    "or a calculation"
                )


def _check_values(key, csv_path, calcs, errors, checked) -> None:
    df = pd.read_csv(csv_path, dtype={"route": str})
    by_name = {c.get("name", "").strip("[]"): c for c in calcs.values()}
    by_name.update({c.get("caption", ""): c for c in calcs.values()})

    def lookup(name: str):
        col = by_name.get(name.strip("[]"))
        return None if col is None else calc_mod.parse(col.find("calculation").get("formula", ""))

    columns = {c: df[c].to_numpy() for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    compared = 0
    for level, part in _levels(df, key):
        cols = {c: part[c].to_numpy() for c in columns}
        expected = reference_calcs(part)
        for caption, col in ((c.get("caption", ""), c) for c in calcs.values()):
            node = calc_mod.parse(col.find("calculation").get("formula", ""))  # type: ignore[union-attr]
            got = calc_mod.evaluate(node, cols, lookup)
            want = expected.get(caption)
            compared += 1
            if not _close(got, want):
                errors.append(f"{key}: '{caption}' at {level} is {got}, Python gives {want}")
    checked.append(f"datasource {key}: {compared} workbook-versus-Python comparisons")


def _check_geo_columns(key, ds, header, errors) -> None:
    """lat/lon must carry their geographic role and generated fields, or no map can be drawn."""
    if not all(c in header for c in SEMANTIC_ROLES):
        return
    by_name = {c.get("name", ""): c for c in ds.findall("column")}
    for column, role in SEMANTIC_ROLES.items():
        el = by_name.get(f"[{column}]")
        if el is None or el.get("semantic-role") != role:
            errors.append(f"datasource {key}: [{column}] must have semantic-role {role}")
        gen = by_name.get(f"[{GENERATED_FIELDS[column]}]")
        if gen is None or gen.get("semantic-role") != role:
            errors.append(f"datasource {key}: generated field [{GENERATED_FIELDS[column]}] missing")


def _check_map(name, ws, errors) -> None:
    """A worksheet that draws lat/lon must use the generated fields, not plain measures."""
    shelves = " ".join((e.text or "") for tag in ("rows", "cols") for e in ws.findall(f".//{tag}"))
    plain = [c for c in SEMANTIC_ROLES if re.search(rf"\[[^\]]*:{c}:qk\]", shelves)]
    for column in plain:
        errors.append(f"{name}: [{column}] is a plain measure on rows/cols, not a map field")
    used = {g for g in GENERATED_FIELDS.values() if f"[{g}]" in shelves}
    if used and used != set(GENERATED_FIELDS.values()):
        errors.append(f"{name}: a map needs both the latitude and longitude generated fields")


def _check_worksheet(name, ws, root, fields_by_source, errors) -> None:
    _check_map(name, ws, errors)
    sources = {d.get("name", "") for d in root.findall("./datasources/datasource")}
    instances: dict[str, set[str]] = {}
    for dep in ws.findall(".//datasource-dependencies"):
        ds = dep.get("datasource", "")
        if ds not in sources:
            errors.append(f"{name}: dependency on unknown datasource {ds!r}")
            continue
        valid = fields_by_source.get(ds.removeprefix("federated."), set())
        for col in dep.findall("column"):
            if col.get("name", "").strip("[]") not in valid:
                errors.append(f"{name}: field {col.get('name')} does not exist in {ds}")
        found = instances.setdefault(ds, set())
        for inst in dep.findall("column-instance"):
            found.add(inst.get("name", ""))
            if inst.get("column", "").strip("[]") not in valid:
                errors.append(f"{name}: instance {inst.get('name')} uses a missing field")
    texts = [e.text or "" for e in ws.findall(".//rows")] + [
        e.text or "" for e in ws.findall(".//cols")
    ]
    texts += [e.get("column", "") for e in ws.findall(".//encodings/*")]
    texts += [e.get("column", "") for e in ws.findall(".//filter")]
    generated = {f"[{g}]" for g in GENERATED_FIELDS.values()}
    for text in texts:
        for ds, inst in REF.findall(text):
            if f"[{inst}]" in generated:
                continue
            if f"[{inst}]" not in instances.get(ds, set()):
                errors.append(f"{name}: [{ds}].[{inst}] has no matching column instance")
