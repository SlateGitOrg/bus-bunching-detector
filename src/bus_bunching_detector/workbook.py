"""Tableau workbook generated from a field registry.

The registry is the single source of truth for the calculated fields: the workbook writer
emits it, and ``validate`` checks the shipped file against it and against the exported CSVs.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from bus_bunching_detector.schema import CSV_FILES, datatype

DATA_DIRECTORY = "data"
WORKBOOK_VERSION = "18.1"
DASHBOARD_NAME = "Headway Dashboard"


@dataclass(frozen=True)
class CalcField:
    caption: str
    formula: str

    @property
    def name(self) -> str:
        """Stable internal name, shaped like Tableau's ``[Calculation_<digits>]``."""
        digest = int(hashlib.sha1(self.caption.encode()).hexdigest(), 16) % 10**15
        return f"[Calculation_{digest:015d}]"


EWT_FORMULA = (
    "SUM([sum_h_obs_sq]) / (2 * SUM([sum_h_obs])) - "
    "SUM([sum_h_sched_sq]) / (2 * SUM([sum_h_sched]))"
)
CALC_FIELDS: tuple[CalcField, ...] = (
    CalcField("SWT", "SUM([sum_h_sched_sq]) / (2 * SUM([sum_h_sched]))"),
    CalcField("AWT", "SUM([sum_h_obs_sq]) / (2 * SUM([sum_h_obs]))"),
    CalcField("EWT", EWT_FORMULA),
    CalcField(
        "Bunched Share",
        "IF SUM([n_headways]) > 0 THEN SUM([n_bunched]) / SUM([n_headways]) END",
    ),
    CalcField("OTP", "IF SUM([otp_n]) > 0 THEN SUM([otp_on_time]) / SUM([otp_n]) END"),
    CalcField("Early Share", "IF SUM([otp_n]) > 0 THEN SUM([otp_early]) / SUM([otp_n]) END"),
)
# Datasources that carry the summed columns and therefore the calculated fields.
CALC_DATASOURCES = ("stop_hour", "route_band")


def calcs_for(source: str) -> tuple[CalcField, ...]:
    return CALC_FIELDS if source in CALC_DATASOURCES else ()


def ds_name(source: str) -> str:
    return f"federated.{source}"


def _is_dimension(column: str) -> bool:
    return datatype(column) == "string"


# Geographic columns: Tableau needs the semantic role to treat them as coordinates, and the
# generated fields below to draw a map instead of a numeric scatter.
SEMANTIC_ROLES = {"lat": "[Geographical].[Latitude]", "lon": "[Geographical].[Longitude]"}
GENERATED_FIELDS = {"lat": "Latitude (generated)", "lon": "Longitude (generated)"}


def generated_names(source: str) -> set[str]:
    """Names of the generated geographic fields a datasource carries."""
    if all(c in CSV_FILES[source] for c in SEMANTIC_ROLES):
        return set(GENERATED_FIELDS.values())
    return set()


def _generated_el(column: str) -> ET.Element:
    return ET.Element(
        "column",
        {
            "datatype": "real",
            "name": f"[{GENERATED_FIELDS[column]}]",
            "role": "measure",
            "semantic-role": SEMANTIC_ROLES[column],
            "type": "quantitative",
            "user:auto-column": "numbers",
        },
    )


def _column_el(column: str) -> ET.Element:
    dtype = datatype(column)
    dim = _is_dimension(column)
    attrs = {
        "datatype": dtype,
        "name": f"[{column}]",
        "role": "dimension" if dim else "measure",
        "type": "nominal" if dim else "quantitative",
    }
    if column in SEMANTIC_ROLES:
        attrs["semantic-role"] = SEMANTIC_ROLES[column]
    return ET.Element("column", dict(sorted(attrs.items())))


def _datasource(source: str) -> ET.Element:
    csv = f"{source}.csv"
    ds = ET.Element(
        "datasource",
        {"caption": source, "inline": "true", "name": ds_name(source), "version": WORKBOOK_VERSION},
    )
    conn = ET.SubElement(ds, "connection", {"class": "federated"})
    named = ET.SubElement(ET.SubElement(conn, "named-connections"), "named-connection")
    named.set("caption", DATA_DIRECTORY)
    named.set("name", f"textscan.{source}")
    ET.SubElement(
        named,
        "connection",
        {
            "class": "textscan",
            "directory": DATA_DIRECTORY,
            "filename": csv,
            "password": "",
            "server": "",
        },
    )
    relation = ET.SubElement(
        conn,
        "relation",
        {
            "connection": f"textscan.{source}",
            "name": csv,
            "table": f"[{source}#csv]",
            "type": "table",
        },
    )
    cols = ET.SubElement(
        relation,
        "columns",
        {"character-set": "UTF-8", "header": "yes", "locale": "en_US", "separator": ","},
    )
    for i, column in enumerate(CSV_FILES[source]):
        ET.SubElement(
            cols, "column", {"datatype": datatype(column), "name": column, "ordinal": str(i)}
        )
    for column in CSV_FILES[source]:
        ds.append(_column_el(column))
    if generated_names(source):
        for column in SEMANTIC_ROLES:
            ds.append(_generated_el(column))
    for calc in calcs_for(source):
        el = ET.SubElement(
            ds,
            "column",
            {
                "caption": calc.caption,
                "datatype": "real",
                "name": calc.name,
                "role": "measure",
                "type": "quantitative",
            },
        )
        ET.SubElement(el, "calculation", {"class": "tableau", "formula": calc.formula})
    return ds


class _Sheet:
    """Builds one worksheet and its datasource dependencies."""

    def __init__(self, name: str, source: str):
        self.name = name
        self.source = source
        self.columns: dict[str, ET.Element] = {}
        self.instances: dict[str, ET.Element] = {}

    def field(self, column: str, derivation: str = "None") -> str:
        """Register a column instance and return its ``[datasource].[instance]`` reference."""
        if column in GENERATED_FIELDS.values():
            key = next(k for k, v in GENERATED_FIELDS.items() if v == column)
            self.columns[f"[{column}]"] = _generated_el(key)
            return f"[{ds_name(self.source)}].[{column}]"
        calc = next((c for c in calcs_for(self.source) if c.caption == column), None)
        internal = calc.name if calc else f"[{column}]"
        key = internal.strip("[]")
        if calc:
            dim = False
            derivation = "User"
            self.columns[internal] = ET.Element(
                "column",
                {
                    "caption": calc.caption,
                    "datatype": "real",
                    "name": internal,
                    "role": "measure",
                    "type": "quantitative",
                },
            )
        else:
            dim = _is_dimension(column)
            self.columns[internal] = _column_el(column)
        prefix = {"None": "none", "User": "usr", "Sum": "sum"}[derivation]
        suffix = "nk" if dim else "qk"
        name = f"[{prefix}:{key}:{suffix}]"
        self.instances[name] = ET.Element(
            "column-instance",
            {
                "column": internal,
                "derivation": derivation,
                "name": name,
                "pivot": "key",
                "type": "nominal" if dim else "quantitative",
            },
        )
        return f"[{ds_name(self.source)}].{name}"

    def build(
        self,
        mark: str,
        columns: str,
        rows: str,
        encodings: list[tuple[str, str]],
        filters: list[tuple[str, str]],
    ) -> ET.Element:
        ws = ET.Element("worksheet", {"name": self.name})
        table = ET.SubElement(ws, "table")
        view = ET.SubElement(table, "view")
        sources = ET.SubElement(view, "datasources")
        ET.SubElement(sources, "datasource", {"caption": self.source, "name": ds_name(self.source)})
        deps = ET.SubElement(view, "datasource-dependencies", {"datasource": ds_name(self.source)})
        for el in [*self.columns.values(), *self.instances.values()]:
            deps.append(el)
        for ref, member in filters:
            flt = ET.SubElement(view, "filter", {"class": "categorical", "column": ref})
            ET.SubElement(
                flt,
                "groupfilter",
                {
                    "function": "member",
                    "level": ref.split("].", 1)[1],
                    "member": member,
                    "user:ui-domain": "database",
                    "user:ui-enumeration": "inclusive",
                    "user:ui-marker": "enumerate",
                },
            )
        ET.SubElement(table, "style")
        panes = ET.SubElement(table, "panes")
        pane = ET.SubElement(
            panes, "pane", {"selection-relaxation-option": "selection-relaxation-allow"}
        )
        ET.SubElement(ET.SubElement(pane, "view"), "breakdown", {"value": "auto"})
        ET.SubElement(pane, "mark", {"class": mark})
        enc = ET.SubElement(pane, "encodings")
        for kind, ref in encodings:
            ET.SubElement(enc, kind, {"column": ref})
        ET.SubElement(table, "rows").text = rows
        ET.SubElement(table, "cols").text = columns
        return ws


def _quoted(value: str) -> str:
    return f'"{value}"'


def _marey() -> ET.Element:
    s = _Sheet("Marey Diagram", "marey")
    cols = s.field("observed_dep")
    rows = s.field("cum_dist_m")
    path = s.field("stop_seq")
    detail = s.field("trip_id")
    return s.build("Line", cols, rows, [("path", path), ("lod", detail)], [])


def _ewt_by_stop() -> ET.Element:
    s = _Sheet("EWT by Stop", "stop_hour")
    cols = s.field("stop_seq")
    rows = s.field("EWT")
    filters = [
        (s.field("route"), _quoted("12")),
        (s.field("direction"), _quoted("outbound")),
        (s.field("band"), _quoted("PM peak")),
        (s.field("freq_class"), _quoted("high")),
    ]
    return s.build("Bar", cols, rows, [], filters)


def _otp_vs_ewt() -> ET.Element:
    s = _Sheet("OTP against EWT by Route", "route_band")
    cols = s.field("OTP")
    rows = s.field("EWT")
    detail = s.field("route")
    direction = s.field("direction")
    filters = [
        (s.field("band"), _quoted("PM peak")),
        (s.field("freq_class"), _quoted("high")),
    ]
    return s.build("Circle", cols, rows, [("lod", detail), ("lod", direction)], filters)


def _onset_map() -> ET.Element:
    s = _Sheet("Onset Map", "onset")
    cols = s.field(GENERATED_FIELDS["lon"])
    rows = s.field(GENERATED_FIELDS["lat"])
    detail = s.field("route")
    color = s.field("band")
    found = s.field("onset_found")
    filters = [(found, "1")]
    return s.build("Circle", cols, rows, [("lod", detail), ("color", color)], filters)


SHEETS = (_marey, _ewt_by_stop, _otp_vs_ewt, _onset_map)


def _dashboard(sheet_names: list[str]) -> ET.Element:
    dash = ET.Element("dashboard", {"name": DASHBOARD_NAME})
    ET.SubElement(dash, "style")
    ET.SubElement(
        dash,
        "size",
        {"maxheight": "900", "maxwidth": "1400", "minheight": "900", "minwidth": "1400"},
    )
    zones = ET.SubElement(dash, "zones")
    root = ET.SubElement(
        zones,
        "zone",
        {"h": "100000", "id": "1", "type-v2": "layout-basic", "w": "100000", "x": "0", "y": "0"},
    )
    cells = [(0, 0), (50000, 0), (0, 50000), (50000, 50000)]
    for i, (name, (x, y)) in enumerate(zip(sheet_names, cells, strict=True)):
        ET.SubElement(
            root,
            "zone",
            {"h": "50000", "id": str(i + 2), "name": name, "w": "50000", "x": str(x), "y": str(y)},
        )
    return dash


def build_workbook() -> ET.Element:
    wb = ET.Element(
        "workbook",
        {
            "original-version": WORKBOOK_VERSION,
            "source-platform": "win",
            "version": WORKBOOK_VERSION,
            "xmlns:user": "http://www.tableausoftware.com/xml/user",
        },
    )
    ET.SubElement(wb, "preferences")
    sources = ET.SubElement(wb, "datasources")
    for source in CSV_FILES:
        sources.append(_datasource(source))
    sheets = ET.SubElement(wb, "worksheets")
    names = []
    for make in SHEETS:
        ws = make()
        names.append(ws.get("name", ""))
        sheets.append(ws)
    ET.SubElement(wb, "dashboards").append(_dashboard(names))
    windows = ET.SubElement(wb, "windows")
    for name in [*names, DASHBOARD_NAME]:
        window = ET.SubElement(
            windows,
            "window",
            {"class": "dashboard" if name == DASHBOARD_NAME else "worksheet", "name": name},
        )
        ET.SubElement(window, "cards")
    return wb


def workbook_xml() -> str:
    root = build_workbook()
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return "<?xml version='1.0' encoding='utf-8' ?>\n\n" + body + "\n"


def write_workbook(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(workbook_xml(), encoding="utf-8")
