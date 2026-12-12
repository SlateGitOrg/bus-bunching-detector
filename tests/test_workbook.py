import shutil
import xml.etree.ElementTree as ET

import pandas as pd
import pytest

from bus_bunching_detector import calc, metrics, workbook
from bus_bunching_detector.validate import validate_workbook

TWB = "Headways.twb"


def copy_export(exported, tmp_path):
    target = tmp_path / "tableau"
    shutil.copytree(exported, target)
    return target


def test_shipped_workbook_validates(exported):
    report = validate_workbook(exported / TWB)
    assert report.ok, report.errors
    assert any("workbook-versus-Python" in line for line in report.checked)


def test_repository_workbook_matches_the_generator():
    from pathlib import Path

    shipped = Path(__file__).resolve().parents[1] / "tableau" / TWB
    assert shipped.read_text(encoding="utf-8") == workbook.workbook_xml()


def test_renamed_csv_column_fails_naming_the_column(exported, tmp_path):
    target = copy_export(exported, tmp_path)
    path = target / "data" / "stop_hour.csv"
    text = path.read_text(encoding="utf-8")
    header, rest = text.split("\n", 1)
    header = header.replace("sum_h_obs_sq", "sum_h_obs_squared")
    path.write_text(header + "\n" + rest, encoding="utf-8")
    report = validate_workbook(target / TWB)
    assert not report.ok
    joined = "\n".join(report.errors)
    assert "sum_h_obs_sq" in joined and "stop_hour.csv" in joined


def test_missing_csv_is_reported(exported, tmp_path):
    target = copy_export(exported, tmp_path)
    (target / "data" / "marey.csv").unlink()
    assert any("marey.csv" in e for e in validate_workbook(target / TWB).errors)


def test_changed_formula_is_caught(exported, tmp_path):
    target = copy_export(exported, tmp_path)
    path = target / TWB
    text = path.read_text(encoding="utf-8").replace(
        "SUM([sum_h_obs_sq]) / (2 * SUM([sum_h_obs])) - ",
        "SUM([sum_h_obs_sq]) / SUM([sum_h_obs]) - ",
    )
    path.write_text(text, encoding="utf-8")
    errors = "\n".join(validate_workbook(path).errors)
    assert "'EWT'" in errors


def test_unresolved_field_in_a_calculation_is_caught(exported, tmp_path):
    target = copy_export(exported, tmp_path)
    path = target / TWB
    path.write_text(
        path.read_text(encoding="utf-8").replace("[n_bunched]", "[n_clumped]"), encoding="utf-8"
    )
    assert any("[n_clumped]" in e for e in validate_workbook(path).errors)


def test_renamed_caption_differs_from_registry(exported, tmp_path):
    target = copy_export(exported, tmp_path)
    path = target / TWB
    path.write_text(
        path.read_text(encoding="utf-8").replace('caption="Early Share"', 'caption="Early %"'),
        encoding="utf-8",
    )
    errors = "\n".join(validate_workbook(path).errors)
    assert "Early Share" in errors and "Early %" in errors


def test_broken_xml_is_reported(tmp_path):
    bad = tmp_path / "bad.twb"
    bad.write_text("<workbook><datasources>", encoding="utf-8")
    assert not validate_workbook(bad).ok


def test_marey_path_field_is_stop_seq(exported):
    root = ET.parse(exported / TWB).getroot()
    sheet = next(
        w for w in root.findall("./worksheets/worksheet") if w.get("name") == "Marey Diagram"
    )
    assert sheet.find(".//encodings/path").get("column").endswith("[none:stop_seq:qk]")
    assert sheet.find(".//mark").get("class") == "Line"
    assert sheet.find(".//encodings/lod").get("column").endswith("[none:trip_id:nk]")
    assert sheet.find("table/cols").text.endswith("[none:observed_dep:qk]")
    assert sheet.find("table/rows").text.endswith("[none:cum_dist_m:qk]")


def test_workbook_uses_relative_textscan_directories(exported):
    root = ET.parse(exported / TWB).getroot()
    conns = root.findall(".//connection[@class='textscan']")
    assert len(conns) == 4
    assert {c.get("directory") for c in conns} == {"data"}


def test_registry_ewt_formula_is_the_specified_one():
    formulas = {c.caption: c.formula for c in workbook.CALC_FIELDS}
    assert formulas["EWT"] == (
        "SUM([sum_h_obs_sq]) / (2 * SUM([sum_h_obs])) - "
        "SUM([sum_h_sched_sq]) / (2 * SUM([sum_h_sched]))"
    )
    assert [c.caption for c in workbook.CALC_FIELDS] == [
        "SWT", "AWT", "EWT", "Bunched Share", "OTP", "Early Share"
    ]  # fmt: skip


def test_evaluator_reproduces_the_ratio_of_sums_example():
    ewt = next(c for c in workbook.CALC_FIELDS if c.caption == "EWT")
    node = calc.parse(ewt.formula)
    cols = {
        "sum_h_obs": [30.0, 60.0], "sum_h_obs_sq": [150.0, 1400.0],
        "sum_h_sched": [30.0, 60.0], "sum_h_sched_sq": [150.0, 1200.0],
    }  # fmt: skip
    arrays = {k: pd.Series(v).to_numpy() for k, v in cols.items()}
    assert calc.evaluate(node, {k: v[:1] for k, v in arrays.items()}) == pytest.approx(0.0)
    assert calc.evaluate(node, {k: v[1:] for k, v in arrays.items()}) == pytest.approx(
        1.667, abs=1e-3
    )
    assert calc.evaluate(node, arrays) == pytest.approx(1.111, abs=1e-3)


def test_workbook_route_and_network_ewt_equal_python(exported, pipe):
    root = ET.parse(exported / TWB).getroot()
    ds = next(
        d for d in root.findall("./datasources/datasource") if d.get("caption") == "stop_hour"
    )
    formula = next(
        c.find("calculation").get("formula")
        for c in ds.findall("column")
        if c.get("caption") == "EWT"
    )
    node = calc.parse(formula)
    sh = pipe.stop_hour
    numeric = {c: sh[c].to_numpy() for c in metrics.SUM_COLUMNS}
    assert calc.evaluate(node, numeric) == pytest.approx(metrics.reference_calcs(sh)["EWT"])
    r12 = sh[sh["route"] == "12"]
    got = calc.evaluate(node, {c: r12[c].to_numpy() for c in metrics.SUM_COLUMNS})
    assert got == pytest.approx(metrics.reference_calcs(r12)["EWT"])


def test_onset_map_uses_geographic_fields(exported):
    root = ET.parse(exported / TWB).getroot()
    sheet = next(w for w in root.findall("./worksheets/worksheet") if w.get("name") == "Onset Map")
    assert sheet.find("table/cols").text.endswith("[Longitude (generated)]")
    assert sheet.find("table/rows").text.endswith("[Latitude (generated)]")
    assert sheet.find(".//mark").get("class") == "Circle"
    ds = next(d for d in root.findall("./datasources/datasource") if d.get("caption") == "onset")
    roles = {c.get("name"): c.get("semantic-role") for c in ds.findall("column")}
    assert roles["[lat]"] == "[Geographical].[Latitude]"
    assert roles["[lon]"] == "[Geographical].[Longitude]"
    assert roles["[Latitude (generated)]"] == "[Geographical].[Latitude]"
    assert roles["[Longitude (generated)]"] == "[Geographical].[Longitude]"


def test_plain_measure_map_is_rejected(exported, tmp_path):
    target = copy_export(exported, tmp_path)
    path = target / TWB
    text = path.read_text(encoding="utf-8")
    text = text.replace("[Longitude (generated)]</cols>", "[none:lon:qk]</cols>")
    path.write_text(text, encoding="utf-8")
    errors = "\n".join(validate_workbook(path).errors)
    assert "[lon] is a plain measure" in errors


def test_missing_semantic_role_is_rejected(exported, tmp_path):
    target = copy_export(exported, tmp_path)
    path = target / TWB
    text = path.read_text(encoding="utf-8").replace(
        'semantic-role="[Geographical].[Latitude]" ', ""
    )
    path.write_text(text, encoding="utf-8")
    errors = "\n".join(validate_workbook(path).errors)
    assert "semantic-role" in errors
