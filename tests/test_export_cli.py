import json
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from bus_bunching_detector import export
from bus_bunching_detector.cli import app
from bus_bunching_detector.render import render_marey
from bus_bunching_detector.schema import CSV_FILES
from bus_bunching_detector.validate import validate_workbook
from conftest import plain, run_pipeline

runner = CliRunner()


def test_exported_csvs_have_the_documented_columns_and_stay_small(exported):
    total = 0
    for name, columns in CSV_FILES.items():
        path = exported / "data" / f"{name}.csv"
        assert pd.read_csv(path, nrows=0).columns.tolist() == columns
        total += path.stat().st_size
    assert total < 1_000_000


def test_export_carries_sums_not_ratios(exported):
    header = pd.read_csv(exported / "data" / "stop_hour.csv", nrows=0).columns
    assert {"sum_h_obs", "sum_h_obs_sq", "sum_h_sched", "sum_h_sched_sq"} <= set(header)
    assert not {"ewt", "awt", "swt", "EWT"} & set(header)


def test_marey_export_is_route_12_pm_peak_of_one_day(exported, pipe):
    marey = pd.read_csv(exported / "data" / "marey.csv", dtype={"trip_id": str})
    assert marey["trip_id"].str.startswith("d0-12-O-").all()
    assert marey["stop_seq"].max() == 32
    assert marey["interpolated"].isin([0, 1]).all()
    assert marey["interpolated"].sum() > 0  # the diagram marks its filled events
    assert (marey["interpolated"] == 1).sum() < len(marey)
    first = marey.groupby("trip_id")["observed_dep"].min()
    assert first.between(14 * 3600, 19 * 3600).all()
    assert len(marey["trip_id"].unique()) >= 15


def test_same_seed_gives_byte_identical_exports(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        export.export_tableau(run_pipeline(3, 1).tables(), out)
    for name in [*(f"data/{n}.csv" for n in CSV_FILES), "Headways.twb"]:
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_render_is_a_small_png(exported, tmp_path):
    marey = pd.read_csv(exported / "data" / "marey.csv")
    out = tmp_path / "marey.png"
    render_marey(marey, out, onset_distance_m=7000.0)
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) < 200_000


def run(args, cwd=None):
    result = runner.invoke(app, args, catch_exceptions=False)
    return result.exit_code, plain(result.output)


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("COLUMNS", "80")
    work, out = tmp_path / "work", tmp_path / "tableau"
    code, text = run(["generate", "--seed", "5", "--days", "1", "--work", str(work)])
    assert code == 0 and "raw events for 1 days" in text
    truth = json.loads((work / "raw" / "truth.json").read_text())
    code, text = run(["clean", "--work", str(work)])
    assert code == 0 and f"duplicate {truth['faults']['duplicates']}" in text
    assert run(["headways", "--work", str(work)])[0] == 0
    code, text = run(["metrics", "--work", str(work), "--route", "12"])
    assert code == 0 and "12 outbound PM peak high" in text and "high-frequency network:" in text
    code, text = run(["onset", "--work", str(work), "--route", "12"])
    assert code == 0 and "12 outbound PM peak onset" in text
    code, text = run(["export", "--work", str(work), "--out", str(out)])
    assert code == 0 and "stop_hour.csv" in text
    png = tmp_path / "m.png"
    assert run(["render", "--data", str(out / "data"), "--out", str(png)])[0] == 0 and png.exists()
    code, text = run(["validate-twb", str(out / "Headways.twb")])
    assert code == 0 and "workbook is valid" in text


def test_cli_validate_twb_exits_nonzero_on_a_bad_workbook(exported, tmp_path):
    bad = tmp_path / "t"
    bad.mkdir()
    (bad / "Headways.twb").write_text((exported / "Headways.twb").read_text(), encoding="utf-8")
    result = runner.invoke(app, ["validate-twb", str(bad / "Headways.twb")])
    assert result.exit_code == 1 and "FAIL" in plain(result.output)


SHIPPED = Path(__file__).resolve().parents[1] / "tableau"


def test_shipped_csvs_match_the_documented_schema():
    for name, columns in CSV_FILES.items():
        assert pd.read_csv(SHIPPED / "data" / f"{name}.csv", nrows=0).columns.tolist() == columns


def test_shipped_tableau_files_are_the_seed_42_five_day_export(tmp_path):
    """The committed CSVs and workbook are exactly what the documented commands produce."""
    export.export_tableau(run_pipeline(42, 5).tables(), tmp_path)
    for name in [*(f"data/{n}.csv" for n in CSV_FILES), "Headways.twb"]:
        assert (SHIPPED / name).read_bytes() == (tmp_path / name).read_bytes(), name


def test_shipped_workbook_validates_against_the_shipped_csvs():
    report = validate_workbook(SHIPPED / "Headways.twb")
    assert report.errors == [] and report.ok
