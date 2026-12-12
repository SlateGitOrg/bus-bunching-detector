"""Command line interface: generate, clean, headways, metrics, onset, export, render, validate."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from bus_bunching_detector import clean as clean_mod
from bus_bunching_detector import export as export_mod
from bus_bunching_detector import headways as hw_mod
from bus_bunching_detector import metrics as metrics_mod
from bus_bunching_detector import onset as onset_mod
from bus_bunching_detector import synth
from bus_bunching_detector.render import render_marey
from bus_bunching_detector.validate import validate_workbook

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Bus headway analytics: excess wait time, bunching onset and a Tableau workbook.",
)

Work = Annotated[Path, typer.Option("--work", help="Working directory for intermediate files.")]
Routes = Annotated[
    list[str] | None, typer.Option("--route", help="Only show this route (repeatable).")
]
STR_COLS = {
    "route": str,
    "direction": str,
    "stop_id": str,
    "trip_id": str,
    "prev_trip_id": str,
    "vehicle_id": str,
    "band": str,
    "freq_class": str,
    "status": str,
}


def table(df: pd.DataFrame, columns: list[str], formats: dict[str, str] | None = None) -> str:
    """Plain, aligned text table."""
    formats = formats or {}
    rows = [[c for c in columns]]
    for rec in df[columns].itertuples(index=False):
        row = []
        for col, value in zip(columns, rec, strict=True):
            if isinstance(value, float) and pd.isna(value):
                row.append("-")
            elif col in formats and value != "":
                row.append(format(value, formats[col]))
            else:
                row.append(str(value))
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(columns))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows
    )


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=STR_COLS)


@app.command()
def generate(
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    days: Annotated[int, typer.Option(min=1, help="Number of weekdays.")] = 5,
    work: Work = Path(".tmp/work"),
) -> None:
    """Write synthetic stops, raw AVL events and truth.json."""
    data = synth.generate(seed, days)
    synth.write_dataset(data, work / "raw")
    typer.echo(f"wrote {len(data.events)} raw events for {days} days to {work / 'raw'}")


@app.command()
def clean(work: Work = Path(".tmp/work")) -> None:
    """Drop duplicates and backwards events, interpolate short gaps, write the ledger."""
    stops, events = synth.read_dataset(work / "raw")
    cleaned, ledger = clean_mod.clean_events(events, stops)
    out = work / "clean"
    out.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out / "events.csv", index=False)
    ledger.to_csv(out / "ledger.csv", index=False)
    typer.echo("cleaning ledger")
    typer.echo(table(ledger, ["reason", "count"]))


@app.command()
def headways(work: Work = Path(".tmp/work")) -> None:
    """Build observed and scheduled headways; unknown events are never bridged."""
    cleaned = read(work / "clean" / "events.csv")
    result = hw_mod.build_headways(cleaned)
    out = work / "headways"
    out.mkdir(parents=True, exist_ok=True)
    result.observed.to_csv(out / "observed.csv", index=False)
    result.scheduled.to_csv(out / "scheduled.csv", index=False)
    typer.echo(f"observed headways:  {len(result.observed)}")
    typer.echo(f"scheduled headways: {len(result.scheduled)}")


def _filter(df: pd.DataFrame, routes: list[str] | None) -> pd.DataFrame:
    return df if not routes else df[df["route"].isin(routes)]


@app.command()
def metrics(
    work: Work = Path(".tmp/work"),
    early_min: Annotated[
        float, typer.Option(help="Timepoint departures earlier than this are early.")
    ] = 1.0,
    late_min: Annotated[
        float, typer.Option(help="Timepoint departures later than this are late.")
    ] = 5.0,
    route: Routes = None,
) -> None:
    """Compute stop-hour and route-band tables; print route, band, OTP, EWT and bunching."""
    cleaned = read(work / "clean" / "events.csv")
    result = hw_mod.Headways(
        observed=read(work / "headways" / "observed.csv"),
        scheduled=read(work / "headways" / "scheduled.csv"),
    )
    stop_hour = metrics_mod.stop_hour_table(cleaned, result, early_min * 60, late_min * 60)
    route_band = metrics_mod.route_band_table(stop_hour)
    out = work / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    stop_hour.to_csv(out / "stop_hour.csv", index=False)
    route_band.to_csv(out / "route_band.csv", index=False)
    shown = _filter(metrics_mod.with_metrics(route_band), route)
    shown = shown.assign(otp=shown["otp"] * 100, bunched=shown["bunched_share"] * 100)
    typer.echo(
        table(
            shown,
            ["route", "direction", "band", "freq_class", "otp", "ewt", "bunched"],
            {"otp": ".1f", "ewt": ".2f", "bunched": ".1f"},
        )
    )
    typer.echo("")
    typer.echo(
        "OTP and bunched are percentages, EWT is minutes; bunched = headway < 0.5 x schedule."
    )
    net = metrics_mod.network_by_band(route_band)
    typer.echo("high-frequency network:")
    typer.echo(table(net, ["band", "ewt"], {"ewt": ".2f"}))


@app.command()
def onset(work: Work = Path(".tmp/work"), route: Routes = None) -> None:
    """Find where the headway CV starts to climb along each high-frequency route."""
    stops, _ = synth.read_dataset(work / "raw")
    observed = read(work / "headways" / "observed.csv")
    found = onset_mod.detect_onsets(observed, stops)
    found.to_csv(work / "metrics" / "onset.csv", index=False)
    shown = _filter(found, route).assign(
        result=lambda f: f["onset_found"].map({1: "onset", 0: "no onset"})
    )
    typer.echo(
        table(
            shown,
            [
                "route",
                "direction",
                "band",
                "result",
                "breakpoint_seq",
                "stop_id",
                "slope_before",
                "slope_after",
                "rss_reduction",
            ],
            {"slope_before": ".4f", "slope_after": ".4f", "rss_reduction": ".2f"},
        )
    )


def _read_onset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={**STR_COLS, "breakpoint_seq": "Int64"})
    return df.astype(object).fillna("")


@app.command()
def export(
    work: Work = Path(".tmp/work"), out: Annotated[Path, typer.Option("--out")] = Path("tableau")
) -> None:
    """Write the CSVs and the Tableau workbook."""
    cleaned = read(work / "clean" / "events.csv")
    tables = {
        "stop_hour": read(work / "metrics" / "stop_hour.csv"),
        "route_band": read(work / "metrics" / "route_band.csv"),
        "onset": _read_onset(work / "metrics" / "onset.csv"),
        "marey": export_mod.marey_table(cleaned),
    }
    sizes = export_mod.export_tableau(tables, out)
    for name, size in sizes.items():
        typer.echo(f"{out / 'data' / (name + '.csv')}: {size} bytes")
    typer.echo(f"{out / export_mod.WORKBOOK_NAME}")


@app.command()
def render(
    data: Annotated[Path, typer.Option("--data")] = Path("tableau/data"),
    out: Annotated[Path, typer.Option("--out")] = Path("assets/marey_route12.png"),
) -> None:
    """Render the Route 12 PM peak Marey diagram to a PNG."""
    marey = read(data / "marey.csv")
    onset_rows = read(data / "onset.csv")
    hit = onset_rows[
        (onset_rows["route"] == export_mod.MAREY_ROUTE)
        & (onset_rows["direction"] == export_mod.MAREY_DIRECTION)
        & (onset_rows["band"] == export_mod.MAREY_BAND)
        & (onset_rows["onset_found"] == 1)
    ]
    distance = None
    if len(hit):
        seq = int(hit.iloc[0]["breakpoint_seq"])
        distance = float(marey.loc[marey["stop_seq"] == seq, "cum_dist_m"].iloc[0])
    render_marey(marey, out, distance)
    typer.echo(f"wrote {out} ({out.stat().st_size} bytes)")


@app.command("validate-twb")
def validate_twb(
    workbook: Annotated[Path, typer.Argument()] = Path("tableau/Headways.twb"),
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Override the workbook's data directory.")
    ] = None,
) -> None:
    """Check the workbook against the registry and the CSVs; exit 1 on any problem."""
    report = validate_workbook(workbook, data_dir)
    for line in report.checked:
        typer.echo(f"ok   {line}")
    for line in report.errors:
        typer.echo(f"FAIL {line}")
    if not report.ok:
        raise typer.Exit(1)
    typer.echo("workbook is valid")
