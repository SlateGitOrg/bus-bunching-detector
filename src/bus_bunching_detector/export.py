"""Committed Tableau data: stop-hour sums, route-band sums, onsets and one Marey diagram."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bus_bunching_detector.bands import band_of
from bus_bunching_detector.clean import INTERPOLATED, UNKNOWN
from bus_bunching_detector.metrics import sort_frame
from bus_bunching_detector.schema import CSV_FILES, MAREY_COLUMNS
from bus_bunching_detector.workbook import DATA_DIRECTORY, write_workbook

MAREY_ROUTE = "12"
MAREY_DIRECTION = "outbound"
MAREY_BAND = "PM peak"
MAREY_DAY = 0
MAREY_REFERENCE_STOP = 14  # the trip joins the diagram if it leaves this stop in the PM peak
WORKBOOK_NAME = "Headways.twb"


def marey_table(clean: pd.DataFrame) -> pd.DataFrame:
    """Route 12 outbound PM peak trips of one day, one row per known stop event."""
    sub = clean[
        (clean["route"] == MAREY_ROUTE)
        & (clean["direction"] == MAREY_DIRECTION)
        & (clean["service_day"] == MAREY_DAY)
    ]
    ref = sub[sub["stop_seq"] == MAREY_REFERENCE_STOP]
    in_band = ref["scheduled_dep"].map(lambda t: band_of([t])[0] == MAREY_BAND)
    trips = set(ref.loc[in_band, "trip_id"])
    sub = sub[sub["trip_id"].isin(trips) & (sub["status"] != UNKNOWN)]
    out = pd.DataFrame(
        {
            "trip_id": sub["trip_id"],
            "vehicle_id": sub["vehicle_id"],
            "stop_seq": sub["stop_seq"],
            "cum_dist_m": sub["cum_dist_m"],
            "observed_dep": sub["observed_dep"].round().astype(int),
            "scheduled_dep": sub["scheduled_dep"].round().astype(int),
            "interpolated": (sub["status"] == INTERPOLATED).astype(int),
        }
    )
    return sort_frame(out, ["trip_id", "stop_seq"])[MAREY_COLUMNS]


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def export_tableau(tables: dict[str, pd.DataFrame], out_dir: Path) -> dict[str, int]:
    """Write the four CSVs under ``out_dir/data`` and the workbook beside them."""
    sizes = {}
    for name, columns in CSV_FILES.items():
        path = out_dir / DATA_DIRECTORY / f"{name}.csv"
        write_csv(tables[name][columns], path)
        sizes[name] = path.stat().st_size
    write_workbook(out_dir / WORKBOOK_NAME)
    return sizes
