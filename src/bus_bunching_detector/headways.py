"""Observed and scheduled departure headways per stop, never bridged across unknown events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bus_bunching_detector.bands import HIGH, LOW, MIN_HIGH_FREQ_DEPARTURES, band_of, hour_of
from bus_bunching_detector.clean import UNKNOWN

STOP_KEY = ["service_day", "route", "direction", "stop_seq"]
HEADWAY_COLUMNS = [
    *STOP_KEY,
    "stop_id",
    "trip_id",
    "prev_trip_id",
    "sched_dep",
    "dep",
    "h",
    "hour",
    "band",
    "freq_class",
]


@dataclass
class Headways:
    observed: pd.DataFrame
    scheduled: pd.DataFrame


def frequency_classes(clean: pd.DataFrame) -> pd.DataFrame:
    """High-frequency flag per service day, stop and clock hour (>= 5 scheduled departures)."""
    sched = clean.dropna(subset=["scheduled_dep"])
    hours = hour_of(sched["scheduled_dep"].to_numpy())
    counts = (
        sched.assign(hour=hours)
        .groupby([*STOP_KEY, "hour"], as_index=False)
        .size()
        .rename(columns={"size": "n_sched_departures"})
    )
    counts["freq_class"] = np.where(
        counts["n_sched_departures"] >= MIN_HIGH_FREQ_DEPARTURES, HIGH, LOW
    )
    return counts


def _pairs(frame: pd.DataFrame, time_col: str, valid_status: bool) -> pd.DataFrame:
    """Consecutive pairs in departure order within each stop."""
    ev = frame.sort_values([*STOP_KEY, time_col, "trip_id"], kind="mergesort").reset_index(
        drop=True
    )
    grouped = ev.groupby(STOP_KEY, sort=False)
    ev["prev_trip_id"] = grouped["trip_id"].shift(1)
    ev["prev_dep"] = grouped[time_col].shift(1)
    ev["prev_status"] = grouped["status"].shift(1)
    ok = ev["prev_trip_id"].notna()
    if valid_status:
        ok &= (ev["status"] != UNKNOWN) & (ev["prev_status"] != UNKNOWN)
    return ev[ok]


def build_headways(clean: pd.DataFrame) -> Headways:
    classes = frequency_classes(clean)

    sched = clean.dropna(subset=["scheduled_dep"])
    sp = _pairs(sched, "scheduled_dep", valid_status=False)
    scheduled = pd.DataFrame(
        {
            **{k: sp[k] for k in [*STOP_KEY, "stop_id", "trip_id", "prev_trip_id"]},
            "sched_dep": sp["scheduled_dep"],
            "dep": sp["scheduled_dep"],
            "h": sp["scheduled_dep"] - sp["prev_dep"],
        }
    )

    op = _pairs(clean.dropna(subset=["scheduled_dep", "place_dep"]), "place_dep", True)
    observed = pd.DataFrame(
        {
            **{k: op[k] for k in [*STOP_KEY, "stop_id", "trip_id", "prev_trip_id"]},
            "sched_dep": op["scheduled_dep"],
            "dep": op["observed_dep"],
            "h": op["observed_dep"] - op["prev_dep"],
        }
    )
    ref = scheduled[[*STOP_KEY, "trip_id", "h"]].rename(columns={"h": "h_ref"})
    observed = observed.merge(ref, on=[*STOP_KEY, "trip_id"], how="left")

    out = []
    for frame in (observed, scheduled):
        frame = frame.copy()
        frame["hour"] = hour_of(frame["sched_dep"].to_numpy())
        frame["band"] = band_of(frame["sched_dep"].to_numpy())
        frame = frame.merge(
            classes[[*STOP_KEY, "hour", "freq_class"]], on=[*STOP_KEY, "hour"], how="left"
        )
        frame["freq_class"] = frame["freq_class"].fillna(LOW)
        out.append(frame.reset_index(drop=True))
    return Headways(observed=out[0], scheduled=out[1])
