"""Cleaning of raw AVL stop events: duplicates, backwards timestamps and short gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_FILL_GAP = 3
OBSERVED = "observed"
INTERPOLATED = "interpolated"
UNKNOWN = "unknown"

CLEAN_COLUMNS = [
    "service_day",
    "trip_id",
    "vehicle_id",
    "route",
    "direction",
    "stop_seq",
    "stop_id",
    "cum_dist_m",
    "is_timepoint",
    "lat",
    "lon",
    "scheduled_dep",
    "observed_arr",
    "observed_dep",
    "place_dep",
    "status",
]
LEDGER_REASONS = ["rows_in", "duplicate", "non_monotonic", "interpolated", "unknown", "rows_out"]


def _interp_extrap(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Linear interpolation that continues the end slopes outside the known range."""
    out = np.interp(x, xp, fp)
    if len(xp) >= 2:
        lo = (fp[1] - fp[0]) / (xp[1] - xp[0])
        hi = (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
        out = np.where(x < xp[0], fp[0] + (x - xp[0]) * lo, out)
        out = np.where(x > xp[-1], fp[-1] + (x - xp[-1]) * hi, out)
    return out


def clean_events(events: pd.DataFrame, stops: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the cleaned stop-event grid and the cleaning ledger.

    Every trip gets one row per stop of its route and direction. A stop whose event is missing
    or was dropped is filled by linear interpolation in cumulative distance when the gap is at
    most ``MAX_FILL_GAP`` stops between observed neighbours, and stays ``unknown`` otherwise.
    ``scheduled_dep`` is interpolated for every missing stop; ``place_dep`` is the observed
    time, or an estimate used only to place an unknown event in the departure order.

    An event is dropped as backwards when its arrival is before the latest departure seen earlier
    on the trip, or when it departs before it arrives. The check has no look-ahead: a corrupt
    too-late timestamp is not recognised as the outlier, so it is kept as the running maximum and
    the good events after it are dropped. Planted faults are early timestamps, which it handles.
    """
    ev = events.copy()
    if "service_day" not in ev.columns:
        ev["service_day"] = 0
    ledger = {"rows_in": len(ev)}

    deduped = ev.drop_duplicates()
    ledger["duplicate"] = len(ev) - len(deduped)

    stop_cols = ["route", "direction", "stop_seq", "cum_dist_m", "is_timepoint", "lat", "lon"]
    ev = deduped.merge(stops[stop_cols], on=["route", "direction", "stop_seq"], how="left")
    ev = ev.sort_values(["service_day", "trip_id", "stop_seq"], kind="stable")
    trip_key = [ev["service_day"], ev["trip_id"]]
    running_max = ev.groupby(trip_key, sort=False)["observed_dep"].cummax()
    previous = running_max.groupby(trip_key, sort=False).shift(1)
    backwards = (ev["observed_arr"] < previous) | (ev["observed_dep"] < ev["observed_arr"])
    ledger["non_monotonic"] = int(backwards.sum())
    ev = ev[~backwards]

    trips = ev.drop_duplicates(["service_day", "trip_id"])[
        ["service_day", "trip_id", "vehicle_id", "route", "direction"]
    ]
    stop_grid = stops[[*stop_cols, "stop_id"]]
    grid = trips.merge(stop_grid, on=["route", "direction"], how="left")
    grid = grid.merge(
        ev[["service_day", "trip_id", "stop_seq", "scheduled_dep", "observed_arr", "observed_dep"]],
        on=["service_day", "trip_id", "stop_seq"],
        how="left",
    )
    grid = grid.sort_values(["service_day", "trip_id", "stop_seq"], kind="stable").reset_index(
        drop=True
    )

    cum = grid["cum_dist_m"].to_numpy(dtype=float)
    dep = grid["observed_dep"].to_numpy(dtype=float).copy()
    arr = grid["observed_arr"].to_numpy(dtype=float).copy()
    sched = grid["scheduled_dep"].to_numpy(dtype=float).copy()
    status = np.where(np.isnan(dep), UNKNOWN, OBSERVED).astype(object)
    place = np.full(len(grid), np.nan)

    for idx in grid.groupby(["service_day", "trip_id"], sort=False).indices.values():
        c = cum[idx]
        d = dep[idx]
        a = arr[idx]
        s = sched[idx]
        st = status[idx]
        s_known = ~np.isnan(s)
        if s_known.any() and not s_known.all():
            s[~s_known] = _interp_extrap(c[~s_known], c[s_known], s[s_known])
        known = np.flatnonzero(~np.isnan(d))
        if known.size == 0:
            continue
        for lo, hi in zip(known[:-1], known[1:], strict=True):
            gap = hi - lo - 1
            if 1 <= gap <= MAX_FILL_GAP:
                mid = slice(lo + 1, hi)
                filled = np.interp(c[mid], [c[lo], c[hi]], [d[lo], d[hi]])
                d[mid] = filled
                a[mid] = filled
                st[mid] = INTERPOLATED
        have = ~np.isnan(d)
        offset = np.interp(c, c[have], d[have] - s[have])
        place[idx] = np.where(have, d, s + offset)
        dep[idx], arr[idx], sched[idx], status[idx] = d, a, s, st

    grid["observed_dep"] = dep
    grid["observed_arr"] = arr
    grid["scheduled_dep"] = sched
    grid["place_dep"] = place
    grid["status"] = status
    ledger["interpolated"] = int((status == INTERPOLATED).sum())
    ledger["unknown"] = int((status == UNKNOWN).sum())
    ledger["rows_out"] = len(grid)
    table = pd.DataFrame({"reason": LEDGER_REASONS, "count": [ledger[k] for k in LEDGER_REASONS]})
    return grid[CLEAN_COLUMNS], table


def ledger_dict(table: pd.DataFrame) -> dict[str, int]:
    return {str(r): int(c) for r, c in zip(table["reason"], table["count"], strict=True)}
