"""Excess wait time, on-time performance and the stop-hour and route-band tables.

Every roll-up adds counts and sums (headways in minutes, and their squares) and divides once at
the end. Nothing is ever an average of stop-level ratios.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from bus_bunching_detector.bands import (
    BAND_NAMES,
    DIRECTIONS,
    HIGH,
    LOW,
    OTHER_BAND,
    band_of,
    hour_of,
)
from bus_bunching_detector.clean import OBSERVED
from bus_bunching_detector.headways import STOP_KEY, Headways, frequency_classes
from bus_bunching_detector.schema import (
    ROUTE_BAND_COLUMNS,
    STOP_HOUR_COLUMNS,
    SUM_COLUMNS,
)

BUNCHED_RATIO = 0.5
GAPPED_RATIO = 1.5
DEFAULT_EARLY_S = 60.0
DEFAULT_LATE_S = 300.0
CELL = [*STOP_KEY, "hour", "band"]


# ---------------------------------------------------------------- pure formulas


def swt(h_sched: Sequence[float]) -> float:
    """Scheduled wait time: sum(h^2) / (2 sum(h))."""
    h = np.asarray(h_sched, dtype=float)
    return float(np.sum(h * h) / (2.0 * np.sum(h)))


def awt(h_obs: Sequence[float]) -> float:
    """Average wait time of a passenger arriving at random: sum(h^2) / (2 sum(h))."""
    return swt(h_obs)


def ewt(h_sched: Sequence[float], h_obs: Sequence[float]) -> float:
    """Excess wait time, AWT - SWT, in the unit of the headways."""
    return awt(h_obs) - swt(h_sched)


def ratio(numerator: float, denominator: float) -> float:
    return float("nan") if denominator == 0 else float(numerator) / float(denominator)


def wait_from_sums(sum_h: float, sum_h_sq: float) -> float:
    return ratio(sum_h_sq, 2.0 * sum_h)


def ewt_from_sums(obs_sum: float, obs_sq: float, sched_sum: float, sched_sq: float) -> float:
    return wait_from_sums(obs_sum, obs_sq) - wait_from_sums(sched_sum, sched_sq)


def headway_cv(n: float, total: float, total_sq: float) -> float:
    """Coefficient of variation (population) from a count, a sum and a sum of squares."""
    if n <= 0 or total <= 0:
        return float("nan")
    mean = total / n
    return math.sqrt(max(total_sq / n - mean * mean, 0.0)) / mean


def reference_calcs(df: pd.DataFrame) -> dict[str, float | None]:
    """The workbook's calculated fields computed in Python from summed columns.

    ``None`` stands for a Tableau null (a zero denominator).
    """
    s = {c: float(df[c].sum()) for c in SUM_COLUMNS if c in df.columns}

    def div(a: float, b: float) -> float | None:
        return None if b == 0 else a / b

    def minus(a: float | None, b: float | None) -> float | None:
        return None if a is None or b is None else a - b

    swt_v = div(s["sum_h_sched_sq"], 2 * s["sum_h_sched"])
    awt_v = div(s["sum_h_obs_sq"], 2 * s["sum_h_obs"])
    return {
        "SWT": swt_v,
        "AWT": awt_v,
        "EWT": minus(awt_v, swt_v),
        "Bunched Share": div(s["n_bunched"], s["n_headways"]) if s["n_headways"] > 0 else None,
        "OTP": div(s["otp_on_time"], s["otp_n"]) if s["otp_n"] > 0 else None,
        "Early Share": div(s["otp_early"], s["otp_n"]) if s["otp_n"] > 0 else None,
    }


# ---------------------------------------------------------------- tables


def sort_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Total, stable order: routes numerically, outbound before inbound, bands by clock."""
    order = {
        "direction": list(DIRECTIONS),
        "band": [*BAND_NAMES, OTHER_BAND],
        "freq_class": [HIGH, LOW],
    }

    def key(s: pd.Series) -> pd.Series:
        if s.name == "route":
            return s.astype(int)
        if s.name in order:
            return s.map({v: i for i, v in enumerate(order[s.name])})
        return s

    return df.sort_values(columns, key=key, kind="mergesort").reset_index(drop=True)


def _agg(frame: pd.DataFrame, **named) -> pd.DataFrame:
    return frame.groupby(CELL, as_index=False).agg(**named)


def stop_hour_table(
    clean: pd.DataFrame,
    hw: Headways,
    early_s: float = DEFAULT_EARLY_S,
    late_s: float = DEFAULT_LATE_S,
) -> pd.DataFrame:
    """Counts and headway sums per stop, clock hour, band and frequency class (days summed)."""
    base = clean.dropna(subset=["scheduled_dep"]).copy()
    base["hour"] = hour_of(base["scheduled_dep"].to_numpy())
    base["band"] = band_of(base["scheduled_dep"].to_numpy())
    cells = base.groupby(CELL, as_index=False).agg(
        stop_id=("stop_id", "first"), lat=("lat", "first"), lon=("lon", "first")
    )
    classes = frequency_classes(clean)[[*STOP_KEY, "hour", "freq_class"]]
    cells = cells.merge(classes, on=[*STOP_KEY, "hour"], how="left")

    sched = hw.scheduled[hw.scheduled["freq_class"] == HIGH].copy()
    sched["m"] = sched["h"] / 60.0
    sched["m2"] = sched["m"] ** 2
    s_agg = _agg(
        sched,
        n_sched_headways=("m", "size"),
        sum_h_sched=("m", "sum"),
        sum_h_sched_sq=("m2", "sum"),
        cell_mean_h=("h", "mean"),
    )

    obs = hw.observed[hw.observed["freq_class"] == HIGH].copy()
    obs = obs.merge(s_agg[[*CELL, "cell_mean_h"]], on=CELL, how="left")
    ref = obs["h_ref"].where(obs["h_ref"].notna(), obs["cell_mean_h"])
    obs["m"] = obs["h"] / 60.0
    obs["m2"] = obs["m"] ** 2
    obs["bunched"] = (obs["h"] < BUNCHED_RATIO * ref).astype(int)
    obs["gapped"] = (obs["h"] > GAPPED_RATIO * ref).astype(int)
    o_agg = _agg(
        obs,
        n_headways=("m", "size"),
        sum_h_obs=("m", "sum"),
        sum_h_obs_sq=("m2", "sum"),
        n_bunched=("bunched", "sum"),
        n_gapped=("gapped", "sum"),
    )

    tp = base[(base["is_timepoint"] == 1) & (base["status"] == OBSERVED)].copy()
    delay = tp["observed_dep"] - tp["scheduled_dep"]
    tp["early"] = (delay < -early_s).astype(int)
    tp["late"] = (delay > late_s).astype(int)
    tp["on_time"] = 1 - tp["early"] - tp["late"]
    t_agg = _agg(
        tp,
        otp_n=("on_time", "size"),
        otp_on_time=("on_time", "sum"),
        otp_early=("early", "sum"),
        otp_late=("late", "sum"),
    )

    table = cells
    for part in (s_agg.drop(columns="cell_mean_h"), o_agg, t_agg):
        table = table.merge(part, on=CELL, how="left")
    count_cols = [c for c in SUM_COLUMNS if c in table.columns]
    table[count_cols] = table[count_cols].fillna(0)

    keys = ["route", "direction", "stop_seq", "stop_id", "lat", "lon", "hour", "band", "freq_class"]
    table = table.groupby(keys, as_index=False)[count_cols].sum()
    keep = (table["n_headways"] > 0) | (table["n_sched_headways"] > 0) | (table["otp_n"] > 0)
    table = table[keep].copy()
    for col in SUM_COLUMNS:
        if col.startswith(("n_", "otp_")):
            table[col] = table[col].astype(int)
        else:
            table[col] = table[col].round(3)
    table["hour"] = table["hour"].astype(int)
    table["coverage"] = np.where(
        table["n_sched_headways"] > 0,
        (
            table["n_headways"] / table["n_sched_headways"].where(table["n_sched_headways"] > 0, 1)
        ).round(3),
        0.0,
    )
    table = sort_frame(table, ["route", "direction", "stop_seq", "hour", "band", "freq_class"])
    return table[STOP_HOUR_COLUMNS]


def route_band_table(stop_hour: pd.DataFrame) -> pd.DataFrame:
    """Roll stop-hours up to route, direction, band and class by adding sums."""
    sub = stop_hour[stop_hour["band"] != OTHER_BAND]
    keys = ["route", "direction", "band", "freq_class"]
    table = sub.groupby(keys, as_index=False)[SUM_COLUMNS].sum()
    for col in SUM_COLUMNS:
        table[col] = table[col].round(3) if col.startswith("sum_") else table[col].astype(int)
    table["coverage"] = np.where(
        table["n_sched_headways"] > 0,
        (
            table["n_headways"] / table["n_sched_headways"].where(table["n_sched_headways"] > 0, 1)
        ).round(3),
        0.0,
    )
    table = sort_frame(table, keys)
    return table[ROUTE_BAND_COLUMNS]


def with_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add ratio-of-sums metrics to a table of summed columns (EWT only when high-frequency)."""
    out = df.copy()
    high = (out["freq_class"] == HIGH) & (out["n_headways"] > 0) if "freq_class" in out else True
    swt_v = [
        wait_from_sums(a, b) for a, b in zip(out["sum_h_sched"], out["sum_h_sched_sq"], strict=True)
    ]
    awt_v = [
        wait_from_sums(a, b) for a, b in zip(out["sum_h_obs"], out["sum_h_obs_sq"], strict=True)
    ]
    out["swt"] = np.where(high, swt_v, np.nan)
    out["awt"] = np.where(high, awt_v, np.nan)
    out["ewt"] = out["awt"] - out["swt"]
    out["otp"] = [ratio(a, b) for a, b in zip(out["otp_on_time"], out["otp_n"], strict=True)]
    out["early_share"] = [ratio(a, b) for a, b in zip(out["otp_early"], out["otp_n"], strict=True)]
    out["late_share"] = [ratio(a, b) for a, b in zip(out["otp_late"], out["otp_n"], strict=True)]
    out["bunched_share"] = [
        ratio(a, b) for a, b in zip(out["n_bunched"], out["n_headways"], strict=True)
    ]
    out["gapped_share"] = [
        ratio(a, b) for a, b in zip(out["n_gapped"], out["n_headways"], strict=True)
    ]
    out["headway_cv"] = [
        headway_cv(n, t, q)
        for n, t, q in zip(out["n_headways"], out["sum_h_obs"], out["sum_h_obs_sq"], strict=True)
    ]
    return out


def network_by_band(route_band: pd.DataFrame) -> pd.DataFrame:
    """High-frequency network EWT and OTP per band: sums over all routes, then one division."""
    high = route_band[route_band["freq_class"] == HIGH]
    grouped = high.groupby("band", as_index=False)[SUM_COLUMNS].sum()
    grouped["freq_class"] = HIGH
    grouped["band"] = pd.Categorical(grouped["band"], BAND_NAMES, ordered=True)
    return with_metrics(grouped.sort_values("band").reset_index(drop=True))
