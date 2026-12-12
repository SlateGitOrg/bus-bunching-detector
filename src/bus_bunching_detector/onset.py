"""Where does bunching start? A two-segment fit to the headway CV profile along the route."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bus_bunching_detector.bands import BAND_NAMES, DIRECTIONS, HIGH
from bus_bunching_detector.metrics import sort_frame
from bus_bunching_detector.schema import ONSET_COLUMNS

MIN_RSS_REDUCTION = 0.5
MIN_SLOPE_AFTER = 0.01  # CV per stop
MIN_SLOPE_RATIO = 3.0
MIN_HEADWAYS_PER_STOP = 10
MIN_POINTS_EACH_SIDE = 2


@dataclass(frozen=True)
class Fit:
    onset: bool
    breakpoint: float | None
    slope_before: float
    slope_after: float
    rss_line: float
    rss_two: float

    @property
    def rss_reduction(self) -> float:
        return 0.0 if self.rss_line <= 0 else 1.0 - self.rss_two / self.rss_line


def cv_profile(observed: pd.DataFrame, route: str, direction: str, band: str) -> pd.DataFrame:
    """CV by stop sequence of observed headways divided by the scheduled headway of the same bus.

    Dividing by the schedule keeps timetable changes inside a band (for example 10 min to 8 min)
    from showing up as variation; only the departure from the schedule is measured.
    """
    sub = observed[
        (observed["route"] == route)
        & (observed["direction"] == direction)
        & (observed["band"] == band)
        & (observed["freq_class"] == HIGH)
    ]
    sub = sub[sub["h_ref"] > 0].assign(ratio=lambda f: f["h"] / f["h_ref"])
    grouped = sub.groupby("stop_seq")["ratio"].agg(
        n="size", mean="mean", std=lambda s: s.std(ddof=0)
    )
    grouped = grouped[grouped["n"] >= MIN_HEADWAYS_PER_STOP].reset_index()
    grouped["cv"] = grouped["std"] / grouped["mean"]
    return grouped[["stop_seq", "n", "cv"]]


def fit_two_segments(x: np.ndarray, y: np.ndarray) -> Fit:
    """Continuous two-segment line, breakpoint by exhaustive least squares over interior stops."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    line = np.polyfit(x, y, 1)
    rss_line = float(np.sum((y - np.polyval(line, x)) ** 2))
    best: tuple[float, float, float, float] | None = None
    for k in range(MIN_POINTS_EACH_SIDE, len(x) - MIN_POINTS_EACH_SIDE):
        knot = x[k]
        design = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - knot)])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        rss = float(np.sum((y - design @ coef) ** 2))
        if best is None or rss < best[0] - 1e-12:
            best = (rss, knot, float(coef[1]), float(coef[1] + coef[2]))
    if best is None:
        return Fit(False, None, float(line[0]), float(line[0]), rss_line, rss_line)
    rss, knot, before, after = best
    reduction = 0.0 if rss_line <= 0 else 1.0 - rss / rss_line
    onset = (
        reduction >= MIN_RSS_REDUCTION
        and after >= MIN_SLOPE_AFTER
        and after >= MIN_SLOPE_RATIO * before
    )
    return Fit(onset, float(knot) if onset else None, before, after, rss_line, rss)


def detect_onsets(observed: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    """One row per high-frequency route, direction and band that has a CV profile."""
    high = observed[observed["freq_class"] == HIGH]
    combos = high[["route", "direction", "band"]].drop_duplicates()
    lookup = stops.set_index(["route", "direction", "stop_seq"])
    rows = []
    for route, direction, band in combos.itertuples(index=False):
        if band not in BAND_NAMES or direction not in DIRECTIONS:
            continue
        profile = cv_profile(observed, route, direction, band)
        if len(profile) < 2 * MIN_POINTS_EACH_SIDE + 1:
            continue
        fit = fit_two_segments(profile["stop_seq"].to_numpy(), profile["cv"].to_numpy())
        row = {
            "route": route,
            "direction": direction,
            "band": band,
            "onset_found": int(fit.onset),
            "breakpoint_seq": "",
            "stop_id": "",
            "lat": "",
            "lon": "",
            "slope_before": round(fit.slope_before, 4),
            "slope_after": round(fit.slope_after, 4),
            "rss_reduction": round(fit.rss_reduction, 3),
            "n_stops": len(profile),
        }
        if fit.onset and fit.breakpoint is not None:
            seq = int(fit.breakpoint)
            stop = lookup.loc[(route, direction, seq)]
            row.update(
                breakpoint_seq=seq,
                stop_id=stop["stop_id"],
                lat=float(stop["lat"]),
                lon=float(stop["lon"]),
            )
        rows.append(row)
    table = pd.DataFrame(rows, columns=ONSET_COLUMNS)
    return sort_frame(table, ["route", "direction", "band"])[ONSET_COLUMNS]
