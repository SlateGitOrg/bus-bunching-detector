"""Time bands and frequency classes. Times are seconds after service-day midnight."""

from __future__ import annotations

import numpy as np

HOUR = 3600
OTHER_BAND = "Other"
BANDS: tuple[tuple[str, int, int], ...] = (
    ("AM peak", 7 * HOUR, 9 * HOUR + 1800),
    ("Midday", 9 * HOUR + 1800, 15 * HOUR + 1800),
    ("PM peak", 15 * HOUR + 1800, 18 * HOUR + 1800),
    ("Evening", 18 * HOUR + 1800, 22 * HOUR),
)
BAND_NAMES = tuple(name for name, _, _ in BANDS)

HIGH = "high"
LOW = "low"
MIN_HIGH_FREQ_DEPARTURES = 5  # scheduled departures in one clock hour at one stop

DIRECTIONS = ("outbound", "inbound")


def band_of(seconds) -> np.ndarray:
    """Band name for each time; times outside the four bands map to ``Other``."""
    s = np.asarray(seconds, dtype=float)
    out = np.full(s.shape, OTHER_BAND, dtype=object)
    for name, lo, hi in BANDS:
        out[(s >= lo) & (s < hi)] = name
    return out


def hour_of(seconds) -> np.ndarray:
    """Clock hour of each time as a float (NaN stays NaN); may exceed 23 after midnight."""
    return np.floor(np.asarray(seconds, dtype=float) / HOUR)
