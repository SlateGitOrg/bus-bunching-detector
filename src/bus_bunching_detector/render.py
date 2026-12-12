"""A matplotlib Marey diagram of Route 12 outbound in the PM peak."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


def _clock(seconds: float, _pos=None) -> str:
    return f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}"


def render_marey(marey: pd.DataFrame, out: Path, onset_distance_m: float | None = None) -> None:
    """Time on the x axis, distance along the route on the y axis, one line per trip.

    Every line has the same colour: nothing about a trip is encoded in it.
    """
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    trips = sorted(marey["trip_id"].unique())
    for trip in trips:
        part = marey[marey["trip_id"] == trip].sort_values("stop_seq")
        ax.plot(
            part["observed_dep"],
            part["cum_dist_m"] / 1000.0,
            color="#2c3e50",
            linewidth=0.9,
        )
    if onset_distance_m is not None:
        ax.axhline(onset_distance_m / 1000.0, color="#7f8c8d", linestyle="--", linewidth=1)
        ax.text(
            ax.get_xlim()[0],
            onset_distance_m / 1000.0,
            " bunching onset",
            va="bottom",
            fontsize=8,
            color="#7f8c8d",
        )
    ax.xaxis.set_major_formatter(FuncFormatter(_clock))
    ax.set_xlabel("observed departure time")
    ax.set_ylabel("distance along route (km)")
    ax.set_title("Route 12 outbound, PM peak: buses bunch after the interchange")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="png", metadata={"Software": None})
    plt.close(fig)
