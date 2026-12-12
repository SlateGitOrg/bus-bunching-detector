from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
import pytest

from bus_bunching_detector import clean, export, headways, metrics, onset, synth

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def plain(text: str) -> str:
    """Strip ANSI codes and collapse whitespace."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@dataclass
class Pipeline:
    data: synth.SynthData
    cleaned: pd.DataFrame
    ledger: pd.DataFrame
    hw: headways.Headways
    stop_hour: pd.DataFrame
    route_band: pd.DataFrame
    onsets: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "stop_hour": self.stop_hour,
            "route_band": self.route_band,
            "onset": self.onsets.fillna(""),
            "marey": export.marey_table(self.cleaned),
        }


def run_pipeline(seed: int, days: int) -> Pipeline:
    data = synth.generate(seed, days)
    cleaned, ledger = clean.clean_events(data.events, data.stops)
    hw = headways.build_headways(cleaned)
    stop_hour = metrics.stop_hour_table(cleaned, hw)
    route_band = metrics.route_band_table(stop_hour)
    onsets = onset.detect_onsets(hw.observed, data.stops)
    return Pipeline(data, cleaned, ledger, hw, stop_hour, route_band, onsets)


@pytest.fixture(scope="session")
def pipe() -> Pipeline:
    return run_pipeline(42, 2)


@pytest.fixture(scope="session")
def exported(pipe, tmp_path_factory):
    out = tmp_path_factory.mktemp("tableau")
    export.export_tableau(pipe.tables(), out)
    return out


def stop_sums(stop_hour: pd.DataFrame, route: str, direction: str, band: str) -> pd.DataFrame:
    """Summed columns per stop for one route, direction and band (high-frequency cells)."""
    sub = stop_hour[
        (stop_hour["route"] == route)
        & (stop_hour["direction"] == direction)
        & (stop_hour["band"] == band)
    ]
    return metrics.with_metrics(
        sub.groupby("stop_seq")[metrics.SUM_COLUMNS].sum().assign(freq_class="high")
    )
