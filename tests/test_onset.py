import numpy as np
import pytest

from bus_bunching_detector import onset


def test_hinge_recovers_knot_and_slopes():
    x = np.arange(1, 31)
    y = 0.05 + 0.002 * x + 0.03 * np.maximum(0, x - 12)
    fit = onset.fit_two_segments(x, y)
    assert fit.onset and fit.breakpoint == 12
    assert fit.slope_before == pytest.approx(0.002, abs=1e-6)
    assert fit.slope_after == pytest.approx(0.032, abs=1e-6)


def test_concave_noise_accumulation_reports_no_onset():
    x = np.arange(1, 31)
    fit = onset.fit_two_segments(x, 0.05 * np.sqrt(x))
    assert not fit.onset and fit.breakpoint is None


def test_flat_profile_reports_no_onset():
    x = np.arange(1, 25)
    assert not onset.fit_two_segments(x, np.full(24, 0.1)).onset


def test_slope_after_must_exceed_absolute_floor():
    x = np.arange(1, 31)
    y = 0.001 * x + 0.004 * np.maximum(0, x - 15)  # after-slope 0.005 < 0.01
    assert not onset.fit_two_segments(x, y).onset


def test_slope_after_must_be_three_times_slope_before():
    x = np.arange(1, 31)
    y = 0.02 * x + 0.02 * np.maximum(0, x - 15)  # 0.04 vs 0.02: ratio 2
    assert not onset.fit_two_segments(x, y).onset


def test_route_12_pm_peak_onset_near_the_interchange(pipe):
    row = pipe.onsets.query("route == '12' and direction == 'outbound' and band == 'PM peak'").iloc[
        0
    ]
    assert row["onset_found"] == 1
    assert int(row["breakpoint_seq"]) in (13, 14, 15)
    assert row["slope_after"] >= 3 * row["slope_before"]


def test_route_7_reports_no_onset_in_any_band(pipe):
    rows = pipe.onsets[pipe.onsets["route"] == "7"]
    assert len(rows) == 8 and (rows["onset_found"] == 0).all()


def test_low_frequency_routes_have_no_onset_rows(pipe):
    assert set(pipe.onsets["route"]) == {"7", "12", "21"}


def test_planted_bunching_stays_out_of_other_bands(pipe):
    rows = pipe.onsets.query("route == '12' and direction == 'outbound'")
    found = rows[rows["onset_found"] == 1]
    assert list(found["band"]) == ["PM peak"]
