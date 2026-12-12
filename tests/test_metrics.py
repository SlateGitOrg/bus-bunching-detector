import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bus_bunching_detector import metrics


def test_hand_fixture_swt_awt_ewt():
    sched = [10, 10, 10, 10]
    obs = [2, 18, 10, 10]
    assert metrics.swt(sched) == pytest.approx(5.0)
    assert metrics.awt(obs) == pytest.approx(6.6)
    assert metrics.ewt(sched, obs) == pytest.approx(1.6)


def test_regular_service_has_zero_ewt():
    assert metrics.ewt([8] * 20, [8] * 20) == pytest.approx(0.0)


@given(st.lists(st.floats(min_value=0.5, max_value=60, allow_nan=False), min_size=2, max_size=40))
def test_awt_is_at_least_half_the_mean_headway(h):
    assert metrics.awt(h) >= np.mean(h) / 2 - 1e-9


@given(st.floats(min_value=0.5, max_value=60), st.integers(min_value=2, max_value=30))
def test_awt_equals_half_the_mean_only_for_equal_headways(value, n):
    assert metrics.awt([value] * n) == pytest.approx(value / 2)
    assert (
        metrics.awt([value] * (n - 1) + [value * 1.5])
        > np.mean([value] * (n - 1) + [value * 1.5]) / 2
    )


A = dict(sched=[5] * 6, obs=[5] * 6)
B = dict(sched=[20, 20, 20], obs=[10, 30, 20])


def _sums(h):
    h = np.asarray(h, dtype=float)
    return float(h.sum()), float((h * h).sum())


def _row(case):
    so, qo = _sums(case["obs"])
    ss, qs = _sums(case["sched"])
    return {
        "sum_h_obs": so, "sum_h_obs_sq": qo, "sum_h_sched": ss, "sum_h_sched_sq": qs,
        "n_headways": len(case["obs"]), "n_bunched": 0,
        "otp_n": 0, "otp_on_time": 0, "otp_early": 0,
    }  # fmt: skip


def test_ratio_of_sums_not_mean_of_ewts():
    ewt_a = metrics.ewt(A["sched"], A["obs"])
    ewt_b = metrics.ewt(B["sched"], B["obs"])
    assert ewt_a == pytest.approx(0.0)
    assert ewt_b == pytest.approx(1.667, abs=1e-3)
    combined = pd.DataFrame([_row(A), _row(B)])
    assert metrics.reference_calcs(combined)["EWT"] == pytest.approx(1.111, abs=1e-3)
    assert (ewt_a + ewt_b) / 2 == pytest.approx(0.833, abs=1e-3)


def test_headway_cv_from_sums():
    h = np.array([8.0, 12.0, 8.0, 12.0])
    assert metrics.headway_cv(4, h.sum(), (h * h).sum()) == pytest.approx(h.std() / h.mean())
    assert np.isnan(metrics.headway_cv(0, 0, 0))


def test_reference_calcs_null_on_empty_group():
    empty = pd.DataFrame([{**_row(A), "n_headways": 0, "sum_h_obs": 0.0, "sum_h_obs_sq": 0.0,
                           "sum_h_sched": 0.0, "sum_h_sched_sq": 0.0}])  # fmt: skip
    values = metrics.reference_calcs(empty)
    assert values["EWT"] is None and values["Bunched Share"] is None and values["OTP"] is None


def test_low_frequency_rows_carry_no_headway_sums(pipe):
    low = pipe.stop_hour[pipe.stop_hour["freq_class"] == "low"]
    assert {"3", "30", "44"} <= set(low["route"])
    assert (low["n_headways"] == 0).all() and (low["sum_h_obs"] == 0).all()
    assert (low["otp_n"] > 0).all()


def test_route_band_equals_sum_of_stop_hours(pipe):
    sh, rb = pipe.stop_hour, pipe.route_band
    row = rb[(rb.route == "12") & (rb.direction == "outbound") & (rb.band == "PM peak")].iloc[0]
    part = sh[(sh.route == "12") & (sh.direction == "outbound") & (sh.band == "PM peak")]
    assert row["n_headways"] == part["n_headways"].sum()
    assert row["sum_h_obs_sq"] == pytest.approx(part["sum_h_obs_sq"].sum(), abs=1e-2)


def test_network_ewt_is_ratio_of_summed_sums(pipe):
    rb = pipe.route_band
    high = rb[(rb.freq_class == "high") & (rb.band == "PM peak")]
    net = metrics.network_by_band(rb).set_index("band").loc["PM peak"]
    expected = metrics.ewt_from_sums(
        high.sum_h_obs.sum(),
        high.sum_h_obs_sq.sum(),
        high.sum_h_sched.sum(),
        high.sum_h_sched_sq.sum(),
    )
    assert net["ewt"] == pytest.approx(expected)
    assert net["ewt"] != pytest.approx(metrics.with_metrics(high)["ewt"].mean())


def test_otp_thresholds_are_configurable(pipe):
    default = metrics.route_band_table(pipe.stop_hour)
    wide = metrics.route_band_table(
        metrics.stop_hour_table(pipe.cleaned, pipe.hw, early_s=1e9, late_s=1e9)
    )
    assert (wide["otp_on_time"] == wide["otp_n"]).all()
    assert default["otp_on_time"].sum() < wide["otp_on_time"].sum()
