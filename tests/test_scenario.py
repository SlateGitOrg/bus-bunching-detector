"""Acceptance checks on the seeded data: the analysis must recover what was planted."""

import pytest

from bus_bunching_detector import metrics
from conftest import stop_sums


def test_route_12_passes_on_otp_and_fails_on_ewt(pipe):
    rb = metrics.with_metrics(pipe.route_band)
    row = rb[(rb.route == "12") & (rb.direction == "outbound") & (rb.band == "PM peak")].iloc[0]
    assert row["otp"] >= 0.85
    per_stop = stop_sums(pipe.stop_hour, "12", "outbound", "PM peak")
    late = per_stop.loc[27:]
    assert len(late) == 6
    assert (late["ewt"] >= 1.0).all()


def test_route_12_ewt_grows_after_the_interchange(pipe):
    per_stop = stop_sums(pipe.stop_hour, "12", "outbound", "PM peak")
    assert per_stop.loc[1:13, "ewt"].max() < 0.1
    assert per_stop.loc[32, "ewt"] > per_stop.loc[20, "ewt"] > per_stop.loc[14, "ewt"]
    # planted: alternate trips +0.3 min per stop, so headways 8 +/- d and EWT ~ d^2 / 16
    d = 0.3 * (32 - 13)
    assert per_stop.loc[32, "ewt"] == pytest.approx(d * d / 16, rel=0.15)


def test_route_12_has_bunched_headways_that_route_7_lacks(pipe):
    rb = metrics.with_metrics(pipe.route_band)
    pm = rb[(rb.band == "PM peak") & (rb.direction == "outbound")].set_index("route")
    assert pm.loc["12", "bunched_share"] > 0.05
    assert pm.loc["7", "bunched_share"] < 0.01


def test_route_7_is_regular_at_every_stop(pipe):
    per_stop = stop_sums(pipe.stop_hour, "7", "outbound", "PM peak")
    enough = per_stop[per_stop["n_headways"] >= 10]
    assert len(enough) >= 25
    assert (enough["ewt"] <= 0.5).all()


def test_route_3_is_low_frequency_and_leaves_stop_10_early(pipe):
    sh = pipe.stop_hour
    route3 = sh[(sh.route == "3") & (sh.direction == "outbound")]
    assert set(route3["freq_class"]) == {"low"}
    assert route3["sum_h_obs"].sum() == 0
    stop10 = route3[route3.stop_seq == 10]
    early = stop10["otp_early"].sum() / stop10["otp_n"].sum()
    assert early >= 0.10
    others = route3[(route3.stop_seq == 5)]
    assert others["otp_early"].sum() / others["otp_n"].sum() < 0.05


def test_high_frequency_routes_are_7_12_and_21(pipe):
    high = pipe.route_band[pipe.route_band["freq_class"] == "high"]
    assert set(high["route"]) == {"7", "12", "21"}
