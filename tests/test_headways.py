import pandas as pd

from bus_bunching_detector import clean, headways
from test_clean import T8, event, frame, make_stops


def build(trips):
    stops = make_stops([0, 500, 1000])
    rows = []
    for name, sched, obs in trips:
        for seq in (1, 2, 3):
            rows.append(event(name, seq, T8 + sched, T8 + obs, T8 + obs))
    cleaned, _ = clean.clean_events(frame(rows), stops)
    return headways.build_headways(cleaned)


def test_observed_headways_follow_observed_order_with_trip_tie_break():
    hw = build([("a", 0, 120), ("b", 600, 0), ("c", 1200, 120)])
    one = hw.observed[hw.observed["stop_seq"] == 1].reset_index(drop=True)
    assert list(one["trip_id"]) == ["a", "c"]
    # order is b (0), a (120), c (120): a before c on the tie
    assert list(one["prev_trip_id"]) == ["b", "a"]
    assert list(one["h"]) == [120, 0]


def test_scheduled_headways_come_from_scheduled_departures():
    hw = build([("a", 0, 0), ("b", 600, 700), ("c", 1500, 1500)])
    sched = hw.scheduled[hw.scheduled["stop_seq"] == 1]
    assert list(sched["h"]) == [600, 900]
    obs = hw.observed[hw.observed["stop_seq"] == 1]
    assert list(obs["h"]) == [700, 800]
    assert list(obs["h_ref"]) == [600, 900]


def test_headway_cells_carry_band_hour_and_class():
    hw = build([("a", 0, 0), ("b", 600, 600)])
    row = hw.scheduled.iloc[0]
    assert row["band"] == "AM peak" and row["hour"] == 8 and row["freq_class"] == "low"


def test_seeded_observed_headways_never_exceed_twice_schedule_by_bridging(pipe):
    obs = pipe.hw.observed
    long_ones = obs[(obs["h_ref"] > 0) & (obs["h"] > 2.5 * obs["h_ref"]) & (obs["h_ref"] > 300)]
    # Route 12 bunching makes some gaps long, but never a gap spanning an unknown trip.
    assert set(long_ones["route"]) <= {"12"}


def test_headway_pairs_skip_unknown_events(pipe):
    c = pipe.cleaned
    unknown = set(
        zip(
            c.loc[c["status"] == "unknown", "trip_id"],
            c.loc[c["status"] == "unknown", "stop_seq"],
            strict=True,
        )
    )
    obs = pipe.hw.observed
    later = set(zip(obs["trip_id"], obs["stop_seq"], strict=True))
    earlier = set(zip(obs["prev_trip_id"], obs["stop_seq"], strict=True))
    assert not (unknown & later) and not (unknown & earlier)


def test_coverage_is_below_one_where_events_are_unknown(pipe):
    sh = pipe.stop_hour
    assert sh.loc[sh["n_headways"] > 0, "coverage"].between(0.5, 1.0).all()
    unknown = pipe.cleaned[pipe.cleaned["status"] == "unknown"]
    cells = pd.DataFrame(
        {
            "route": unknown["route"],
            "direction": unknown["direction"],
            "stop_seq": unknown["stop_seq"],
            "hour": (unknown["scheduled_dep"] // 3600).astype(int),
        }
    ).drop_duplicates()
    hit = sh.merge(cells, on=["route", "direction", "stop_seq", "hour"])
    assert len(hit) > 0
    assert (hit["coverage"] < 1).all()  # every stop-hour holding an unknown event is incomplete
    assert pd.api.types.is_float_dtype(sh["coverage"])
