import pandas as pd

from bus_bunching_detector import clean, headways

COLS = [
    "service_day", "vehicle_id", "trip_id", "route", "direction", "stop_seq", "stop_id",
    "scheduled_dep", "observed_arr", "observed_dep",
]  # fmt: skip


def make_stops(cum):
    return pd.DataFrame(
        {
            "route": "R",
            "direction": "outbound",
            "stop_seq": range(1, len(cum) + 1),
            "stop_id": [f"R-O-{i:02d}" for i in range(1, len(cum) + 1)],
            "cum_dist_m": cum,
            "is_timepoint": 0,
            "lat": 45.0,
            "lon": 9.0,
        }
    )


def event(trip, seq, sched, arr, dep, day=0):
    return [day, "V1", trip, "R", "outbound", seq, f"R-O-{seq:02d}", sched, arr, dep]


def frame(rows):
    return pd.DataFrame(rows, columns=COLS)


T8 = 8 * 3600


def test_interpolation_in_cumulative_distance():
    stops = make_stops([0, 400, 1000, 1500])
    events = frame([event("t", 1, T8, T8, T8), event("t", 4, T8 + 360, T8 + 360, T8 + 360)])
    cleaned, ledger = clean.clean_events(events, stops)
    got = cleaned.set_index("stop_seq")
    assert got.loc[2, "observed_dep"] == T8 + 96  # 08:01:36
    assert got.loc[3, "observed_dep"] == T8 + 240  # 08:04:00
    assert list(got["status"]) == ["observed", "interpolated", "interpolated", "observed"]
    assert clean.ledger_dict(ledger)["interpolated"] == 2


def test_six_stop_gap_stays_unknown_and_makes_no_headway():
    stops = make_stops([i * 500 for i in range(10)])
    rows = []
    for n, trip in enumerate(["a", "b", "c"]):
        base = T8 + n * 600
        for seq in range(1, 11):
            if trip == "b" and 3 <= seq <= 8:
                continue
            t = base + (seq - 1) * 120
            rows.append(event(trip, seq, t, t, t + 10))
    cleaned, ledger = clean.clean_events(frame(rows), stops)
    b = cleaned[cleaned["trip_id"] == "b"].set_index("stop_seq")
    assert list(b.loc[3:8, "status"]) == ["unknown"] * 6
    assert b.loc[3:8, "observed_dep"].isna().all()
    assert b.loc[3:8, "scheduled_dep"].notna().all()
    assert clean.ledger_dict(ledger)["unknown"] == 6
    hw = headways.build_headways(cleaned)
    gap_stops = hw.observed[hw.observed["stop_seq"].between(3, 8)]
    assert gap_stops.empty  # a->b, b->c and the bridge a->c are all dropped
    assert (hw.observed["h"] <= 2 * hw.observed["h_ref"].fillna(600)).all()
    assert len(hw.scheduled[hw.scheduled["stop_seq"].between(3, 8)]) == 12  # schedule is complete


def test_edge_gaps_stay_unknown():
    stops = make_stops([0, 500, 1000, 1500])
    events = frame(
        [event("t", 2, T8 + 100, T8 + 100, T8 + 110), event("t", 3, T8 + 200, T8 + 200, T8 + 210)]
    )
    cleaned, _ = clean.clean_events(events, stops)
    assert list(cleaned["status"]) == ["unknown", "observed", "observed", "unknown"]
    assert cleaned["place_dep"].notna().all()


def test_duplicates_and_backwards_events_are_dropped():
    stops = make_stops([0, 500, 1000, 1500, 2000])
    rows = [event("t", s, T8 + s * 100, T8 + s * 100, T8 + s * 100 + 10) for s in range(1, 6)]
    rows.append(rows[1])  # exact duplicate
    rows[3] = event("t", 4, T8 + 400, T8 + 120, T8 + 125)  # goes backwards in time
    cleaned, ledger = clean.clean_events(frame(rows), stops)
    counts = clean.ledger_dict(ledger)
    assert counts["duplicate"] == 1 and counts["non_monotonic"] == 1
    assert counts["interpolated"] == 1 and counts["rows_out"] == 5
    assert cleaned.set_index("stop_seq").loc[4, "status"] == "interpolated"


def test_first_event_of_a_trip_is_dropped_only_when_it_departs_before_it_arrives():
    stops = make_stops([0, 500, 1000])
    rows = [event("bad", 1, T8, T8 + 50, T8 + 20)] + [
        event("bad", s, T8 + s * 100, T8 + s * 100, T8 + s * 100 + 10) for s in (2, 3)
    ]
    rows += [event("ok", s, T8 + s * 100, T8 + s * 100, T8 + s * 100 + 10) for s in (1, 2, 3)]
    cleaned, ledger = clean.clean_events(frame(rows), stops)
    assert clean.ledger_dict(ledger)["non_monotonic"] == 1
    assert cleaned[cleaned["trip_id"] == "bad"]["status"].tolist() == [
        "unknown", "observed", "observed",
    ]  # fmt: skip
    assert (cleaned[cleaned["trip_id"] == "ok"]["status"] == "observed").all()


def test_a_corrupt_late_timestamp_also_flags_the_good_events_after_it():
    """Known limit: only the running maximum is checked, so one too-late event spreads."""
    stops = make_stops([0, 500, 1000, 1500])
    rows = [event("t", s, T8 + s * 100, T8 + s * 100, T8 + s * 100 + 10) for s in range(1, 5)]
    rows[1] = event("t", 2, T8 + 200, T8 + 5000, T8 + 5010)  # corrupt: an hour too late
    cleaned, ledger = clean.clean_events(frame(rows), stops)
    assert clean.ledger_dict(ledger)["non_monotonic"] == 2  # the two good events after it
    status = cleaned.set_index("stop_seq")["status"]
    assert status.tolist()[1] == "observed" and status.tolist()[2:] == ["unknown", "unknown"]


def test_seeded_ledger_matches_the_planted_faults(pipe):
    truth = pipe.data.truth["faults"]
    got = clean.ledger_dict(pipe.ledger)
    assert got["duplicate"] == truth["duplicates"] > 0
    assert got["non_monotonic"] == truth["non_monotonic"] > 0
    assert got["interpolated"] == truth["short_gap_events"] + truth["non_monotonic"]
    assert got["unknown"] == truth["long_gap_events"] == 6 * truth["long_gap_trips"]


def test_cleaned_grid_is_complete_and_monotonic(pipe):
    c = pipe.cleaned
    counts = c.groupby("trip_id").size()
    n_stops = (
        c.groupby("trip_id")["route"]
        .first()
        .map({"3": 28, "7": 30, "12": 32, "21": 36, "30": 34, "44": 40})
    )
    assert (counts == n_stops).all()
    known = c[c["status"] != "unknown"].sort_values(["trip_id", "stop_seq"])
    assert (known.groupby("trip_id")["observed_dep"].diff().dropna() > 0).all()
