import numpy as np

from bus_bunching_detector import synth


def test_stop_geometry_and_timepoints():
    stops = synth.make_stops(42)
    counts = stops.groupby(["route", "direction"]).size()
    assert counts.min() == 28 and counts.max() == 40
    assert counts.groupby("route").nunique().eq(1).all()
    for _, g in stops.groupby(["route", "direction"]):
        gaps = g.sort_values("stop_seq")["cum_dist_m"].diff().dropna()
        assert gaps.between(400, 700).all()
    assert set(stops.loc[stops["is_timepoint"] == 1, "stop_seq"] % 5) == {0}
    assert len(stops[(stops.route == "12") & (stops.direction == "outbound")]) == 32


def test_same_seed_gives_identical_data():
    a = synth.generate(7, 1)
    b = synth.generate(7, 1)
    assert a.events.equals(b.events) and a.stops.equals(b.stops) and a.truth == b.truth
    c = synth.generate(8, 1)
    assert not a.events.equals(c.events)


def test_timetable_headways_by_route():
    stops = synth.make_stops(1)
    for spec, peak in ((synth.ROUTES[1], 360), (synth.ROUTES[2], 480), (synth.ROUTES[3], 600)):
        cum = stops[(stops.route == spec.route) & (stops.direction == "outbound")][
            "cum_dist_m"
        ].to_numpy(float)
        times = synth.timetable(spec, synth.scheduled_offsets(cum))
        assert synth.SERVICE_START_S <= times.min() and times.max() < synth.SERVICE_END_S
        assert np.min(np.diff(times)) == peak


def test_truth_records_every_fault(pipe):
    faults = pipe.data.truth["faults"]
    assert len(faults["duplicate_events"]) == faults["duplicates"]
    assert len(faults["backwards_events"]) == faults["non_monotonic"]
    assert all(length <= 3 for _, _, length in faults["short_gaps"])
    assert all(length == 6 for _, _, length in faults["long_gaps"])
    bunching = pipe.data.truth["bunching"]
    assert bunching["interchange_stop_seq"] == 14 and bunching["delay_min_per_stop"] == 0.3
