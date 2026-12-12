"""Seeded synthetic AVL feed with planted bunching, early departures and data faults.

Six routes run in two directions on a fictional street grid. Every weekday has the same
timetable. Headways are set by the scheduled time at each route's reference stop (the middle
stop), so a frequency change reaches the later stops at the right clock time. Planted patterns
and their parameters are written to ``truth.json`` so tests can check that the analysis
recovers them.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bus_bunching_detector.bands import DIRECTIONS
from bus_bunching_detector.schema import EVENT_COLUMNS

SPEED_MPS = 5.0
DWELL_S = 20.0
RUN_CV = 0.08
DWELL_CV = 0.25
ORIGIN_SD_S = 5.0
SERVICE_START_S = 6 * 3600
SERVICE_END_S = 22 * 3600

# Route 12 outbound: bunching starts at the interchange (stop 14) in the PM peak.
BUNCH_ROUTE = "12"
BUNCH_DIRECTION = "outbound"
BUNCH_FIRST_STOP = 14
BUNCH_DELAY_S_PER_STOP = 18.0
# PM peak (15:30-18:30) as scheduled clock time at the mid-route reference stop. A trip is also
# left undelayed when the trip behind it would end after 18:30, because the headway after a
# delayed trip is banded by the next trip's schedule; so no bunching lands in the Evening band.
# Trips whose first delayed stops fall a few minutes before 15:30 still add a little to Midday.
BUNCH_WINDOW_S = (15 * 3600 + 1800, 18 * 3600 + 1800)
# Route 3 outbound: a share of trips leave timepoint stop 10 early.
EARLY_ROUTE = "3"
EARLY_STOP = 10
EARLY_SHARE = 0.15
EARLY_RANGE_S = (120, 180)
EARLY_RAMP = {8: 1 / 3, 9: 2 / 3, 10: 1.0, 11: 2 / 3, 12: 1 / 3}

SHORT_GAP_TRIP_SHARE = 0.02
LONG_GAP_TRIP_SHARE = 0.005
LONG_GAP_STOPS = 6
DUPLICATE_EVENT_SHARE = 0.003
BACKWARDS_EVENT_SHARE = 0.001


@dataclass(frozen=True)
class RouteSpec:
    route: str
    n_stops: int
    peak_headway_min: int
    midday_headway_min: int
    evening_headway_min: int
    high_frequency: bool


ROUTES: tuple[RouteSpec, ...] = (
    RouteSpec("3", 28, 20, 30, 30, False),
    RouteSpec("7", 30, 6, 10, 12, True),
    RouteSpec("12", 32, 8, 10, 12, True),
    RouteSpec("21", 36, 10, 12, 12, True),
    RouteSpec("30", 34, 20, 30, 30, False),
    RouteSpec("44", 40, 30, 30, 30, False),
)


@dataclass
class SynthData:
    stops: pd.DataFrame
    events: pd.DataFrame
    truth: dict


def stop_id(route: str, direction: str, seq: int) -> str:
    return f"{route}-{'O' if direction == 'outbound' else 'I'}-{seq:02d}"


def make_stops(seed: int) -> pd.DataFrame:
    """Stops for every route and direction; inbound reuses the outbound street positions."""
    rows = []
    for spec in ROUTES:
        n = spec.n_stops
        rng = np.random.default_rng([seed, 1, int(spec.route)])
        spacing = rng.integers(400, 701, size=n - 1)
        heading = rng.uniform(0, 2 * math.pi) + np.cumsum(rng.normal(0, 0.12, size=n - 1))
        x = np.concatenate([[0.0], np.cumsum(spacing * np.cos(heading))])
        y = np.concatenate([[0.0], np.cumsum(spacing * np.sin(heading))])
        lat0 = 45.0 + rng.uniform(-0.05, 0.05)
        lon0 = 9.0 + rng.uniform(-0.05, 0.05)
        lat = lat0 + y / 111_320.0
        lon = lon0 + x / (111_320.0 * math.cos(math.radians(lat0)))
        for direction in DIRECTIONS:
            sp, la, lo = (
                (spacing, lat, lon)
                if direction == "outbound"
                else (
                    spacing[::-1],
                    lat[::-1],
                    lon[::-1],
                )
            )
            cum = np.concatenate([[0], np.cumsum(sp)]).astype(int)
            for i in range(n):
                seq = i + 1
                rows.append(
                    {
                        "route": spec.route,
                        "direction": direction,
                        "stop_seq": seq,
                        "stop_id": stop_id(spec.route, direction, seq),
                        "cum_dist_m": int(cum[i]),
                        "is_timepoint": int(seq % 5 == 0),
                        "lat": round(float(la[i]), 5),
                        "lon": round(float(lo[i]), 5),
                    }
                )
    return pd.DataFrame(rows)


def scheduled_offsets(cum_dist: np.ndarray) -> np.ndarray:
    """Scheduled departure offset (s) of every stop from the first stop's departure."""
    seg = np.diff(cum_dist) / SPEED_MPS
    return np.concatenate([[0.0], np.cumsum(seg + DWELL_S)])


def headway_s(spec: RouteSpec, ref_time_s: float) -> int:
    minutes = spec.midday_headway_min
    if (
        7 * 3600 <= ref_time_s < 9 * 3600 + 1800
        or 15 * 3600 + 1800 <= ref_time_s < 18 * 3600 + 1800
    ):
        minutes = spec.peak_headway_min
    elif ref_time_s >= 18 * 3600 + 1800:
        minutes = spec.evening_headway_min
    return minutes * 60


def timetable(spec: RouteSpec, offsets: np.ndarray) -> np.ndarray:
    """Origin departure times (s). Headways follow the clock at the reference stop."""
    ref_offset = offsets[spec.n_stops // 2 - 1]
    times = []
    t = float(SERVICE_START_S)
    while t < SERVICE_END_S:
        times.append(int(round(t)))
        t += headway_s(spec, t + ref_offset)
    return np.array(times, dtype=float)


def _lognormal(rng: np.random.Generator, cv: float, size) -> np.ndarray:
    sigma = math.sqrt(math.log(1 + cv * cv))
    return np.exp(-sigma * sigma / 2 + sigma * rng.standard_normal(size))


def simulate_group(
    spec: RouteSpec, direction: str, day: int, cum_dist: np.ndarray, seed: int
) -> tuple[pd.DataFrame, dict]:
    """Events of one route, direction and day, with planted patterns applied."""
    rng = np.random.default_rng([seed, 2, int(spec.route), DIRECTIONS.index(direction), day])
    n = spec.n_stops
    offsets = scheduled_offsets(cum_dist)
    origins = timetable(spec, offsets)
    trips = len(origins)
    seg_s = np.diff(cum_dist) / SPEED_MPS
    run = seg_s[None, :] * _lognormal(rng, RUN_CV, (trips, n - 1))
    dwell = DWELL_S * _lognormal(rng, DWELL_CV, (trips, n))
    dep = np.empty((trips, n))
    arr = np.empty((trips, n))
    dep[:, 0] = origins + rng.normal(0, ORIGIN_SD_S, trips)
    arr[:, 0] = dep[:, 0] - dwell[:, 0]
    for s in range(1, n):
        arr[:, s] = dep[:, s - 1] + run[:, s - 1]
        dep[:, s] = arr[:, s] + dwell[:, s]

    planted: dict = {}
    if spec.route == BUNCH_ROUTE and direction == BUNCH_DIRECTION:
        ref_time = origins + offsets[n // 2 - 1]
        last = origins + offsets[-1]  # scheduled time at the final stop
        last_next = np.append(last[1:], np.inf)
        inside = (ref_time >= BUNCH_WINDOW_S[0]) & (last_next < BUNCH_WINDOW_S[1])
        in_window = np.flatnonzero(inside)
        delayed = in_window[::2]
        seqs = np.arange(1, n + 1)
        extra = BUNCH_DELAY_S_PER_STOP * np.maximum(0, seqs - (BUNCH_FIRST_STOP - 1))
        dep[delayed] += extra
        arr[delayed] += extra
        planted["delayed_trips"] = int(len(delayed))
    if spec.route == EARLY_ROUTE and direction == "outbound":
        count = int(round(EARLY_SHARE * trips))
        early = np.sort(rng.choice(trips, size=count, replace=False))
        delta = rng.uniform(*EARLY_RANGE_S, size=count)
        weight = np.zeros(n)
        for seq, w in EARLY_RAMP.items():
            weight[seq - 1] = w
        shift = delta[:, None] * weight[None, :]
        dep[early] -= shift
        arr[early] -= shift
        planted["early_trips"] = count

    sched = origins[:, None] + offsets[None, :]
    fleet = int(math.ceil(offsets[-1] / (min(spec.peak_headway_min, 10) * 60))) + 4
    code = "O" if direction == "outbound" else "I"
    trip_ids = [f"d{day}-{spec.route}-{code}-{i:03d}" for i in range(trips)]
    vehicles = [f"{spec.route}{code}-{i % fleet:02d}" for i in range(trips)]
    seq = np.arange(1, n + 1)
    frame = pd.DataFrame(
        {
            "service_day": day,
            "vehicle_id": np.repeat(vehicles, n),
            "trip_id": np.repeat(trip_ids, n),
            "route": spec.route,
            "direction": direction,
            "stop_seq": np.tile(seq, trips),
            "stop_id": np.tile([stop_id(spec.route, direction, int(q)) for q in seq], trips),
            "scheduled_dep": np.rint(sched).astype(int).ravel(),
            "observed_arr": np.rint(arr).astype(int).ravel(),
            "observed_dep": np.rint(dep).astype(int).ravel(),
        }
    )
    return frame[EVENT_COLUMNS], planted


def inject_faults(
    events: pd.DataFrame, n_stops: dict[tuple[str, str], int], seed: int
) -> tuple[pd.DataFrame, dict]:
    """Remove, duplicate and corrupt events. Every fault touches a different trip."""
    rng = np.random.default_rng([seed, 3])
    trip_ids = events["trip_id"].drop_duplicates().to_numpy()
    first = events.drop_duplicates("trip_id").set_index("trip_id")
    total = len(events)
    n_trips = len(trip_ids)
    perm = rng.permutation(n_trips)
    k_short = int(round(SHORT_GAP_TRIP_SHARE * n_trips))
    k_long = int(round(LONG_GAP_TRIP_SHARE * n_trips))
    short_trips = trip_ids[perm[:k_short]]
    long_trips = trip_ids[perm[k_short : k_short + k_long]]
    rest = perm[k_short + k_long :]
    half = len(rest) // 2
    dup_pool = trip_ids[rest[:half]]
    back_pool = trip_ids[rest[half:]]

    def stops_of(trip: str) -> int:
        row = first.loc[trip]
        return n_stops[(row["route"], row["direction"])]

    gaps = []
    for trips, kind in ((short_trips, "short"), (long_trips, "long")):
        for trip in trips:
            n = stops_of(trip)
            length = int(rng.integers(1, 4)) if kind == "short" else LONG_GAP_STOPS
            start = int(rng.integers(2, n - length + 1))
            gaps.append((str(trip), start, length, kind))
    removed = {(t, s) for t, a, ln, _ in gaps for s in range(a, a + ln)}
    keys = list(zip(events["trip_id"], events["stop_seq"], strict=True))
    keep = np.array([k not in removed for k in keys])

    n_back = int(round(BACKWARDS_EVENT_SHARE * total))
    back_trips = back_pool[rng.permutation(len(back_pool))[:n_back]]
    ev = events.copy()
    backwards = []
    index = {k: i for i, k in enumerate(keys)}
    obs_dep = ev["observed_dep"].to_numpy().copy()
    obs_arr = ev["observed_arr"].to_numpy().copy()
    for trip in back_trips:
        n = stops_of(trip)
        seq = int(rng.integers(2, n))
        prev = obs_dep[index[(trip, seq - 1)]]
        i = index[(trip, seq)]
        obs_dep[i] = prev - int(rng.integers(30, 301))
        obs_arr[i] = obs_dep[i] - 5
        backwards.append((str(trip), seq))
    ev["observed_dep"] = obs_dep
    ev["observed_arr"] = obs_arr
    ev = ev[keep]

    n_dup = int(round(DUPLICATE_EVENT_SHARE * total))
    pool_rows = np.flatnonzero(ev["trip_id"].isin(dup_pool).to_numpy())
    dup_rows = np.sort(rng.choice(pool_rows, size=n_dup, replace=False))
    dups = ev.iloc[dup_rows]
    duplicates = [(str(t), int(s)) for t, s in zip(dups["trip_id"], dups["stop_seq"], strict=True)]
    ev = pd.concat([ev, dups], ignore_index=True)
    ev = ev.sort_values(
        ["service_day", "observed_arr", "trip_id", "stop_seq"], kind="stable"
    ).reset_index(drop=True)

    short = [g for g in gaps if g[3] == "short"]
    long = [g for g in gaps if g[3] == "long"]
    faults = {
        "duplicates": len(duplicates),
        "non_monotonic": len(backwards),
        "short_gap_trips": len(short),
        "short_gap_events": int(sum(g[2] for g in short)),
        "long_gap_trips": len(long),
        "long_gap_events": int(sum(g[2] for g in long)),
        "duplicate_events": sorted(duplicates),
        "backwards_events": sorted(backwards),
        "short_gaps": sorted([g[:3] for g in short]),
        "long_gaps": sorted([g[:3] for g in long]),
    }
    return ev, faults


def generate(seed: int = 42, days: int = 5) -> SynthData:
    """Build stops, raw AVL events and the truth record for ``days`` weekdays."""
    stops = make_stops(seed)
    frames = []
    planted: dict[str, dict] = {}
    n_stops = {}
    for spec in ROUTES:
        for direction in DIRECTIONS:
            n_stops[(spec.route, direction)] = spec.n_stops
            cum = (
                stops[(stops["route"] == spec.route) & (stops["direction"] == direction)]
                .sort_values("stop_seq")["cum_dist_m"]
                .to_numpy(dtype=float)
            )
            for day in range(days):
                frame, info = simulate_group(spec, direction, day, cum, seed)
                frames.append(frame)
                for key, value in info.items():
                    planted.setdefault(key, {})
                    label = f"{spec.route}-{direction}"
                    planted[key][label] = planted[key].get(label, 0) + value
    clean_events = pd.concat(frames, ignore_index=True)
    events, faults = inject_faults(clean_events, n_stops, seed)
    truth = {
        "seed": seed,
        "days": days,
        "bunching": {
            "route": BUNCH_ROUTE,
            "direction": BUNCH_DIRECTION,
            "onset_stop_seq": BUNCH_FIRST_STOP - 1,
            "interchange_stop_seq": BUNCH_FIRST_STOP,
            "interchange_stop_id": stop_id(BUNCH_ROUTE, BUNCH_DIRECTION, BUNCH_FIRST_STOP),
            "delay_min_per_stop": BUNCH_DELAY_S_PER_STOP / 60,
            "scheduled_window_s": list(BUNCH_WINDOW_S),
            "delayed_trips": planted.get("delayed_trips", {}),
        },
        "early_departures": {
            "route": EARLY_ROUTE,
            "direction": "outbound",
            "stop_seq": EARLY_STOP,
            "share": EARLY_SHARE,
            "range_s": list(EARLY_RANGE_S),
            "early_trips": planted.get("early_trips", {}),
        },
        "faults": faults,
    }
    return SynthData(stops=stops, events=events, truth=truth)


def write_dataset(data: SynthData, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    data.stops.to_csv(directory / "stops.csv", index=False)
    data.events.to_csv(directory / "events.csv", index=False)
    (directory / "truth.json").write_text(
        json.dumps(data.truth, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


def read_dataset(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    dtypes = {"route": str, "direction": str, "stop_id": str, "trip_id": str, "vehicle_id": str}
    stops = pd.read_csv(directory / "stops.csv", dtype=dtypes)
    events = pd.read_csv(directory / "events.csv", dtype=dtypes)
    return stops, events
