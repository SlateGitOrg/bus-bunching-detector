# bus-bunching-detector

[![CI](https://github.com/SlateGitOrg/bus-bunching-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/bus-bunching-detector/actions/workflows/ci.yml)

![bus-bunching-detector](assets/hero.png)

bus-bunching-detector scores frequent bus routes on excess wait time (EWT) instead of on-time percentage, and finds the stop where bunching starts. It cleans AVL stop events, builds observed and scheduled headways, computes EWT as a ratio of summed headways, fits a two-segment line to the headway CV along each route to locate the onset, and exports the sums to CSVs behind a generated Tableau workbook with a Marey diagram. A validator checks the workbook against the CSVs and evaluates its calculated fields to compare them with Python. All data is synthetic and seeded; the bunching, early departures and data faults are planted and recovered by tests.

## The problem

A service-planning team reports one KPI for every route: on-time performance at timepoints (departing between 1 minute early and 5 minutes late). On routes that run every 10 minutes or better, riders turn up without a timetable, so what they experience is the gap between buses. Two buses running together followed by a 13-minute gap can be on time at every timepoint while the average wait rises by 40%. Planners also cannot see where along the route bunching begins, so they add recovery time at the terminus when the cause is a busy interchange halfway along.

## How it works

```mermaid
flowchart LR
    A[AVL stop events<br/>and stop table] --> B[clean:<br/>duplicates, backwards events,<br/>gap-aware interpolation]
    B --> C[observed and scheduled<br/>headways, unknown events<br/>never bridged]
    C --> D[EWT and OTP<br/>by stop-hour]
    C --> E[headway CV by stop<br/>two-segment onset fit]
    D --> F[export: sums of h and h^2<br/>as CSVs]
    E --> F
    F --> G[Tableau workbook<br/>with Marey diagram]
    G --> H[validate-twb:<br/>XML, fields, calc evaluator]
```

- `clean` drops exact duplicate events and events that go backwards in time along a trip, and fills a gap of up to 3 consecutive missing stops by linear interpolation in cumulative distance. Longer gaps stay `unknown`. A ledger counts rows by reason.
- `headways` orders departures per route, direction and stop and takes consecutive differences. A headway that involves an `unknown` event is dropped, not bridged.
- `metrics` classes a stop-hour as high-frequency with at least 5 scheduled departures. High-frequency rows get SWT = sum(h_s^2) / (2 sum(h_s)), AWT likewise from observed headways, EWT = AWT - SWT, headway CV, bunched share (h_o < 0.5 h_s) and gapped share (h_o > 1.5 h_s). Low-frequency rows get timepoint OTP, early share and late share. Every roll-up sums h and h^2 first.
- `onset` fits two line segments to the headway CV by stop sequence, choosing the breakpoint by least squares over interior stops. An onset needs at least a 50% residual reduction against one line, a second slope of at least 0.01 CV per stop and at least 3x the first slope.
- `export` writes `tableau/data/*.csv` and `tableau/Headways.twb`. `render` draws the Route 12 PM peak Marey diagram. `validate-twb` checks the workbook. The Onset Map worksheet puts Tableau's generated Latitude and Longitude fields (semantic roles on `lat` and `lon`) on columns and rows, so Tableau draws a map; the validator rejects plain lat/lon measures there.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

bus-bunching-detector generate --seed 42 --days 5   # raw events go to .tmp/work/
bus-bunching-detector clean
bus-bunching-detector headways
bus-bunching-detector metrics --route 12 --route 7
bus-bunching-detector onset --route 12 --route 7
bus-bunching-detector export                        # CSVs and Headways.twb in tableau/
bus-bunching-detector render                        # assets/marey_route12.png
bus-bunching-detector validate-twb tableau/Headways.twb
pytest -q
```

Open `tableau/Headways.twb` in Tableau Desktop. The data sources are text files read from the relative `data/` directory.

## Example output

Produced by the commands above with seed 42 and 5 weekdays.

```text
cleaning ledger
reason         count
rows_in        133965
duplicate      402
non_monotonic  134
interpolated   291
unknown        120
rows_out       133840
```

`metrics --route 12 --route 7`:

```text
route  direction  band     freq_class  otp   ewt   bunched
7      outbound   AM peak  high        94.2  0.07  0.4
7      outbound   Midday   high        90.7  0.05  0.1
7      outbound   PM peak  high        89.5  0.08  0.1
7      outbound   Evening  high        94.4  0.04  0.0
...
12     outbound   AM peak  high        94.9  0.07  0.2
12     outbound   Midday   high        91.9  0.03  0.0
12     outbound   PM peak  high        90.2  0.47  8.7
12     outbound   Evening  high        93.4  0.04  0.0
...

OTP and bunched are percentages, EWT is minutes; bunched = headway < 0.5 x schedule.
high-frequency network:
band     ewt
AM peak  0.06
Midday   0.04
PM peak  0.13
Evening  0.04
```

The planted bunching is confined to the PM peak: the delay is applied to trips whose scheduled time at the mid-route reference stop is 15:30 to 18:30, and is skipped when the trip behind would finish after 18:30, so the Evening band shows no onset. A few trips whose first delayed stops are scheduled just before 15:30 add a little to Midday, which stays below the onset rules.

Route 12 outbound in the PM peak is on time 90.2% of the time at timepoints and still has 8.7% of headways under half the schedule. The route-level EWT of 0.47 minutes averages over all 32 stops; it exceeds 1 minute at every stop from 27 onward (asserted in the tests).

`onset --route 12 --route 7`:

```text
route  direction  band     result    breakpoint_seq  stop_id  slope_before  slope_after  rss_reduction
7      outbound   AM peak  no onset                           0.0127        0.0049       0.75
...
7      outbound   PM peak  no onset                           0.0129        0.0038       0.88
...
12     outbound   PM peak  onset     15              12-O-15  0.0074        0.0332       0.99
...
```

Route 12 outbound PM peak:

![Route 12 PM peak Marey diagram](assets/marey_route12.png)

`validate-twb`:

```text
ok   XML parses
ok   datasource stop_hour: 22 columns, 6 calculations
ok   datasource stop_hour: 1446 workbook-versus-Python comparisons
ok   datasource route_band: 17 columns, 6 calculations
ok   datasource route_band: 330 workbook-versus-Python comparisons
ok   datasource onset: 12 columns, 0 calculations
ok   datasource marey: 7 columns, 0 calculations
ok   4 worksheets
workbook is valid
```

## Design decisions

- **Ratio of sums, exported as sums.** The CSVs carry sum(h) and sum(h^2) per stop-hour, not EWT. Tableau re-aggregates with SUM at any level, so a route or network figure is the ratio of totals. Averaging stop EWTs gives a different number (1.111 against 0.833 in the test fixture). The cost is a wider table.
- **Gaps are dropped, not bridged.** A headway touching an `unknown` event is discarded and each stop-hour records its coverage. Bridging would create one long headway and inflate EWT. The cost is fewer headways at faulty stops.
- **Interpolation limited to 3 stops.** Short gaps are filled in cumulative distance, which respects uneven stop spacing; longer gaps are too uncertain to fill.
- **Onset from CV, with strict acceptance rules.** Accumulating running-time noise alone gives a concave CV profile, so a bare best breakpoint would find "onsets" everywhere. The RSS, slope and 3x-slope rules reject those. The cost is that weak, gradual bunching reports no onset.
- **Backwards check looks only at earlier events.** An event is dropped when it arrives before the latest earlier departure of its trip or departs before it arrives. A single corrupt too-late timestamp would therefore also drop the good events after it; the planted faults are early timestamps, which it handles. A look-ahead check would misread a genuine early event as the cause of the previous one.
- **Workbook generated from a field registry.** The .twb, the validator and the Python reference share one list of fields and calculations, so a caption or formula edit is caught. The cost is that the workbook is not hand-editable without updating the registry.
- **A calculation subset evaluator instead of Tableau.** `validate-twb` evaluates SUM, arithmetic, IF and comparisons itself and compares with Python at stop, route and network level. It does not prove how Tableau renders the sheets.

## Testing

82 tests pass (`pytest -q`, also run with `GITHUB_ACTIONS=true CI=true COLUMNS=80`; CI installs the versions pinned in `uv.lock`). They include hand fixtures (SWT 5.0, AWT 6.6, EWT 1.6), a hypothesis property for AWT, interpolation and gap handling, cleaning ledger counts equal to `truth.json`, recovery of the Route 12 onset and the Route 3 early departures, workbook validation failures, and byte-identical exports for the same seed, and a check that the committed CSVs and workbook equal the seed 42, 5-day export and validate against each other.

## Project layout

```text
src/bus_bunching_detector/
  synth.py      seeded AVL feed with planted patterns and truth.json
  clean.py      duplicates, backwards events, interpolation, ledger
  headways.py   observed and scheduled headways, coverage
  metrics.py    SWT, AWT, EWT, CV, OTP, roll-ups
  onset.py      two-segment fit of headway CV
  export.py     CSV export
  schema.py     field registry
  workbook.py   Tableau workbook generator
  calc.py       evaluator for the calculation subset
  validate.py   workbook validator
  render.py     Marey diagram PNG
  cli.py        typer commands
tableau/        Headways.twb and data/*.csv
tests/
```

## License

MIT
