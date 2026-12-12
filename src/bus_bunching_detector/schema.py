"""Column layouts shared by the exporter and the Tableau workbook registry."""

from __future__ import annotations

STOP_COLUMNS = [
    "route",
    "direction",
    "stop_seq",
    "stop_id",
    "cum_dist_m",
    "is_timepoint",
    "lat",
    "lon",
]
EVENT_COLUMNS = [
    "service_day",
    "vehicle_id",
    "trip_id",
    "route",
    "direction",
    "stop_seq",
    "stop_id",
    "scheduled_dep",
    "observed_arr",
    "observed_dep",
]
STRING_COLUMNS = ["route", "direction", "stop_id", "trip_id", "vehicle_id", "band", "freq_class"]

# Counts and sums carried by stop_hour.csv and route_band.csv. Headway sums are in minutes.
SUM_COLUMNS = [
    "n_headways",
    "n_sched_headways",
    "sum_h_sched",
    "sum_h_sched_sq",
    "sum_h_obs",
    "sum_h_obs_sq",
    "n_bunched",
    "n_gapped",
    "otp_n",
    "otp_on_time",
    "otp_early",
    "otp_late",
]
STOP_HOUR_COLUMNS = [
    "route",
    "direction",
    "stop_seq",
    "stop_id",
    "lat",
    "lon",
    "hour",
    "band",
    "freq_class",
    "n_headways",
    "n_sched_headways",
    "sum_h_sched",
    "sum_h_sched_sq",
    "sum_h_obs",
    "sum_h_obs_sq",
    "coverage",
    "n_bunched",
    "n_gapped",
    "otp_n",
    "otp_on_time",
    "otp_early",
    "otp_late",
]
ROUTE_BAND_COLUMNS = ["route", "direction", "band", "freq_class", *SUM_COLUMNS, "coverage"]
ONSET_COLUMNS = [
    "route",
    "direction",
    "band",
    "onset_found",
    "breakpoint_seq",
    "stop_id",
    "lat",
    "lon",
    "slope_before",
    "slope_after",
    "rss_reduction",
    "n_stops",
]
MAREY_COLUMNS = [
    "trip_id",
    "vehicle_id",
    "stop_seq",
    "cum_dist_m",
    "observed_dep",
    "scheduled_dep",
    "interpolated",
]

# Tableau datatype per exported column.
DATATYPES = {
    "route": "string",
    "direction": "string",
    "stop_id": "string",
    "band": "string",
    "freq_class": "string",
    "trip_id": "string",
    "vehicle_id": "string",
    "stop_seq": "integer",
    "hour": "integer",
    "cum_dist_m": "integer",
    "onset_found": "integer",
    "breakpoint_seq": "integer",
    "n_stops": "integer",
    "interpolated": "integer",
    "observed_dep": "integer",
    "scheduled_dep": "integer",
    "n_headways": "integer",
    "n_sched_headways": "integer",
    "n_bunched": "integer",
    "n_gapped": "integer",
    "otp_n": "integer",
    "otp_on_time": "integer",
    "otp_early": "integer",
    "otp_late": "integer",
}

CSV_FILES = {
    "stop_hour": STOP_HOUR_COLUMNS,
    "route_band": ROUTE_BAND_COLUMNS,
    "onset": ONSET_COLUMNS,
    "marey": MAREY_COLUMNS,
}


def datatype(column: str) -> str:
    return DATATYPES.get(column, "real")
