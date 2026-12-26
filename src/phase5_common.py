"""
O5.2 - Shared real-data setup for the Staten Island case study, mirroring
phase4_common.py's structure but adapted for what this dataset actually
provides.

Real, honest limitation vs SF: no per-unit dispatch records, so two things
SF derived directly from data must be estimated here instead:

  - Fleet size: SF used the real median distinct-units-active-per-day. Here,
    with no unit identifier at all, fleet size is estimated from aggregate
    workload via a standard Erlang-style calculation: total annual busy-
    minutes (calls/year x mean total service time) divided by available
    minutes/year at a target utilization - a legitimate EMS system-design
    technique for exactly this situation (no unit-level data), not a
    workaround invented for convenience.

  - Station basing: SF used real per-station MEDIC dispatch shares. Here,
    each ZIP-code zone's call volume is assigned to its nearest firehouse,
    and the estimated fleet is distributed across firehouses in proportion
    to that assigned volume - a reasonable proxy given no direct station-
    level assignment data exists, but a proxy nonetheless.
"""
import ast
import sys

import numpy as np
import pandas as pd
from scipy import stats

STATIONS_PATH = "data/processed/nyc_staten_island_firehouses.csv"
ZONES_PATH = "data/processed/staten_island_zones.csv"
CALLS_PATH = "data/raw/nyc_staten_island_ems_2019_2023.parquet"
STATION_ZONE_PATH = "data/processed/staten_island_station_zone_traveltime_min.csv"
STATION_STATION_PATH = "data/processed/staten_island_station_station_traveltime_min.csv"
SERVICE_FITS_PATH = "data/processed/staten_island_service_time_fits.csv"
DEMAND_PATH = "data/processed/staten_island_demand_rates.csv"
TEST_YEAR = 2023
TARGET_UTILIZATION = 0.26  # planning target used to back out fleet size from workload

DIST_MAP = {"weibull_min": stats.weibull_min, "gamma": stats.gamma, "lognorm": stats.lognorm}


def load_service_sampler(rng):
    fits = pd.read_csv(SERVICE_FITS_PATH)
    fits["best_params"] = fits["best_params"].apply(ast.literal_eval)
    row = {r["interval"]: r for _, r in fits.iterrows()}

    def sample_one(interval):
        r = row[interval]
        dist = DIST_MAP[r["best_dist"]]
        return float(dist.rvs(*r["best_params"], random_state=rng))

    def sampler():
        return sample_one("on_scene_min"), sample_one("transport_min"), sample_one("turnaround_min")

    return sampler, sample_one


def estimate_fleet_size(fits_df, n_calls_per_year):
    row = {r["interval"]: r for _, r in fits_df.iterrows()}
    mean_total_service = sum(row[k]["mean_min"] for k in
                              ["dispatch_delay_min", "travel_min_reference", "on_scene_min",
                               "transport_min", "turnaround_min"])
    busy_minutes_per_year = n_calls_per_year * mean_total_service
    minutes_per_unit_year = 365.25 * 24 * 60
    fleet = busy_minutes_per_year / (minutes_per_unit_year * TARGET_UTILIZATION)
    return max(1, round(fleet)), mean_total_service


def load_real_setup():
    print("Loading Staten Island stations, zones, calls, matrices...", file=sys.stderr)
    stations = pd.read_csv(STATIONS_PATH).reset_index(drop=True)
    zones = pd.read_csv(ZONES_PATH)
    zone_ids = list(zones["zone_id"])
    zip_to_zone = dict(zip(zones["zip"].astype(str), zones["zone_id"]))

    sz_matrix = pd.read_csv(STATION_ZONE_PATH, index_col=0).to_numpy()
    ss_matrix = pd.read_csv(STATION_STATION_PATH, index_col=0).to_numpy()

    fits = pd.read_csv(SERVICE_FITS_PATH)

    calls = pd.read_parquet(CALLS_PATH)
    calls = calls.dropna(subset=["zipcode", "incident_datetime", "first_activation_datetime",
                                  "first_on_scene_datetime"]).copy()
    calls["zone_id"] = calls["zipcode"].astype(str).map(zip_to_zone)
    calls = calls.dropna(subset=["zone_id"])
    calls["zone_id"] = calls["zone_id"].astype(int)

    n_calls_per_year = len(calls) / 5
    fleet_size, mean_total_service = estimate_fleet_size(fits, n_calls_per_year)
    print(f"  estimated fleet size (Erlang-style, {TARGET_UTILIZATION:.0%} utilization target): "
          f"{fleet_size} (mean total service time {mean_total_service:.1f} min, "
          f"{n_calls_per_year:.0f} calls/year)", file=sys.stderr)

    # station basing proportional to nearest-station call volume
    zone_col_idx = {zid: i for i, zid in enumerate(zone_ids)}
    nearest_station_per_zone = np.argmin(sz_matrix, axis=0)  # for each zone col, best station row
    calls["nearest_station"] = calls["zone_id"].map(lambda z: nearest_station_per_zone[zone_col_idx[z]])
    train_calls = calls[calls["incident_datetime"].dt.year < TEST_YEAR]
    station_share = train_calls["nearest_station"].value_counts(normalize=True)
    station_share = station_share.reindex(range(len(stations))).fillna(0)
    base_counts = np.floor(station_share.to_numpy() * fleet_size).astype(int)
    remainder = fleet_size - base_counts.sum()
    frac_order = np.argsort(-(station_share.to_numpy() * fleet_size - base_counts))
    for idx in frac_order[:remainder]:
        base_counts[idx] += 1
    ambulance_bases = []
    for station_idx, count in enumerate(base_counts):
        ambulance_bases += [station_idx] * int(count)
    print(f"  fleet distributed across {sum(base_counts > 0)}/{len(stations)} stations", file=sys.stderr)

    train = calls[calls["incident_datetime"].dt.year < TEST_YEAR]
    test = calls[calls["incident_datetime"].dt.year == TEST_YEAR].copy()
    t0 = test["incident_datetime"].min()
    test["t_min"] = (test["incident_datetime"] - t0).dt.total_seconds() / 60.0
    test["real_response_min"] = (
        test["first_on_scene_datetime"] - test["incident_datetime"]
    ).dt.total_seconds() / 60.0
    test["real_drive_only_min"] = (
        test["first_on_scene_datetime"] - test["first_activation_datetime"]
    ).dt.total_seconds() / 60.0

    def dispatch_travel_min(base_idx, zone_id):
        return sz_matrix[base_idx, zone_col_idx[zone_id]]

    # coverage sets: rank-based (N_COVER nearest stations per zone), same
    # rationale as phase4_common.py - immune to any uniform speed-calibration
    # factor since it only affects magnitude, not relative ranking. Smaller
    # N_COVER than SF's 8, proportional to this system's smaller station count.
    N_COVER = 5
    coverage_sets = []
    for j in range(len(zone_ids)):
        order = np.argsort(sz_matrix[:, j])
        coverage_sets.append(list(order[:N_COVER]))

    demand = pd.read_csv(DEMAND_PATH)
    demand_lookup = demand.set_index(["zone_id", "hour_of_week"])["rate_per_occurrence"].to_dict()

    def demand_for_hour(hour_of_week):
        return np.array([demand_lookup.get((zid, hour_of_week), 0.0) for zid in zone_ids])

    def demand_for_hour_smoothed(hour_of_week, window=1):
        hours = [(hour_of_week + d) % 168 for d in range(-window, window + 1)]
        return np.mean([demand_for_hour(h) for h in hours], axis=0)

    return {
        "stations": stations, "zones": zones, "zone_ids": zone_ids, "zone_col_idx": zone_col_idx,
        "fleet_size": fleet_size, "ambulance_bases": ambulance_bases,
        "dispatch_travel_min": dispatch_travel_min, "station_station_min": ss_matrix,
        "service_fits": fits, "test_calls": test, "t0": t0,
        "coverage_sets": coverage_sets, "demand_for_hour_smoothed": demand_for_hour_smoothed,
    }
