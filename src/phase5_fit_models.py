"""
O5.2c - Demand + service-time + dispatch-delay models for Staten Island,
mirroring O1.3/O1.4's methodology but adapted to the NYC EMS schema.

NYC's CAD timestamp chain:
  incident_datetime -> first_assignment_datetime -> first_activation_datetime
  -> first_on_scene_datetime -> first_to_hosp_datetime -> first_hosp_arrival_datetime
  -> incident_close_datetime
  (received)         (assigned)                  (en route/activated)
                                                    (on scene)          (depart for hospital)
                                                                         (hospital arrival)   (available)

DES-relevant intervals, mapped correctly to what each gap actually measures
(an earlier version of this file mislabeled two of these - "on_scene_min"
was actually drive time, "transport_min" was actually on-scene duration, and
the real hospital-transport drive time wasn't fit at all; fixed here):
  dispatch_delay_min: incident_datetime -> first_activation_datetime
                       (call processing + crew turnout, matches SF's
                       received_dttm -> response_dttm semantics)
  travel_min (for calibration only, not a DES sampler - like SF, the DES
                       computes travel from the road network, calibrated
                       against this real reference):
                       first_activation_datetime -> first_on_scene_datetime
  on_scene_min:        first_on_scene_datetime -> first_to_hosp_datetime
  transport_min:       first_to_hosp_datetime -> first_hosp_arrival_datetime
  turnaround_min:      first_hosp_arrival_datetime -> incident_close_datetime

Demand: real ZIP-code zones (13, see phase5_build_network_zones.py) x
hour-of-week, 2019-2022 train / 2023 test - same split methodology as O1.3.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CALLS_PATH = "data/raw/nyc_staten_island_ems_2019_2023.parquet"
ZONES_PATH = "data/processed/staten_island_zones.csv"
OUT_SERVICE = "data/processed/staten_island_service_time_fits.csv"
OUT_DEMAND = "data/processed/staten_island_demand_rates.csv"
TEST_YEAR = 2023


def fit_best(samples: pd.Series):
    x = samples.to_numpy()
    candidates = {"lognorm": stats.lognorm, "gamma": stats.gamma, "weibull_min": stats.weibull_min}
    results = []
    for name, dist in candidates.items():
        params = dist.fit(x, floc=0)
        loglik = np.sum(dist.logpdf(x, *params))
        aic = 2 * len(params) - 2 * loglik
        results.append((aic, name, params))
    results.sort(key=lambda r: r[0])
    return results


def interval_minutes(df, start_col, end_col):
    delta = (df[end_col] - df[start_col]).dt.total_seconds() / 60.0
    return delta[(delta > 0) & (delta < 24 * 60)]


def fit_service_times(df):
    train = df[df["incident_datetime"].dt.year < TEST_YEAR]
    print(f"Service-time fitting on {len(train):,} training-year rows", file=sys.stderr)

    intervals = {
        "dispatch_delay_min": ("incident_datetime", "first_activation_datetime"),
        "travel_min_reference": ("first_activation_datetime", "first_on_scene_datetime"),  # calibration only
        "on_scene_min": ("first_on_scene_datetime", "first_to_hosp_datetime"),
        "transport_min": ("first_to_hosp_datetime", "first_hosp_arrival_datetime"),
        "turnaround_min": ("first_hosp_arrival_datetime", "incident_close_datetime"),
    }
    rows = []
    for label, (start_col, end_col) in intervals.items():
        sub = train.dropna(subset=[start_col, end_col])
        samples = interval_minutes(sub, start_col, end_col)
        print(f"{label}: n={len(samples):,} mean={samples.mean():.1f} median={samples.median():.1f} "
              f"p90={samples.quantile(0.9):.1f}", file=sys.stderr)
        if len(samples) < 30:
            continue
        fits = fit_best(samples.sample(min(len(samples), 50000), random_state=0))
        best_aic, best_name, best_params = fits[0]
        rows.append({
            "interval": label, "n": len(samples), "mean_min": samples.mean(),
            "median_min": samples.median(), "p90_min": samples.quantile(0.9),
            "best_dist": best_name, "best_params": [float(p) for p in best_params], "aic": best_aic,
        })
        print(f"  best fit: {best_name} (AIC={best_aic:.1f})", file=sys.stderr)

    pd.DataFrame(rows).to_csv(OUT_SERVICE, index=False)
    print(f"Saved -> {OUT_SERVICE}", file=sys.stderr)


def fit_demand(df, zones):
    zip_to_zone = dict(zip(zones["zip"].astype(str), zones["zone_id"]))
    df = df.dropna(subset=["zipcode", "incident_datetime"]).copy()
    df["zone_id"] = df["zipcode"].astype(str).map(zip_to_zone)
    df = df.dropna(subset=["zone_id"])
    df["zone_id"] = df["zone_id"].astype(int)
    df["hour_of_week"] = df["incident_datetime"].dt.dayofweek * 24 + df["incident_datetime"].dt.hour
    df["year"] = df["incident_datetime"].dt.year

    train = df[df["year"] < TEST_YEAR]
    test = df[df["year"] == TEST_YEAR]
    train_weeks = train["incident_datetime"].dt.to_period("W").nunique()
    print(f"Demand fitting: train={len(train):,} test={len(test):,} weeks={train_weeks}", file=sys.stderr)

    counts = (
        train.groupby(["zone_id", "hour_of_week"]).size()
        .reindex(pd.MultiIndex.from_product([zones["zone_id"], range(168)], names=["zone_id", "hour_of_week"]),
                 fill_value=0)
        .rename("train_count").reset_index()
    )
    counts["rate_per_occurrence"] = counts["train_count"] / train_weeks
    counts.to_csv(OUT_DEMAND, index=False)
    print(f"Saved -> {OUT_DEMAND}", file=sys.stderr)

    predicted_annual = counts.groupby("zone_id")["rate_per_occurrence"].sum() * 52.18
    actual_test = test.groupby("zone_id").size().reindex(zones["zone_id"], fill_value=0)
    both = pd.DataFrame({"predicted": predicted_annual, "actual": actual_test}).fillna(0)
    corr = both["predicted"].corr(both["actual"])
    mape = ((both["predicted"] - both["actual"]).abs() / both["actual"].replace(0, np.nan)).median()
    print(f"Held-out {TEST_YEAR} check: correlation={corr:.3f}, median abs %% error={mape:.1%}", file=sys.stderr)


def main():
    df = pd.read_parquet(CALLS_PATH)
    zones = pd.read_csv(ZONES_PATH)
    print(f"Loaded {len(df):,} calls, {len(zones)} zones", file=sys.stderr)

    fit_service_times(df)
    fit_demand(df, zones)


if __name__ == "__main__":
    main()
