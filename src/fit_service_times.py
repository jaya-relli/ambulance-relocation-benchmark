"""
O1.4 - Service-time model.

Fits distributions for the three DES-relevant intervals, directly from the
real CAD timestamps pulled in O1.1:
  - on-scene time:      on_scene_dttm   -> transport_dttm   (or available_dttm if no transport)
  - transport time:     transport_dttm  -> hospital_dttm
  - turnaround time:    hospital_dttm   -> available_dttm

For each interval, fits lognormal and gamma candidates and reports the
best-fitting one by AIC, plus the empirical mean/median/p90 for sanity
checking against published EMS operations-research figures.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

IN_PATH = "data/raw/sffd_medical_calls_2019_2023.parquet"
OUT_PATH = "data/processed/service_time_fits.csv"
TEST_YEAR = 2023  # held out, matches fit_demand_model.py's split


def interval_minutes(df, start_col, end_col):
    delta = (df[end_col] - df[start_col]).dt.total_seconds() / 60.0
    return delta[(delta > 0) & (delta < 24 * 60)]  # drop negative/bad and >24h outliers


def fit_best(samples: pd.Series):
    x = samples.to_numpy()
    candidates = {
        "lognorm": stats.lognorm,
        "gamma": stats.gamma,
        "weibull_min": stats.weibull_min,
    }
    results = []
    for name, dist in candidates.items():
        params = dist.fit(x, floc=0)
        loglik = np.sum(dist.logpdf(x, *params))
        k = len(params)
        aic = 2 * k - 2 * loglik
        results.append((aic, name, params))
    results.sort(key=lambda r: r[0])
    return results


def main():
    df = pd.read_parquet(IN_PATH)
    print(f"Loaded {len(df):,} rows from {IN_PATH}", file=sys.stderr)

    df = df[df["received_dttm"].dt.year < TEST_YEAR]
    print(f"Restricted to training years (< {TEST_YEAR}): {len(df):,} rows", file=sys.stderr)

    # ALS-transported calls only: the DES cares about ambulance busy time.
    transported = df[df["als_unit"] == True].copy()  # noqa: E712

    intervals = {
        "on_scene_min": ("on_scene_dttm", "transport_dttm"),
        "transport_min": ("transport_dttm", "hospital_dttm"),
        "turnaround_min": ("hospital_dttm", "available_dttm"),
    }

    rows = []
    for label, (start_col, end_col) in intervals.items():
        sub = transported.dropna(subset=[start_col, end_col])
        samples = interval_minutes(sub, start_col, end_col)
        print(f"{label}: n={len(samples):,} mean={samples.mean():.1f} "
              f"median={samples.median():.1f} p90={samples.quantile(0.9):.1f}", file=sys.stderr)
        if len(samples) < 30:
            continue
        fits = fit_best(samples.sample(min(len(samples), 50000), random_state=0))
        best_aic, best_name, best_params = fits[0]
        rows.append({
            "interval": label,
            "n": len(samples),
            "mean_min": samples.mean(),
            "median_min": samples.median(),
            "p90_min": samples.quantile(0.9),
            "best_dist": best_name,
            "best_params": [float(p) for p in best_params],
            "aic": best_aic,
        })
        print(f"  best fit: {best_name} {best_params} (AIC={best_aic:.1f})", file=sys.stderr)

    out_df = pd.DataFrame(rows)
    out_path = Path(OUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote fits -> {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
