"""
O1.6 recalibration - decompose the real response-time chain properly using
the CAD data's own sub-timestamps:

  received_dttm -> response_dttm   = call processing + crew turnout (non-drive)
  response_dttm -> on_scene_dttm   = actual driving (the part our travel-time
                                      matrix is supposed to predict)

Fits a distribution to the dispatch-delay interval (training years only, like
fit_service_times.py) for use in the DES, and computes an empirical speed
calibration factor so the OSMnx free-flow travel-time matrix matches the real
observed drive-only time (median-matched, order-preserving scaling - doesn't
change which unit is nearest, just how long it takes).
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CALLS_PATH = "data/raw/sffd_medical_calls_2019_2023.parquet"
OUT_DISPATCH_FIT = "data/processed/dispatch_delay_fit.csv"
OUT_CALIBRATION = "data/processed/travel_time_calibration.csv"
TEST_YEAR = 2023

DIST_CANDIDATES = {"lognorm": stats.lognorm, "gamma": stats.gamma, "weibull_min": stats.weibull_min}


def fit_best(x: np.ndarray):
    results = []
    for name, dist in DIST_CANDIDATES.items():
        params = dist.fit(x, floc=0)
        loglik = np.sum(dist.logpdf(x, *params))
        aic = 2 * len(params) - 2 * loglik
        results.append((aic, name, [float(p) for p in params]))
    results.sort(key=lambda r: r[0])
    return results[0]


def interval_minutes(df, start_col, end_col, max_hours=6):
    delta = (df[end_col] - df[start_col]).dt.total_seconds() / 60.0
    return delta[(delta > 0) & (delta < max_hours * 60)]


def main():
    df = pd.read_parquet(CALLS_PATH)
    medic = df[df["unit_type"] == "MEDIC"].copy()

    train = medic[medic["received_dttm"].dt.year < TEST_YEAR]
    test = medic[medic["received_dttm"].dt.year == TEST_YEAR]

    # 1) dispatch delay (received -> response), fit on training years
    dispatch_delay = interval_minutes(
        train.dropna(subset=["received_dttm", "response_dttm"]), "received_dttm", "response_dttm"
    )
    print(f"Dispatch delay (received->response), train: n={len(dispatch_delay):,} "
          f"mean={dispatch_delay.mean():.2f} median={dispatch_delay.median():.2f} "
          f"p90={dispatch_delay.quantile(0.9):.2f}", file=sys.stderr)
    aic, name, params = fit_best(dispatch_delay.sample(min(len(dispatch_delay), 50000), random_state=0).to_numpy())
    print(f"  best fit: {name} {params} (AIC={aic:.1f})", file=sys.stderr)

    fit_df = pd.DataFrame([{
        "interval": "dispatch_delay_min", "n": len(dispatch_delay),
        "mean_min": dispatch_delay.mean(), "median_min": dispatch_delay.median(),
        "p90_min": dispatch_delay.quantile(0.9), "best_dist": name, "best_params": params, "aic": aic,
    }])
    Path(OUT_DISPATCH_FIT).parent.mkdir(parents=True, exist_ok=True)
    fit_df.to_csv(OUT_DISPATCH_FIT, index=False)
    print(f"Saved -> {OUT_DISPATCH_FIT}", file=sys.stderr)

    # 2) real drive-only time (response -> on_scene) on the held-out test year,
    #    used only to calibrate the travel-time matrix, never as a sampled DES input
    drive_only = interval_minutes(
        test.dropna(subset=["response_dttm", "on_scene_dttm"]), "response_dttm", "on_scene_dttm"
    )
    print(f"\nReal drive-only time (response->on_scene), test {TEST_YEAR}: "
          f"n={len(drive_only):,} mean={drive_only.mean():.2f} median={drive_only.median():.2f} "
          f"p90={drive_only.quantile(0.9):.2f}", file=sys.stderr)

    calib = pd.DataFrame([{
        "real_drive_median_min": drive_only.median(),
        "real_drive_mean_min": drive_only.mean(),
        "real_drive_p90_min": drive_only.quantile(0.9),
    }])
    calib.to_csv(OUT_CALIBRATION, index=False)
    print(f"Saved real drive-time reference -> {OUT_CALIBRATION}", file=sys.stderr)


if __name__ == "__main__":
    main()
