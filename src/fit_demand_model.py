"""
O1.3 - Spatiotemporal demand model.

Assigns each real call to one of the 256 zones (from build_zones_and_traveltimes.py)
by point-in-polygon join, then estimates a Poisson call rate per (zone, hour-of-week)
cell from the training years. 2023 is held out as the test year (O1.3: "hold out a
test year").

Output: data/processed/demand_rates.csv, one row per (zone_id, hour_of_week) with
the fitted rate (calls per hour-slot-occurrence) and the training count it's based on.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

CALLS_PATH = "data/raw/sffd_medical_calls_2019_2023.parquet"
ZONES_PATH = "data/processed/zones.geojson"
OUT_RATES = "data/processed/demand_rates.csv"
TEST_YEAR = 2023


def main():
    print("Loading calls and zones...", file=sys.stderr)
    calls = pd.read_parquet(CALLS_PATH)
    zones = gpd.read_file(ZONES_PATH)

    before = len(calls)
    calls = calls.dropna(subset=["lon", "lat", "received_dttm"])
    print(f"  {len(calls):,}/{before:,} calls have usable lon/lat/received_dttm", file=sys.stderr)

    print("Spatial join: assigning calls to zones...", file=sys.stderr)
    points = gpd.GeoDataFrame(
        calls[["call_number", "received_dttm"]],
        geometry=gpd.points_from_xy(calls["lon"], calls["lat"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(points, zones[["zone_id", "geometry"]], how="inner", predicate="within")
    print(f"  {len(joined):,}/{len(points):,} calls fell inside a zone "
          f"({len(points) - len(joined):,} outside SF land boundary, dropped)", file=sys.stderr)

    joined["hour_of_week"] = (
        joined["received_dttm"].dt.dayofweek * 24 + joined["received_dttm"].dt.hour
    )
    joined["year"] = joined["received_dttm"].dt.year

    train = joined[joined["year"] < TEST_YEAR]
    test = joined[joined["year"] == TEST_YEAR]
    print(f"  train calls: {len(train):,} ({train['year'].min()}-{train['year'].max()}), "
          f"test calls: {len(test):,} ({TEST_YEAR})", file=sys.stderr)

    # number of times each (year-independent) hour-of-week slot occurred in the
    # training window, so counts -> a per-occurrence Poisson rate
    train_weeks = train["received_dttm"].dt.to_period("W").nunique()
    print(f"  training window spans ~{train_weeks} weeks", file=sys.stderr)

    counts = (
        train.groupby(["zone_id", "hour_of_week"]).size()
        .reindex(pd.MultiIndex.from_product(
            [zones["zone_id"], range(168)], names=["zone_id", "hour_of_week"]
        ), fill_value=0)
        .rename("train_count")
        .reset_index()
    )
    counts["rate_per_occurrence"] = counts["train_count"] / train_weeks

    out_path = Path(OUT_RATES)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out_path, index=False)
    print(f"Saved demand rates -> {out_path} ({len(counts)} zone x hour-of-week cells)", file=sys.stderr)

    # sanity check against the held-out year: total predicted vs actual calls/zone
    predicted_annual = counts.groupby("zone_id")["rate_per_occurrence"].sum() * 52.18
    actual_test = test.groupby("zone_id").size().reindex(zones["zone_id"], fill_value=0)
    both = pd.DataFrame({"predicted": predicted_annual, "actual_2023": actual_test}).fillna(0)
    nonzero = both[(both["predicted"] > 0) | (both["actual_2023"] > 0)]
    corr = nonzero["predicted"].corr(nonzero["actual_2023"])
    mape = (
        (nonzero["predicted"] - nonzero["actual_2023"]).abs()
        / nonzero["actual_2023"].replace(0, np.nan)
    ).median()
    print(f"Held-out {TEST_YEAR} check: per-zone annual-call correlation={corr:.3f}, "
          f"median abs %% error={mape:.1%}", file=sys.stderr)


if __name__ == "__main__":
    main()
