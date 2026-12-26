"""
O5.2a - Second case study data pull: NYC EMS Incident Dispatch Data,
scoped to Staten Island (NYC's smallest, most suburban borough - a
genuinely different density/road-network profile from SF, and small enough
to stay computationally tractable within this session).

Source dataset: NYC Open Data "EMS Incident Dispatch Data" (76xm-jjuj).
Real limitation vs the SF dataset (documented, not hidden): no exact lat/lon
per incident (zipcode only - a HIPAA-driven privacy choice per the dataset's
own description) and no per-unit identifier (so no real per-station fleet-
basing shares the way Phase 1 built for SF; Phase 5 uses a nominal fleet with
call-volume-proportional basing instead - see phase5_common.py).

Also pulls FDNY Firehouse Listing (hc8x-tcnd) as a real station-location
proxy for Staten Island - not all firehouses are dedicated EMS stations, but
NYC EMS commonly co-locates with FDNY firehouses, and this is the best public
station-location data available without the per-unit dispatch linkage SF had.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

EMS_DATASET_ID = "76xm-jjuj"
FIREHOUSE_DATASET_ID = "hc8x-tcnd"
EMS_URL = f"https://data.cityofnewyork.us/resource/{EMS_DATASET_ID}.json"
FIREHOUSE_URL = f"https://data.cityofnewyork.us/resource/{FIREHOUSE_DATASET_ID}.json"

BOROUGH_EMS = "RICHMOND / STATEN ISLAND"
BOROUGH_FIREHOUSE = "Staten Island"

SELECT_COLS = [
    "incident_id", "incident_datetime", "initial_call_type", "initial_severity_level_code",
    "final_call_type", "final_severity_level_code", "first_assignment_datetime",
    "dispatch_response_seconds_qy", "first_activation_datetime", "first_on_scene_datetime",
    "incident_response_seconds_qy", "incident_travel_tm_seconds_qy",
    "first_to_hosp_datetime", "first_hosp_arrival_datetime", "incident_close_datetime",
    "borough", "zipcode", "incident_dispatch_area",
]

PAGE_SIZE = 10000
MAX_RETRIES = 6


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=MAX_RETRIES, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                   allowed_methods=["GET"])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_range(start_date: str, end_date: str) -> pd.DataFrame:
    session = make_session()
    select = ",".join(SELECT_COLS)
    where = (f"borough='{BOROUGH_EMS}' AND incident_datetime >= '{start_date}' "
             f"AND incident_datetime < '{end_date}'")
    frames = []
    offset = 0
    while True:
        params = {"$select": select, "$where": where, "$order": "incident_datetime",
                   "$limit": PAGE_SIZE, "$offset": offset}
        resp = session.get(EMS_URL, params=params, timeout=90)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        frames.append(pd.DataFrame(batch))
        print(f"  fetched {len(batch)} rows (offset {offset})", file=sys.stderr)
        offset += PAGE_SIZE
        if len(batch) < PAGE_SIZE:
            break
        time.sleep(0.3)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=SELECT_COLS)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    ts_cols = ["incident_datetime", "first_assignment_datetime", "first_activation_datetime",
               "first_on_scene_datetime", "first_to_hosp_datetime", "first_hosp_arrival_datetime",
               "incident_close_datetime"]
    for c in ts_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def pull_firehouses(out_path: str):
    session = make_session()
    resp = session.get(FIREHOUSE_URL, params={"$where": f"borough='{BOROUGH_FIREHOUSE}'", "$limit": 500},
                        timeout=60)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())
    df["latitude"] = df["latitude"].astype(float)
    df["longitude"] = df["longitude"].astype(float)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} Staten Island firehouses -> {out_path}", file=sys.stderr)


def main():
    out_calls = "data/raw/nyc_staten_island_ems_2019_2023.parquet"
    out_stations = "data/processed/nyc_staten_island_firehouses.csv"
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    print("Pulling FDNY firehouses for Staten Island...", file=sys.stderr)
    pull_firehouses(out_stations)

    print("Pulling EMS incidents for Staten Island, 2019-2023...", file=sys.stderr)
    chunks = []
    for year in range(2019, 2024):
        print(f"  year {year}...", file=sys.stderr)
        df = fetch_range(f"{year}-01-01", f"{year+1}-01-01")
        chunks.append(df)
    full = pd.concat(chunks, ignore_index=True)
    full = clean(full)
    full.to_parquet(out_calls, index=False)
    print(f"Wrote {len(full):,} rows -> {out_calls}", file=sys.stderr)
    if len(full):
        print(f"Date range: {full['incident_datetime'].min()} .. {full['incident_datetime'].max()}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
