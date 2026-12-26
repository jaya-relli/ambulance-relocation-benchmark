"""
O1.1 - Pull real EMS incident data (SFFD Fire and EMS Dispatched Calls for Service).

Source: DataSF Socrata dataset nuek-vuh3
https://data.sfgov.org/Public-Safety/Fire-Department-and-Emergency-Medical-Services-Dis/nuek-vuh3

Pulls Medical Incident calls in a given date range, paginated, and writes
a single parquet file with the CAD timestamp columns needed for the
DES simulator and service-time model (O1.4).
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DATASET_ID = "nuek-vuh3"
BASE_URL = f"https://data.sfgov.org/resource/{DATASET_ID}.json"

# Columns needed downstream: dispatch cycle timestamps, location, unit/ALS info,
# priority, and the zone fields used for the ~200-zone demand tessellation.
SELECT_COLS = [
    "call_number", "unit_id", "incident_number", "call_type", "call_type_group",
    "call_final_disposition", "als_unit", "unit_type", "priority", "original_priority",
    "final_priority", "battalion", "station_area", "box",
    "supervisor_district", "neighborhoods_analysis_boundaries", "zipcode_of_incident",
    "received_dttm", "entry_dttm", "dispatch_dttm", "response_dttm",
    "on_scene_dttm", "transport_dttm", "hospital_dttm", "available_dttm",
    "case_location",
]

PAGE_SIZE = 10000
MAX_RETRIES = 6


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=MAX_RETRIES,
        backoff_factor=2,  # 2s, 4s, 8s, 16s, 32s, 64s
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


def fetch_range(start_date: str, end_date: str, app_token: str | None) -> pd.DataFrame:
    headers = {"X-App-Token": app_token} if app_token else {}
    select = ",".join(SELECT_COLS)
    where = (
        f"call_type='Medical Incident' "
        f"AND received_dttm >= '{start_date}' AND received_dttm < '{end_date}'"
    )
    session = make_session()
    frames = []
    offset = 0
    while True:
        params = {
            "$select": select,
            "$where": where,
            "$order": "received_dttm",
            "$limit": PAGE_SIZE,
            "$offset": offset,
        }
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = session.get(BASE_URL, params=params, headers=headers, timeout=90)
                resp.raise_for_status()
                batch = resp.json()
                break
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt == MAX_RETRIES:
                    raise
                wait = 2 ** attempt
                print(f"  transient error ({e}), retrying in {wait}s...", file=sys.stderr)
                time.sleep(wait)
        if not batch:
            break
        frames.append(pd.DataFrame(batch))
        print(f"  fetched {len(batch)} rows (offset {offset})", file=sys.stderr)
        offset += PAGE_SIZE
        if len(batch) < PAGE_SIZE:
            break
        time.sleep(0.3)  # be polite to the API
    if not frames:
        return pd.DataFrame(columns=SELECT_COLS)
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    ts_cols = [
        "received_dttm", "entry_dttm", "dispatch_dttm", "response_dttm",
        "on_scene_dttm", "transport_dttm", "hospital_dttm", "available_dttm",
    ]
    for c in ts_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    def extract_lonlat(cell):
        if isinstance(cell, dict) and cell.get("type") == "Point":
            lon, lat = cell["coordinates"]
            return pd.Series({"lon": lon, "lat": lat})
        return pd.Series({"lon": None, "lat": None})

    if "case_location" in df.columns:
        df = pd.concat([df, df["case_location"].apply(extract_lonlat)], axis=1)
        df = df.drop(columns=["case_location"])

    df["als_unit"] = df["als_unit"].astype("boolean")
    return df


def year_chunks(start_date: str, end_date: str):
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    cur = start
    while cur < end:
        nxt = min(pd.Timestamp(year=cur.year + 1, month=1, day=1), end)
        yield cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        cur = nxt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2019-01-01", help="inclusive start date (YYYY-MM-DD)")
    ap.add_argument("--end", default="2024-01-01", help="exclusive end date (YYYY-MM-DD)")
    ap.add_argument("--app-token", default=None, help="Socrata app token (optional, raises rate limits)")
    ap.add_argument("--out", default="data/raw/sffd_medical_calls.parquet")
    ap.add_argument("--chunk-dir", default="data/raw/_chunks", help="per-year checkpoint dir (resumable)")
    args = ap.parse_args()

    chunk_dir = Path(args.chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    chunk_paths = []
    for cstart, cend in year_chunks(args.start, args.end):
        chunk_path = chunk_dir / f"{cstart}_{cend}.parquet"
        chunk_paths.append(chunk_path)
        if chunk_path.exists():
            print(f"Skipping {cstart}..{cend}, checkpoint exists: {chunk_path}", file=sys.stderr)
            continue
        print(f"Pulling Medical Incident calls {cstart} .. {cend} from {BASE_URL}", file=sys.stderr)
        df = fetch_range(cstart, cend, args.app_token)
        df = clean(df)
        df.to_parquet(chunk_path, index=False)
        print(f"  checkpoint: {len(df):,} rows -> {chunk_path}", file=sys.stderr)

    full = pd.concat([pd.read_parquet(p) for p in chunk_paths], ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_path, index=False)
    print(f"Wrote {len(full):,} rows -> {out_path}", file=sys.stderr)
    if len(full):
        print(f"Date range in data: {full['received_dttm'].min()} .. {full['received_dttm'].max()}", file=sys.stderr)


if __name__ == "__main__":
    main()
