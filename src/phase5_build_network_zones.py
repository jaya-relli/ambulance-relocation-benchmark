"""
O5.2b - Staten Island road network + ZIP-code zones + travel-time matrices.

Zones here are the real ZIP codes present in the EMS data (13 of them) - not
a synthetic grid like SF's 256 zones, because ZIP code is the finest location
the NYC EMS dataset provides (see phase5_pull_nyc_data.py for why: no exact
lat/lon per incident). Using the real ZIP boundaries is more honest than
imposing false precision with an arbitrary grid.
"""
import sys
import time

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

PLACE = "Staten Island, New York, USA"
STATIONS_PATH = "data/processed/nyc_staten_island_firehouses.csv"
CALLS_PATH = "data/raw/nyc_staten_island_ems_2019_2023.parquet"

OUT_GRAPH = "data/processed/staten_island_drive_network.graphml"
OUT_ZONES = "data/processed/staten_island_zones.csv"
OUT_STATION_ZONE = "data/processed/staten_island_station_zone_traveltime_min.csv"
OUT_STATION_STATION = "data/processed/staten_island_station_station_traveltime_min.csv"


def build_graph():
    print(f"Downloading drivable network for: {PLACE}", file=sys.stderr)
    G = ox.graph_from_place(PLACE, network_type="drive")
    print(f"  nodes={len(G.nodes)} edges={len(G.edges)}", file=sys.stderr)
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    sccs = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    G = G.subgraph(sccs[0]).copy()
    print(f"  restricted to largest SCC: {len(G.nodes)} nodes", file=sys.stderr)
    ox.save_graphml(G, OUT_GRAPH)
    return G


def main():
    G = build_graph()

    stations = pd.read_csv(STATIONS_PATH)
    print(f"Loaded {len(stations)} Staten Island firehouses", file=sys.stderr)

    calls = pd.read_parquet(CALLS_PATH)
    zip_codes = sorted(calls["zipcode"].dropna().unique())
    print(f"Geocoding {len(zip_codes)} ZIP codes...", file=sys.stderr)
    zone_rows = []
    for z in zip_codes:
        try:
            lat, lon = ox.geocode(f"{z}, Staten Island, NY, USA")
        except Exception as e:
            print(f"  WARNING: could not geocode {z} ({e}), skipping", file=sys.stderr)
            continue
        zone_rows.append({"zip": z, "lat": lat, "lon": lon})
        time.sleep(1)  # be polite to the geocoder
    zones = pd.DataFrame(zone_rows)
    zones["zone_id"] = range(len(zones))
    zones.to_csv(OUT_ZONES, index=False)
    print(f"Saved {len(zones)} ZIP-code zones -> {OUT_ZONES}", file=sys.stderr)

    station_nodes = ox.distance.nearest_nodes(G, stations["longitude"].to_numpy(), stations["latitude"].to_numpy())
    zone_nodes = ox.distance.nearest_nodes(G, zones["lon"].to_numpy(), zones["lat"].to_numpy())

    n_s, n_z = len(stations), len(zones)
    sz_matrix = np.full((n_s, n_z), np.nan)
    print("Computing station -> zone travel times...", file=sys.stderr)
    for i, s_node in enumerate(station_nodes):
        lengths = nx.single_source_dijkstra_path_length(G, s_node, weight="travel_time")
        for j, z_node in enumerate(zone_nodes):
            if z_node in lengths:
                sz_matrix[i, j] = lengths[z_node] / 60.0
    pd.DataFrame(sz_matrix, index=stations["facilityname"], columns=zones["zip"].astype(str)) \
        .to_csv(OUT_STATION_ZONE)
    print(f"Saved {n_s}x{n_z} station-zone matrix -> {OUT_STATION_ZONE}", file=sys.stderr)

    ss_matrix = np.full((n_s, n_s), np.nan)
    print("Computing station -> station travel times...", file=sys.stderr)
    for i, s_node in enumerate(station_nodes):
        lengths = nx.single_source_dijkstra_path_length(G, s_node, weight="travel_time")
        for j, t_node in enumerate(station_nodes):
            if t_node in lengths:
                ss_matrix[i, j] = lengths[t_node] / 60.0
    pd.DataFrame(ss_matrix, index=stations["facilityname"], columns=stations["facilityname"]) \
        .to_csv(OUT_STATION_STATION)
    print(f"Saved {n_s}x{n_s} station-station matrix -> {OUT_STATION_STATION}", file=sys.stderr)

    print(f"station-zone stats (min): mean={np.nanmean(sz_matrix):.2f} median={np.nanmedian(sz_matrix):.2f}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
