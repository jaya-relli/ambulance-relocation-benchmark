"""
O4.0 - Station-to-station travel time matrix (for relocation trips).

build_zones_and_traveltimes.py already built a station x zone matrix (for
dispatch travel time); relocation trips are station-to-station, which needs
its own matrix. Reuses the same road network / largest-strongly-connected-
component approach.
"""
import sys

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

GRAPH_PATH = "data/processed/sf_drive_network.graphml"
STATIONS_PATH = "data/processed/fire_stations.csv"
OUT_PATH = "data/processed/station_station_traveltime_min.csv"


def main():
    print("Loading road network graph...", file=sys.stderr)
    G = ox.load_graphml(GRAPH_PATH)
    for _, _, data in G.edges(data=True):
        for k in ("length", "speed_kph", "travel_time"):
            if k in data:
                data[k] = float(data[k])

    sccs = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    G = G.subgraph(sccs[0]).copy()
    print(f"  restricted to largest SCC: {len(G.nodes)} nodes", file=sys.stderr)

    stations = pd.read_csv(STATIONS_PATH)
    station_nodes = ox.distance.nearest_nodes(G, stations["lon"].to_numpy(), stations["lat"].to_numpy())

    n = len(stations)
    matrix = np.full((n, n), np.nan)
    print(f"Computing shortest travel times ({n}x{n} station pairs)...", file=sys.stderr)
    for i, s_node in enumerate(station_nodes):
        lengths = nx.single_source_dijkstra_path_length(G, s_node, weight="travel_time")
        for j, t_node in enumerate(station_nodes):
            if t_node in lengths:
                matrix[i, j] = lengths[t_node] / 60.0
        if (i + 1) % 10 == 0 or i == n - 1:
            print(f"  {i+1}/{n} stations done", file=sys.stderr)

    n_unreachable = np.isnan(matrix).sum()
    if n_unreachable:
        print(f"WARNING: {n_unreachable} station pairs unreachable", file=sys.stderr)

    df = pd.DataFrame(matrix, index=stations["name"], columns=stations["name"])
    df.to_csv(OUT_PATH)
    print(f"Saved {n}x{n} station-station travel-time matrix -> {OUT_PATH}", file=sys.stderr)
    print(f"stats (min): mean={np.nanmean(matrix):.2f} median={np.nanmedian(matrix):.2f} "
          f"max={np.nanmax(matrix):.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
