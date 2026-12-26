"""
O1.2 - Real road network + travel times.

No Docker/OSRM available in this environment, so we use OSMnx instead:
pull the SF drivable OSM graph directly, add free-flow speeds/travel times,
and pull real fire station locations from OSM (amenity=fire_station) rather
than depending on a separate uncertain municipal dataset.

Outputs:
  data/processed/sf_drive_network.graphml   - the routable graph
  data/processed/fire_stations.csv          - candidate base locations (lon/lat, name)
"""
import sys
from pathlib import Path

import osmnx as ox
import pandas as pd

PLACE = "San Francisco, California, USA"
OUT_DIR = Path("data/processed")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading drivable network for: {PLACE}", file=sys.stderr)
    G = ox.graph_from_place(PLACE, network_type="drive", simplify=True)
    print(f"  nodes={len(G.nodes)} edges={len(G.edges)}", file=sys.stderr)

    print("Adding edge speeds + travel times...", file=sys.stderr)
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)

    graph_path = OUT_DIR / "sf_drive_network.graphml"
    ox.save_graphml(G, graph_path)
    print(f"Saved graph -> {graph_path}", file=sys.stderr)

    print("Downloading fire station locations (OSM amenity=fire_station)...", file=sys.stderr)
    stations = ox.features_from_place(PLACE, tags={"amenity": "fire_station"})
    stations = stations[stations.geometry.notna()].copy()
    # project to a local metric CRS before taking centroids (polygon footprints
    # are invalid to centroid directly in geographic lon/lat degrees)
    projected = stations.to_crs(stations.estimate_utm_crs())
    centroids_proj = projected.geometry.centroid
    centroids_geo = centroids_proj.to_crs(stations.crs)
    stations["lon"] = centroids_geo.x
    stations["lat"] = centroids_geo.y
    keep_cols = [c for c in ["name", "lon", "lat"] if c in stations.columns]
    stations_df = stations[keep_cols].reset_index()
    stations_csv = OUT_DIR / "fire_stations.csv"
    stations_df.to_csv(stations_csv, index=False)
    print(f"Saved {len(stations_df)} fire stations -> {stations_csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
