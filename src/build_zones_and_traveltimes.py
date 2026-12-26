"""
O1.2 (cont.) / O1.3 setup - Build the ~200-zone demand tessellation and the
station<->zone travel-time matrix used by the DMEXCLP QUBO and the DES.

Zones: a regular square grid clipped to the SF land boundary (OSM place
polygon), sized to land on ~200 zones as specified in the plan.

Travel times: shortest-path travel_time (from the OSMnx-derived edge
speeds/lengths built in build_road_network.py) from each fire station's
nearest network node to each zone centroid's nearest network node.
"""
import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import box

PLACE = "San Francisco, California, USA"
GRAPH_PATH = "data/processed/sf_drive_network.graphml"
STATIONS_PATH = "data/processed/fire_stations.csv"
TARGET_ZONES = 200

OUT_ZONES = "data/processed/zones.geojson"
OUT_MATRIX = "data/processed/station_zone_traveltime_min.csv"


def build_grid(boundary: gpd.GeoDataFrame, target_zones: int) -> gpd.GeoDataFrame:
    proj = boundary.to_crs(boundary.estimate_utm_crs())
    land = proj.geometry.iloc[0]
    minx, miny, maxx, maxy = land.bounds
    area = land.area
    cell_side = np.sqrt(area / target_zones)

    cells = []
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            cell = box(x, y, x + cell_side, y + cell_side)
            if cell.intersects(land):
                cells.append(cell.intersection(land))
            y += cell_side
        x += cell_side

    grid = gpd.GeoDataFrame(geometry=cells, crs=proj.crs)
    grid = grid[~grid.geometry.is_empty].reset_index(drop=True)
    grid["zone_id"] = grid.index
    grid["area_km2"] = grid.geometry.area / 1e6
    grid = grid.to_crs(boundary.crs)
    return grid


def main():
    print("Loading road network graph...", file=sys.stderr)
    G = ox.load_graphml(GRAPH_PATH)
    # graphml round-trips numeric edge attrs as strings; restore them
    for _, _, data in G.edges(data=True):
        for k in ("length", "speed_kph", "travel_time"):
            if k in data:
                data[k] = float(data[k])

    # Restrict to the largest strongly connected component so every retained
    # node is mutually reachable (one-way streets otherwise leave ~1% of nodes
    # in small dead-end fragments that are unreachable from arbitrary sources).
    sccs = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    largest_scc = sccs[0]
    n_before = len(G.nodes)
    G = G.subgraph(largest_scc).copy()
    print(f"  restricted to largest strongly connected component: "
          f"{len(G.nodes)}/{n_before} nodes", file=sys.stderr)

    print("Fetching SF land boundary...", file=sys.stderr)
    boundary = ox.geocode_to_gdf(PLACE)

    print(f"Building ~{TARGET_ZONES}-zone grid...", file=sys.stderr)
    zones = build_grid(boundary, TARGET_ZONES)
    print(f"  built {len(zones)} zones", file=sys.stderr)

    zones_proj = zones.to_crs(zones.estimate_utm_crs())
    centroids = zones_proj.geometry.centroid.to_crs(zones.crs)
    zones["lon"] = centroids.x
    zones["lat"] = centroids.y

    zones.to_file(OUT_ZONES, driver="GeoJSON")
    print(f"Saved zones -> {OUT_ZONES}", file=sys.stderr)

    stations = pd.read_csv(STATIONS_PATH)

    print("Snapping stations and zone centroids to nearest network nodes...", file=sys.stderr)
    station_nodes = ox.distance.nearest_nodes(G, stations["lon"].to_numpy(), stations["lat"].to_numpy())
    zone_nodes = ox.distance.nearest_nodes(G, zones["lon"].to_numpy(), zones["lat"].to_numpy())

    print("Computing shortest travel times (station -> zone)...", file=sys.stderr)
    matrix = np.full((len(stations), len(zones)), np.nan)
    for i, s_node in enumerate(station_nodes):
        lengths = nx.single_source_dijkstra_path_length(G, s_node, weight="travel_time")
        for j, z_node in enumerate(zone_nodes):
            if z_node in lengths:
                matrix[i, j] = lengths[z_node] / 60.0  # seconds -> minutes
        if (i + 1) % 10 == 0 or i == len(station_nodes) - 1:
            print(f"  {i+1}/{len(station_nodes)} stations done", file=sys.stderr)

    n_unreachable = np.isnan(matrix).sum()
    if n_unreachable:
        print(f"WARNING: {n_unreachable} station-zone pairs unreachable in graph "
              f"(likely disconnected components)", file=sys.stderr)

    mat_df = pd.DataFrame(
        matrix,
        index=stations.get("name", pd.Series(station_nodes)).astype(str),
        columns=zones["zone_id"].astype(str),
    )
    out_path = Path(OUT_MATRIX)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mat_df.to_csv(out_path)
    print(f"Saved {mat_df.shape[0]}x{mat_df.shape[1]} travel-time matrix -> {out_path}", file=sys.stderr)
    print(f"Matrix stats (min): mean={np.nanmean(matrix):.2f} "
          f"median={np.nanmedian(matrix):.2f} max={np.nanmax(matrix):.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
