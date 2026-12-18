"""Stage 2a. Road network and network distances from every grid cell to every charger site.

Step 1 (--graph-only or first run): download the OpenStreetMap drivable network for the
        demand area (study area + 20 km), keep the largest strongly connected part,
        save nodes and edges as parquet.
Step 2: shortest driving distance from each grid cell to each supply site, respecting
        one-way streets. Distance = cell-to-road + along-road + road-to-charger.
        Pairs farther apart than LIMIT_M are stored as infinity.

Inputs : data/processed/study_area.gpkg, grid.gpkg, chargers.gpkg
Outputs: data/processed/network_nodes.parquet, network_edges.parquet, od_network.npz

Run from the project root:  python -I code/03_network.py [--graph-only] [--cache DIR]
"""
import argparse
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

CRS_M = 32647
LIMIT_M = 15_000        # longest network distance kept (largest catchment tested)
BATCH = 64
ROAD_CLASSES = ("motorway,trunk,primary,secondary,tertiary,unclassified,residential,living_street,"
                "motorway_link,trunk_link,primary_link,secondary_link,tertiary_link")
LIMITED_ACCESS = {"motorway", "motorway_link", "trunk", "trunk_link"}
OVERPASS = ["https://overpass-api.de/api", "https://overpass.private.coffee/api",
            "https://overpass.kumi.systems/api", "https://maps.mail.ru/osm/tools/overpass/api"]


def graph_from_pbf(data, cache, pbf):
    """Build the drivable network from a downloaded OpenStreetMap extract (Geofabrik .osm.pbf).

    Mirrors the OSMnx 'drive' definition: public roads for cars, no service roads,
    no ways closed to private motor traffic.
    """
    import json
    import subprocess
    import osmnx as ox
    cache.mkdir(parents=True, exist_ok=True)
    area = cache / "demand_area.geojson"
    gpd.read_file(data / "study_area.gpkg", layer="demand_20km").to_crs(4326).to_file(area, driver="GeoJSON")
    roads, open_roads, clip = cache / "roads.osm.pbf", cache / "roads_open.osm.pbf", cache / "roads_clip.osm"
    run = lambda *args: subprocess.run(["osmium", *map(str, args)], check=True)
    run("tags-filter", pbf, f"w/highway={ROAD_CLASSES}", "-o", roads, "--overwrite")
    run("tags-filter", "-i", roads, "w/access=private,no", "w/motor_vehicle=no", "w/motorcar=no",
        "w/area=yes", "-o", open_roads, "--overwrite")
    run("extract", "-p", area, open_roads, "-o", clip, "--overwrite")
    print(f"clipped road file: {clip.stat().st_size / 1e6:,.0f} MB", flush=True)
    G = ox.graph_from_xml(clip, bidirectional=False, simplify=True, retain_all=False)
    src = Path(pbf)
    (data / "network_source.json").write_text(json.dumps({
        "source": "Geofabrik extract of OpenStreetMap", "file": src.name,
        "bytes": src.stat().st_size, "file_time": time.strftime("%Y-%m-%d", time.gmtime(src.stat().st_mtime)),
        "road_classes": ROAD_CLASSES.split(","), "licence": "ODbL, (c) OpenStreetMap contributors"}, indent=2))
    return G


def save_graph(G, data, t):
    import osmnx as ox
    print(f"loaded: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges "
          f"in {time.time() - t:,.0f} s", flush=True)
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.project_graph(G, to_crs=CRS_M)
    nodes, edges = ox.graph_to_gdfs(G)
    n = pd.DataFrame({"osmid": nodes.index.to_numpy(), "x": nodes["x"].to_numpy(), "y": nodes["y"].to_numpy()})
    ed = edges.reset_index()
    # Homes and chargers are reached from ordinary streets, never from a point on a motorway.
    # Mark the junctions that touch at least one ordinary street; only these are snap targets.
    ordinary = ed["highway"].map(lambda h: any(x not in LIMITED_ACCESS for x in (h if isinstance(h, list) else [h])))
    n["local"] = n["osmid"].isin(set(ed.loc[ordinary, "u"]) | set(ed.loc[ordinary, "v"]))
    e = ed[["u", "v", "length"]].groupby(["u", "v"], as_index=False)["length"].min()
    n.to_parquet(data / "network_nodes.parquet", index=False)
    e.to_parquet(data / "network_edges.parquet", index=False)
    print(f"strongly connected network saved: {len(n):,} nodes ({int(n.local.sum()):,} on ordinary streets), "
          f"{len(e):,} edges, {e['length'].sum() / 1000:,.0f} km of road", flush=True)


def build_graph(data, cache, pbf=None):
    import osmnx as ox
    t = time.time()
    if pbf:
        return save_graph(graph_from_pbf(data, cache, pbf), data, t)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache)
    ox.settings.requests_timeout = 900
    ox.settings.max_query_area_size = 1.0e9      # smaller Overpass requests
    poly = gpd.read_file(data / "study_area.gpkg", layer="demand_20km").to_crs(4326).geometry.iloc[0]
    # The public Overpass servers are often busy. Finished sub-requests stay in the cache,
    # so each retry only repeats what is still missing; rotate through mirrors as well.
    G = None
    for attempt in range(40):
        ox.settings.overpass_url = OVERPASS[attempt % len(OVERPASS)]
        ox.settings.overpass_rate_limit = "overpass-api.de" in ox.settings.overpass_url
        try:
            G = ox.graph_from_polygon(poly, network_type="drive", simplify=True,
                                      retain_all=False, truncate_by_edge=True)
            break
        except Exception as err:
            print(f"attempt {attempt + 1} via {ox.settings.overpass_url} failed: "
                  f"{type(err).__name__}: {str(err)[:90]}", flush=True)
            time.sleep(45)
    if G is None:
        raise SystemExit("road network download failed on every attempt")
    save_graph(G, data, t)


def od_matrix(data):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    n = pd.read_parquet(data / "network_nodes.parquet")
    e = pd.read_parquet(data / "network_edges.parquet")
    pos = pd.Series(np.arange(len(n)), index=n["osmid"].to_numpy())
    A = csr_matrix((e["length"].to_numpy(), (pos[e["u"]].to_numpy(), pos[e["v"]].to_numpy())),
                   shape=(len(n), len(n)))
    AT = A.T.tocsr()        # searching the reversed graph from a charger gives cell -> charger distances
    local = np.flatnonzero(n["local"].to_numpy())
    tree = cKDTree(n.loc[n["local"], ["x", "y"]].to_numpy())

    grid = gpd.read_file(data / "grid.gpkg", layer="hex")
    sup = gpd.read_file(data / "chargers.gpkg", layer="supply")
    snap_c, node_c = tree.query(grid[["cx", "cy"]].to_numpy())
    snap_s, node_s = tree.query(np.c_[sup.geometry.x, sup.geometry.y])
    node_c, node_s = local[node_c], local[node_s]
    print(f"snap distance to road, cells: median {np.median(snap_c):.0f} m, 95th pct {np.percentile(snap_c, 95):.0f} m "
          f"| chargers: median {np.median(snap_s):.0f} m, 95th pct {np.percentile(snap_s, 95):.0f} m")

    od = np.full((len(sup), len(grid)), np.inf, dtype=np.float32)
    uniq = np.unique(node_s)
    t = time.time()
    for b in range(0, len(uniq), BATCH):
        batch = uniq[b:b + BATCH]
        D = dijkstra(AT, directed=True, indices=batch, limit=LIMIT_M)[:, node_c]
        for k, node in enumerate(batch):
            for s in np.flatnonzero(node_s == node):
                od[s] = D[k] + snap_c + snap_s[s]
        if (b // BATCH) % 5 == 0:
            print(f"  {min(b + BATCH, len(uniq)):,}/{len(uniq):,} charger nodes, {time.time() - t:,.0f} s", flush=True)
    od[od > LIMIT_M] = np.inf
    np.savez_compressed(data / "od_network.npz", od=od,
                        site_id=sup["site_id"].to_numpy().astype(str), h3=grid["h3"].to_numpy().astype(str))
    reach = np.isfinite(od)
    print(f"OD matrix {od.shape[0]:,} sites x {od.shape[1]:,} cells; {reach.mean() * 100:.1f}% of pairs within {LIMIT_M / 1000:.0f} km")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--cache", default="data/raw/osm_cache")
    ap.add_argument("--graph-only", action="store_true")
    ap.add_argument("--pbf", help="OpenStreetMap extract (.osm.pbf); recommended over the live Overpass servers")
    a = ap.parse_args()
    data = Path(a.data)
    if not (data / "network_edges.parquet").exists():
        build_graph(data, Path(a.cache).expanduser(), a.pbf)
    if not a.graph_only:
        od_matrix(data)


if __name__ == "__main__":
    main()
