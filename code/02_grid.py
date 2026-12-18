"""Stage 1b. Build the hexagonal analysis grid with population.

Grid      : H3 resolution 8 hexagons (about 0.86 km2 here) covering the study area
            plus a 20 km demand zone, so residents outside the boundary compete for
            the chargers that edge cells can reach.
Population: WorldPop 2020 constrained 100 m counts. Each populated pixel is assigned
            to the hexagon containing its centre, then every district is rescaled to
            the DOSM estimate for the chosen year.
Cell centre: population-weighted centroid (geometric centroid where nobody lives).

Inputs : data/processed/study_area.gpkg, data/raw/boundaries, data/raw/worldpop/*.tif,
         data/raw/dosm/population_district.parquet
Output : data/processed/grid.gpkg (layer hex), data/processed/grid_summary.csv

Run from the project root:  python -I code/02_grid.py
"""
import argparse
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from rasterstats import zonal_stats
from shapely.geometry import Polygon

CRS_M = 32647
H3_RES = 8


def hex_grid(area_4326):
    cells = set()
    geom = area_4326.geometry.iloc[0]
    for part in getattr(geom, "geoms", [geom]):
        cells |= set(h3.geo_to_cells(part.__geo_interface__, H3_RES))
    cells = sorted(cells)
    polys = [Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(c)]) for c in cells]
    return gpd.GeoDataFrame({"h3": cells}, geometry=polys, crs=4326)


def pixel_population(tif, bounds):
    """Populated pixels inside the bounding box: hexagon id, people, lon, lat."""
    with rasterio.open(tif) as src:
        win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win)
        tr = src.window_transform(win)
    r, c = np.nonzero(arr > 0)                      # nodata is a large negative value
    lon = tr.c + (c + 0.5) * tr.a
    lat = tr.f + (r + 0.5) * tr.e
    cells = [h3.latlng_to_cell(la, lo, H3_RES) for la, lo in zip(lat, lon)]
    return pd.DataFrame({"h3": cells, "pop": arr[r, c].astype(float), "lon": lon, "lat": lat})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--year", type=int, default=2026, help="DOSM population year to scale to")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    pop_col = f"pop_{a.year}"

    study = gpd.read_file(out / "study_area.gpkg", layer="districts")
    demand = gpd.read_file(out / "study_area.gpkg", layer="demand_20km")
    all_d = gpd.read_file(raw / "boundaries/administrative_2_district.geojson").to_crs(CRS_M)
    all_d["key"] = all_d["state"] + " | " + all_d["district"]
    study_keys = set(study["state"] + " | " + study["district"])

    grid = hex_grid(demand.to_crs(4326))
    tif = sorted((raw / "worldpop").glob("*.tif"))[-1]
    px = pixel_population(tif, demand.to_crs(4326).total_bounds)
    px = px[px["h3"].isin(set(grid["h3"]))]
    px["wlon"], px["wlat"] = px["lon"] * px["pop"], px["lat"] * px["pop"]
    agg = px.groupby("h3")[["pop", "wlon", "wlat"]].sum()
    grid["pop_worldpop_2020"] = grid["h3"].map(agg["pop"]).fillna(0.0)

    gm = grid.to_crs(CRS_M)
    geo_c = gm.geometry.centroid
    w = gpd.GeoSeries(gpd.points_from_xy(agg["wlon"] / agg["pop"], agg["wlat"] / agg["pop"]),
                      index=agg.index, crs=4326).to_crs(CRS_M)
    grid["cx"] = grid["h3"].map(w.x).fillna(pd.Series(geo_c.x.to_numpy(), index=grid.index))
    grid["cy"] = grid["h3"].map(w.y).fillna(pd.Series(geo_c.y.to_numpy(), index=grid.index))
    grid["area_km2"] = gm.area / 1e6

    # district of each hexagon, by its centre point; nearest district for coastal leftovers
    pts = gpd.GeoDataFrame(grid[["h3"]], geometry=gpd.points_from_xy(grid["cx"], grid["cy"]), crs=CRS_M)
    j = gpd.sjoin(pts, all_d[["key", "state", "district", "geometry"]], how="left", predicate="within")
    j = j.drop_duplicates("h3").set_index("h3")
    grid["key"] = grid["h3"].map(j["key"])
    lost = grid["key"].isna() & (grid["pop_worldpop_2020"] > 0)
    if lost.any():
        near = gpd.sjoin_nearest(pts[lost.to_numpy()], all_d[["key", "geometry"]]).drop_duplicates("h3").set_index("h3")
        grid.loc[lost, "key"] = grid.loc[lost, "h3"].map(near["key"])
    grid["district"] = grid["key"].str.split(" | ", regex=False).str[1]
    grid["state"] = grid["key"].str.split(" | ", regex=False).str[0]
    grid["in_study_area"] = grid["key"].isin(study_keys)

    # official totals (DOSM publishes thousands)
    p = pd.read_parquet(raw / "dosm/population_district.parquet")
    p = p[(p["sex"] == "both") & (p["age"] == "overall") & (p["ethnicity"] == "overall")].copy()
    p["year"] = pd.to_datetime(p["date"]).dt.year
    p["key"] = p["state"] + " | " + p["district"]
    dosm = p.pivot_table(index="key", columns="year", values="population", aggfunc="sum") * 1000

    # WorldPop total per district: hexagon sum inside the study area (so the grid matches
    # DOSM exactly), full-polygon sum for districts only partly inside the demand zone
    keys = sorted(k for k in grid.loc[grid["pop_worldpop_2020"] > 0, "key"].dropna().unique())
    wp = grid.groupby("key")["pop_worldpop_2020"].sum()
    outside = [k for k in keys if k not in study_keys]
    if outside:
        polys = all_d.set_index("key").loc[outside].to_crs(4326)
        zs = zonal_stats(polys, str(tif), stats=["sum"])
        for k, z in zip(outside, zs):
            wp[k] = z["sum"] or np.nan
    unmatched = [k for k in keys if k not in dosm.index]
    if unmatched:
        print("No DOSM population for:", unmatched, "(left unscaled)")
    factor = (dosm[a.year].reindex(keys) / wp.reindex(keys)).fillna(1.0)
    grid[pop_col] = grid["pop_worldpop_2020"] * grid["key"].map(factor).fillna(1.0)
    grid["pop_density_km2"] = grid[pop_col] / grid["area_km2"]
    grid["populated"] = grid[pop_col] >= 1

    s = grid[grid["in_study_area"]]
    g = s.groupby("district")
    t = pd.DataFrame({
        "cells": g.size(),
        "populated_cells": g["populated"].sum(),
        "area_km2": g["area_km2"].sum().round(0),
        "worldpop_2020": g["pop_worldpop_2020"].sum().round(0),
    })
    t["dosm_2020"] = [dosm.loc[k, 2020] for k in s.groupby("district")["key"].first().reindex(t.index)]
    t["worldpop_vs_dosm_2020_pct"] = ((t["worldpop_2020"] / t["dosm_2020"] - 1) * 100).round(1)
    t[f"dosm_{a.year}"] = g[pop_col].sum().round(0)
    t.loc["STUDY AREA"] = t.sum(numeric_only=True)
    t.loc["STUDY AREA", "worldpop_vs_dosm_2020_pct"] = round(
        (t.loc["STUDY AREA", "worldpop_2020"] / t.loc["STUDY AREA", "dosm_2020"] - 1) * 100, 1)
    t.to_csv(out / "grid_summary.csv")
    pd.set_option("display.width", 200)
    print(t.to_string(float_format=lambda v: f"{v:,.1f}"))
    z = grid[~grid["in_study_area"]]
    print(f"\nDemand zone outside the study area: {len(z):,} cells, {int(z.populated.sum()):,} populated, "
          f"{z[pop_col].sum():,.0f} residents in districts: "
          f"{sorted(z.loc[z.populated, 'district'].dropna().unique())}")
    print("Scale factors applied:", {k.split(' | ')[1]: round(v, 3) for k, v in factor.items()})
    print(f"Hexagons: {len(grid):,} in total, {len(s):,} in the study area "
          f"({int(s.populated.sum()):,} populated), mean area {s.area_km2.mean():.3f} km2")

    cols = ["h3", "state", "district", "in_study_area", "area_km2", "pop_worldpop_2020",
            pop_col, "pop_density_km2", "populated", "cx", "cy", "geometry"]
    gm[cols[:-1]] = grid[cols[:-1]]
    gm[cols].to_file(out / "grid.gpkg", layer="hex", driver="GPKG")
    print(f"Wrote {out / 'grid.gpkg'}")


if __name__ == "__main__":
    main()
