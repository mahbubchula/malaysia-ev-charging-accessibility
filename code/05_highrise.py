"""Stage 3. High-rise housing share per hexagon, calibrated to the 2020 census.

Idea   : residents of flats, apartments and condominiums usually cannot install a
         private charger. The census publishes that share only per district, so a
         cell-level measure is built from building data and tuned to the census.
Measure: GHSL gives, per 100 m pixel, the average building height and the built
         volume (total and non-residential). A pixel counts as high-rise when its
         average height is at least T metres. A hexagon's high-rise share is the
         share of its residential volume in such pixels.
Tuning : T is set separately for each district so that the population-weighted share
         of the district equals the census share. District totals therefore come from
         the census; the building data only decides where inside a district the
         high-rise residents live. A single threshold for all districts is also
         computed and kept as a sensitivity variant (hr_share_single).

Inputs : data/raw/ghsl/*.tif, data/raw/dosm/reports/file_20260423103829.txt
         (pdftotext -layout of DOSM Special Report: Living Quarters Malaysia, Table 3),
         data/processed/grid.gpkg, data/processed/chargers.gpkg
Outputs: data/processed/census_housing_2020.csv, data/processed/highrise.parquet

Run from the project root:  python -I code/05_highrise.py
"""
import argparse
import glob
import re
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds

H3_RES = 8
CENSUS_NAMES = {"Gombak": "Gombak", "Klang": "Klang", "Petaling": "Petaling", "Sepang": "Sepang",
                "Ulu Langat": "Ulu Langat", "W.P. KUALA LUMPUR": "W.P. Kuala Lumpur",
                "W.P. PUTRAJAYA": "W.P. Putrajaya"}
THRESHOLDS = np.arange(3.0, 40.01, 0.25)
NUM = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+|-)(?![\w.])")


def six(line):
    v = [0 if x == "-" else int(x.replace(",", "")) for x in NUM.findall(line)]
    if len(v) != 6:
        raise ValueError(f"expected six numbers, got {v} in: {line.strip()[:80]}")
    return v


def census_table(txt_path):
    """Population by type of living quarters, 2020, for the seven districts (Table 3)."""
    L = Path(txt_path).read_text(encoding="utf-8", errors="replace").split("\n")
    start = next(i for i, l in enumerate(L) if l.startswith(
        "Table 3: Number of living quarters, household and population by type"))
    end = next(i for i, l in enumerate(L) if i > start and re.match(r"\s*Table 4[:\s]", l))
    rows = []
    for raw_name, name in CENSUS_NAMES.items():
        h = next(i for i in range(start, end) if re.match(rf"^\s*{re.escape(raw_name)}\s{{3,}}[\d,]+", L[i]))
        total = six(L[h])
        flat_i = next(i for i in range(h, h + 60) if "Flat/ Apartment/ Condominium" in L[i])
        soho_i = next(i for i in range(h, h + 60) if "Small Office Home Office (SOHO)" in L[i])
        flat, serviced = six(L[flat_i - 1]), six(L[soho_i + 1])
        rows.append({
            "district": name, "population_2020": total[5], "households_2020": total[4],
            "pop_flat_apartment_condo": flat[5], "pop_serviced_soho": serviced[5],
            "hh_flat_apartment_condo": flat[4], "hh_serviced_soho": serviced[4],
            "pop_flat_2010": flat[2], "population_2010": total[2],
        })
    c = pd.DataFrame(rows).set_index("district")
    c["highrise_pop_share"] = (c["pop_flat_apartment_condo"] + c["pop_serviced_soho"]) / c["population_2020"]
    c["highrise_hh_share"] = (c["hh_flat_apartment_condo"] + c["hh_serviced_soho"]) / c["households_2020"]
    c["highrise_pop_share_2010"] = c["pop_flat_2010"] / c["population_2010"]
    return c


def ghsl_pixels(folder, bounds_4326):
    """Residential volume and average height for every built residential pixel."""
    out = {}
    for tag in ("H_ANBH", "V_E2020", "V_NRES"):
        f = glob.glob(str(Path(folder) / f"GHS_BUILT_{tag}*.tif"))[0]
        with rasterio.open(f) as src:
            b = gpd.GeoSeries.from_xy([bounds_4326[0], bounds_4326[2]], [bounds_4326[1], bounds_4326[3]],
                                      crs=4326).to_crs(src.crs)
            pad = 5_000
            win = from_bounds(b.x.min() - pad, b.y.min() - pad, b.x.max() + pad, b.y.max() + pad,
                              transform=src.transform).round_offsets().round_lengths()
            a = src.read(1, window=win).astype(float)
            a[a == src.nodata] = 0
            out[tag] = a
            tr, crs = src.window_transform(win), src.crs
    res = np.clip(out["V_E2020"] - out["V_NRES"], 0, None)
    r, c = np.nonzero(res > 0)
    x = tr.c + (c + 0.5) * tr.a
    y = tr.f + (r + 0.5) * tr.e
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)
    cells = [h3.latlng_to_cell(la, lo, H3_RES) for la, lo in zip(lat, lon)]
    return pd.DataFrame({"h3": cells, "res_vol": res[r, c], "height": out["H_ANBH"][r, c]})


def hex_share(px, t):
    hr = px["res_vol"].where(px["height"] >= t, 0.0).groupby(px["h3"]).sum()
    return hr / px.groupby("h3")["res_vol"].sum()


def district_share(grid, share, weight):
    d = grid.assign(s=grid["h3"].map(share), w=weight)
    d = d[d["in_study_area"] & d["s"].notna() & (d["w"] > 0)]
    return d.groupby("district").apply(lambda g: np.average(g["s"], weights=g["w"]), include_groups=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    pd.set_option("display.width", 200)

    census = census_table(raw / "dosm/reports/file_20260423103829.txt")
    census.to_csv(out / "census_housing_2020.csv")
    print("Census 2020, share of residents in flats, apartments, condominiums and serviced units")
    print(census[["population_2020", "highrise_pop_share", "highrise_hh_share", "highrise_pop_share_2010"]]
          .to_string(float_format=lambda v: f"{v:,.3f}"))
    tot = census[["pop_flat_apartment_condo", "pop_serviced_soho"]].to_numpy().sum() / census["population_2020"].sum()
    print(f"Study area overall: {tot:.3f}")

    grid = gpd.read_file(out / "grid.gpkg", layer="hex")
    px = ghsl_pixels(raw / "ghsl", grid.to_crs(4326).total_bounds)
    px = px[px["h3"].isin(set(grid["h3"]))]
    w = grid["pop_worldpop_2020"]
    target = census["highrise_pop_share"]

    shares = {float(t): hex_share(px, t) for t in THRESHOLDS}
    fit = pd.DataFrame({t: district_share(grid, s, w) for t, s in shares.items()}).reindex(target.index)
    fit.T.rename_axis("threshold_m").to_csv(out / "highrise_calibration_curves.csv")   # district share at each threshold
    err = fit.sub(target, axis=0)
    popw = census["population_2020"] / census["population_2020"].sum()

    # (a) one threshold for the whole study area: reported as the simple alternative
    rmse = (err ** 2).mul(popw, axis=0).sum().pow(0.5)
    best = float(rmse.idxmin())
    comp = pd.DataFrame({"census": target, "one_threshold": fit[best], "difference": fit[best] - target})
    print(f"\n(a) Single threshold for all districts: {best:.2f} m, population-weighted RMSE {rmse[best]:.3f}, "
          f"Pearson r {np.corrcoef(target, fit[best])[0, 1]:.3f}")
    print(comp.to_string(float_format=lambda v: f"{v:,.3f}"))

    # (b) main measure: one threshold per district, so each district total equals the census
    #     and the building data only decides where inside the district the high-rise residents are
    t_d = err.abs().idxmin(axis=1).astype(float)
    own = pd.Series({d: fit.loc[d, t_d[d]] for d in target.index})
    print("\n(b) District-specific thresholds (main measure)")
    print(pd.DataFrame({"threshold_m": t_d, "census": target, "building_data": own, "difference": own - target})
          .to_string(float_format=lambda v: f"{v:,.3f}"))

    vol = px.groupby("h3")["res_vol"].sum()
    hgt = (px["res_vol"] * px["height"]).groupby(px["h3"]).sum() / vol
    thr = grid["district"].map(t_d).where(grid["in_study_area"]).fillna(best)
    main = pd.Series(np.nan, index=grid.index)
    for t in sorted(thr.unique()):
        m = thr == t
        main[m] = grid.loc[m, "h3"].map(shares[float(t)])
    res = pd.DataFrame({
        "h3": grid["h3"],
        "res_vol_m3": grid["h3"].map(vol).fillna(0.0),
        "mean_height_m": grid["h3"].map(hgt),
        "hr_share": main,
        "hr_share_single": grid["h3"].map(shares[best]),
        "threshold_m": thr,
    })
    res.to_parquet(out / "highrise.parquet", index=False)

    g = grid.merge(res, on="h3")
    s = g[g["in_study_area"] & g["populated"]]
    pop_col = [c for c in g.columns if c.startswith("pop_2")][0]
    print(f"\nPopulated study cells: {len(s):,}; without residential building data: {int(s.hr_share.isna().sum()):,} "
          f"({s.loc[s.hr_share.isna(), pop_col].sum() / s[pop_col].sum() * 100:.1f}% of residents)")
    q = s["hr_share"].dropna()
    print("High-rise share across populated cells, percentiles 25/50/75/90:",
          q.quantile([.25, .5, .75, .9]).round(3).tolist(),
          f"| cells above 0.5: {(q > 0.5).mean() * 100:.1f}%")
    print(f"Estimated residents in high-rise housing: {(s[pop_col] * s['hr_share'].fillna(0)).sum():,.0f} "
          f"of {s[pop_col].sum():,.0f}")

    # validity check against an independent source: MEVnet sites classed as Strata
    sup = gpd.read_file(out / "chargers.gpkg", layer="supply")
    sup = sup[sup["in_study_area"] & (sup["source"] == "mevnet_existing")]
    j = gpd.sjoin(sup, g[["h3", "hr_share", "geometry"]], predicate="within")
    strata = j["category"].fillna("").eq("Strata")
    print(f"Mean high-rise share of the cell around MEVnet sites: Strata {j.loc[strata, 'hr_share'].mean():.3f} "
          f"(n={int(strata.sum())}), other categories {j.loc[~strata, 'hr_share'].mean():.3f} "
          f"(n={int((~strata).sum())}), all populated cells {q.mean():.3f}")
    print(f"\nWrote {out / 'highrise.parquet'} and {out / 'census_housing_2020.csv'}")


if __name__ == "__main__":
    main()
