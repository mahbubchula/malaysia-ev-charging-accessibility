"""Stage 2b. Gaussian two step floating catchment area (G2SFCA) accessibility.

Demand : every populated hexagon in the study area plus the 20 km demand zone.
Supply : charger counts per site, AC and DC handled separately.
Distance: road-network driving distance (main) and straight-line (comparison).
Results are reported for study-area residents only.

Scenarios
  mevnet        MEVnet existing chargers only
  merged        MEVnet existing + Open Charge Map additions            (main baseline)
  no_strata     merged, without sites MEVnet classes as Strata (condominium)
  planned       merged + MEVnet proposed chargers; the register gives no AC/DC
                split for proposed chargers, so the existing AC share is assumed

Inputs : data/processed/grid.gpkg, chargers.gpkg, od_network.npz
Outputs: data/processed/accessibility.gpkg (layer hex), accessibility_summary.csv,
         accessibility_by_district.csv

Run from the project root:  python -I code/04_accessibility.py
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

D0 = {"ac": 5_000.0, "dc": 10_000.0}     # catchment sizes in metres
PER = 10_000                              # report chargers per 10,000 residents
SCENARIOS = ("mevnet", "merged", "no_strata", "planned")


def gauss(d, d0):
    g = (np.exp(-0.5 * (d / d0) ** 2) - np.exp(-0.5)) / (1 - np.exp(-0.5))
    return np.where(d <= d0, g, 0.0).astype(np.float32)


def g2sfca(w, pop, cap):
    """w: cells x sites decay weights. Returns supply units per person for each cell."""
    served = w.T @ pop
    ratio = np.divide(cap, served, out=np.zeros_like(cap, dtype=float), where=served > 0)
    return w @ ratio


def wgini(x, w):
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum()
    cx = np.cumsum(x * w) / (x * w).sum()
    return 1 - np.sum((cw - np.r_[0, cw[:-1]]) * (cx + np.r_[0, cx[:-1]]))


def wquantile(x, w, q):
    o = np.argsort(x)
    return float(np.interp(q, np.cumsum(w[o]) / w.sum(), x[o]))


def capacities(sup):
    ex = sup["source"].isin(["mevnet_existing", "ocm_addition"]).to_numpy()
    inside = sup["in_study_area"].to_numpy()
    ac_share = sup.loc[ex & inside, "ac"].sum() / sup.loc[ex & inside, ["ac", "dc"]].to_numpy().sum()
    strata = sup["category"].fillna("").eq("Strata").to_numpy()
    masks = {"mevnet": sup["source"].eq("mevnet_existing").to_numpy(), "merged": ex, "no_strata": ex & ~strata}
    caps = {}
    for kind in ("ac", "dc"):
        base = sup[kind].to_numpy().astype(float)
        prop = sup["n_proposed"].to_numpy() * (ac_share if kind == "ac" else 1 - ac_share)
        for scen, m in masks.items():
            caps[kind, scen] = np.where(m, base, 0.0)
        caps[kind, "planned"] = caps[kind, "merged"] + prop
    return caps, ac_share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    a = ap.parse_args()
    data = Path(a.data)
    pd.set_option("display.width", 220)

    grid = gpd.read_file(data / "grid.gpkg", layer="hex")
    sup = gpd.read_file(data / "chargers.gpkg", layer="supply")
    pop_col = [c for c in grid.columns if c.startswith("pop_2")][0]
    pop = grid[pop_col].to_numpy()
    study = (grid["in_study_area"] & (pop > 0)).to_numpy()
    inside = sup["in_study_area"].to_numpy()
    caps, ac_share = capacities(sup)
    print(f"Demand: {int((pop > 0).sum()):,} populated cells, {pop.sum():,.0f} residents "
          f"({pop[study].sum():,.0f} in the study area). Supply sites: {len(sup):,}.")
    print(f"Assumed AC share of proposed chargers (current share in the study area): {ac_share:.3f}")

    dist = {"euclid": cdist(grid[["cx", "cy"]].to_numpy(), np.c_[sup.geometry.x, sup.geometry.y]).astype(np.float32)}
    od_file = data / "od_network.npz"
    if od_file.exists():
        z = np.load(od_file)
        assert (z["site_id"] == sup["site_id"].to_numpy().astype(str)).all(), "site order changed: rerun 03_network.py"
        assert (z["h3"] == grid["h3"].to_numpy().astype(str)).all(), "grid order changed: rerun 03_network.py"
        dist = {"network": z["od"].T, **dist}
    main_mode = next(iter(dist))
    print(f"Main distance measure: {main_mode}")

    rows = []
    for mode, d in dist.items():
        for kind in ("ac", "dc"):
            w = gauss(d, D0[kind])
            ref = None
            for scen in ("merged", "mevnet", "no_strata", "planned"):
                acc = g2sfca(w, pop, caps[kind, scen]) * PER
                grid[f"{kind}_{scen}" + ("" if mode == main_mode else f"_{mode}")] = acc
                x, wt = acc[study], pop[study]
                if scen == "merged":
                    ref = wquantile(x, wt, 0.5) / 2
                rows.append({
                    "distance": mode, "type": kind.upper(), "scenario": scen,
                    "chargers_in_area": round(float(caps[kind, scen][inside].sum())),
                    "mean": np.average(x, weights=wt), "median": wquantile(x, wt, 0.5),
                    "p10": wquantile(x, wt, 0.1), "p90": wquantile(x, wt, 0.9),
                    "gini": wgini(x, wt),
                    "pop_zero_access_pct": 100 * wt[x == 0].sum() / wt.sum(),
                    "pop_below_half_current_median_pct": 100 * wt[x < ref].sum() / wt.sum(),
                })
    s = pd.DataFrame(rows)
    s["scenario"] = pd.Categorical(s["scenario"], SCENARIOS)
    s = s.sort_values(["distance", "type", "scenario"], ascending=[False, True, True])
    s.to_csv(data / "accessibility_summary.csv", index=False)
    print("\nPopulation-weighted accessibility of study-area residents, chargers per 10,000 residents")
    print(s.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    if "network" in dist:
        print("\nNetwork versus straight-line, same cells (study area, populated):")
        for kind in ("ac", "dc"):
            n_, e_ = grid.loc[study, f"{kind}_merged"], grid.loc[study, f"{kind}_merged_euclid"]
            print(f"  {kind.upper()} merged: Spearman rho {spearmanr(n_, e_)[0]:.3f}; "
                  f"cells with zero access {int((n_ == 0).sum())} (network) vs {int((e_ == 0).sum())} (straight-line)")

    d = grid[study].assign(_p=pop[study])
    cols = ["ac_mevnet", "ac_merged", "ac_no_strata", "ac_planned", "dc_merged", "dc_planned"]
    by = d.groupby("district").apply(lambda g: pd.Series(
        {"population": g["_p"].sum(), **{c: np.average(g[c], weights=g["_p"]) for c in cols}}), include_groups=False)
    by.to_csv(data / "accessibility_by_district.csv")
    print("\nPopulation-weighted mean by district (main distance measure)")
    print(by.to_string(float_format=lambda v: f"{v:,.2f}"))

    grid.to_file(data / "accessibility.gpkg", layer="hex", driver="GPKG")
    print(f"\nWrote {data / 'accessibility.gpkg'}")


if __name__ == "__main__":
    main()
