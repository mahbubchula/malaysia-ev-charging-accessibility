"""Stage 4. Home charging deserts: high-rise housing with weak public AC access.

Definitions (populated study-area cells)
  high-rise cell : at least HR_CUT of residents live in high-rise housing
                   (a median split is not usable: the median cell has no high-rise at all)
  low access     : AC accessibility below the population-weighted median of the
                   current network (the same fixed cut-off is applied to every scenario)
  desert         : high-rise cell with low access
People-based count: residents in high-rise housing who live in low-access cells.

Spatial statistics: global Moran's I of AC accessibility, and bivariate local Moran
(high-rise share against neighbouring AC accessibility) to locate significant
high-rise / low-access clusters. Neighbours are the six adjacent hexagons.

Inputs : data/processed/accessibility.gpkg, highrise.parquet
Outputs: data/processed/deserts.gpkg (layer hex), deserts_zones.csv,
         deserts_by_district.csv, deserts_sensitivity.csv

Run from the project root:  python -I code/06_deserts.py
"""
import argparse
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local_BV
from libpysal.weights import W

HR_CUT = 0.5
SCENARIOS = {"current": "ac_merged", "without strata": "ac_no_strata", "planned": "ac_planned"}
ZONES = ["desert (high-rise, low access)", "high-rise, served", "landed, low access", "landed, served"]


def wquantile(x, w, q):
    o = np.argsort(x)
    return float(np.interp(q, np.cumsum(w[o]) / w.sum(), x[o]))


def zone(hr, low):
    return np.select([hr & low, hr & ~low, ~hr & low], ZONES[:3], ZONES[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--permutations", type=int, default=999)
    a = ap.parse_args()
    data = Path(a.data)
    pd.set_option("display.width", 220)

    g = gpd.read_file(data / "accessibility.gpkg", layer="hex")
    g = g.merge(pd.read_parquet(data / "highrise.parquet"), on="h3", how="left")
    pop_col = [c for c in g.columns if c.startswith("pop_2")][0]
    g = g[g["in_study_area"] & (g[pop_col] > 0)].reset_index(drop=True)
    g["hr_share"] = g["hr_share"].fillna(0.0)
    pop = g[pop_col].to_numpy()
    g["pop_highrise"] = pop * g["hr_share"]
    hr = (g["hr_share"] >= HR_CUT).to_numpy()
    cut = wquantile(g["ac_merged"].to_numpy(), pop, 0.5)
    print(f"Cells: {len(g):,} populated, {pop.sum():,.0f} residents, {g.pop_highrise.sum():,.0f} in high-rise housing")
    print(f"High-rise cells (share >= {HR_CUT}): {int(hr.sum()):,}. Low-access cut-off: "
          f"{cut:.2f} AC chargers per 10,000 residents (median resident, current network)")

    # zones under each scenario, same cut-off throughout
    zrows, drows = [], []
    for name, col in SCENARIOS.items():
        low = (g[col] < cut).to_numpy()
        z = zone(hr, low)
        g["zone_" + name.replace(" ", "_")] = z
        for k in ZONES:
            m = z == k
            zrows.append({"scenario": name, "zone": k, "cells": int(m.sum()), "residents": pop[m].sum(),
                          "residents_pct": 100 * pop[m].sum() / pop.sum(),
                          "highrise_residents": g.loc[m, "pop_highrise"].sum()})
        d = g.assign(low=low, des=hr & low)
        by = d.groupby("district").apply(lambda x: pd.Series({
            "residents": x[pop_col].sum(),
            "highrise_residents": x["pop_highrise"].sum(),
            "desert_cells": int(x["des"].sum()),
            "residents_in_deserts": x.loc[x["des"], pop_col].sum(),
            "highrise_residents_low_access": x.loc[x["low"], "pop_highrise"].sum(),
        }), include_groups=False)
        by.loc["STUDY AREA"] = by.sum()
        by["pct_highrise_residents_low_access"] = 100 * by["highrise_residents_low_access"] / by["highrise_residents"]
        by.insert(0, "scenario", name)
        drows.append(by.reset_index())
    zt = pd.DataFrame(zrows)
    zt.to_csv(data / "deserts_zones.csv", index=False)
    dt = pd.concat(drows, ignore_index=True)
    dt.to_csv(data / "deserts_by_district.csv", index=False)
    print("\nZones by scenario")
    print(zt.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    print("\nHigh-rise residents with low public AC access, by district")
    piv = dt.pivot(index="district", columns="scenario", values="highrise_residents_low_access")[list(SCENARIOS)]
    pct = dt.pivot(index="district", columns="scenario", values="pct_highrise_residents_low_access")[list(SCENARIOS)]
    print(piv.join(pct.add_suffix(" %")).to_string(float_format=lambda v: f"{v:,.1f}"))

    # are landed and high-rise residents served differently?
    for name, col in SCENARIOS.items():
        x = g[col].to_numpy()
        hi = np.average(x, weights=g["pop_highrise"])
        la = np.average(x, weights=pop - g["pop_highrise"])
        print(f"Mean AC access, {name}: high-rise residents {hi:.2f}, landed residents {la:.2f}")

    # sensitivity of the desert count to both cut-offs (current network)
    srows = []
    x = g["ac_merged"].to_numpy()
    for hc in (0.3, 0.5, 0.7):
        for label, c in (("median", cut), ("lowest third", wquantile(x, pop, 1 / 3)), ("half of median", cut / 2)):
            des = (g["hr_share"].to_numpy() >= hc) & (x < c)
            srows.append({"highrise_cut": hc, "access_cut": label, "cut_value": c, "desert_cells": int(des.sum()),
                          "residents_in_deserts": pop[des].sum(),
                          "highrise_residents_low_access": g.loc[x < c, "pop_highrise"].sum()})
    st = pd.DataFrame(srows)
    st.to_csv(data / "deserts_sensitivity.csv", index=False)
    print("\nSensitivity of the current-network desert count")
    print(st.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    # spatial statistics on the hexagon adjacency graph
    ids = set(g["h3"])
    nb = {c: [n for n in h3.grid_ring(c, 1) if n in ids] for c in g["h3"]}
    w = W(nb, silence_warnings=True)
    w.transform = "r"
    order = [w.id_order.index(c) for c in g["h3"]]
    assert order == list(range(len(g))), "weights order differs from table order"
    np.random.seed(20261126)
    # Accessibility has a heavy right tail (a few near-empty cells beside large charger sites,
    # mainly around KLIA), so the spatial statistics use log(1 + accessibility).
    mi = Moran(np.log1p(g["ac_merged"].to_numpy()), w, permutations=a.permutations)
    raw = Moran(g["ac_merged"].to_numpy(), w, permutations=a.permutations)
    print(f"\nGlobal Moran's I, current AC accessibility (log scale): {mi.I:.3f} (pseudo p = {mi.p_sim:.3f}); "
          f"raw scale {raw.I:.3f}; cells without neighbours: {len(w.islands)}")
    mh = Moran(g["hr_share"].to_numpy(), w, permutations=a.permutations)
    print(f"Global Moran's I, high-rise share: {mh.I:.3f} (pseudo p = {mh.p_sim:.3f})")
    for name, col in SCENARIOS.items():
        lb = Moran_Local_BV(g["hr_share"].to_numpy(), np.log1p(g[col].to_numpy()), w,
                            permutations=a.permutations, seed=20261126)
        sig = lb.p_sim < 0.05
        hl = sig & (lb.q == 4)          # high high-rise share, low neighbouring access
        g["lisa_" + name.replace(" ", "_")] = np.select(
            [hl, sig & (lb.q == 1), sig & (lb.q == 3), sig & (lb.q == 2)],
            ["high-rise / low access", "high-rise / high access", "landed / low access", "landed / high access"],
            "not significant")
        print(f"Bivariate local Moran, {name}: {int(hl.sum()):,} significant high-rise / low-access cells, "
              f"{pop[hl].sum():,.0f} residents, {g.loc[hl, 'pop_highrise'].sum():,.0f} in high-rise housing")
        if name == "current":
            top = g[hl].groupby("district").agg(cells=("h3", "size"), residents=(pop_col, "sum")).sort_values("residents", ascending=False)
            print(top.to_string(float_format=lambda v: f"{v:,.0f}"))

    g.to_file(data / "deserts.gpkg", layer="hex", driver="GPKG")
    print(f"\nWrote {data / 'deserts.gpkg'}")


if __name__ == "__main__":
    main()
