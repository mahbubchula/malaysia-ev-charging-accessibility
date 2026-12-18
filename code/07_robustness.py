"""Stage 5. Robustness of the AC accessibility and home charging desert results.

Tests
  A  catchment size (3, 5, 8 km), decay function (Gaussian, binary), distance (road, straight-line)
  B  high-rise measure: district-specific thresholds (main) against one common threshold
  C  airport effect: without charger sites within 4 km of KLIA
  D  AC share assumed for the planned chargers (50%, current share, 90%)
  E  missing chargers: Monte Carlo that adds 25 to 100% more AC chargers under three
     placement hypotheses, because the register is known to be incomplete

Every variant is compared with the main specification (road distance, Gaussian decay,
5 km, merged baseline) on: inequality, residents without access, the share of high-rise
residents below the variant's own median, overlap of the desert cells, and the district order.

Inputs : data/processed/accessibility.gpkg, highrise.parquet, chargers.gpkg, od_network.npz
Outputs: data/processed/robustness_specification.csv, robustness_planned_share.csv,
         robustness_montecarlo.csv, robustness_montecarlo_draws.parquet

Run from the project root:  python -I code/07_robustness.py
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

PER = 10_000
HR_CUT = 0.5
KLIA_XY_4326 = (101.698, 2.745)      # between the KLIA terminals
SEED = 20261126


def gauss(d, d0):
    g = (np.exp(-0.5 * (d / d0) ** 2) - np.exp(-0.5)) / (1 - np.exp(-0.5))
    return np.where(d <= d0, g, 0.0).astype(np.float32)


def binary(d, d0):
    return (d <= d0).astype(np.float32)


def wgini(x, w):
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum()
    cx = np.cumsum(x * w) / (x * w).sum()
    return 1 - np.sum((cw - np.r_[0, cw[:-1]]) * (cx + np.r_[0, cx[:-1]]))


def wquantile(x, w, q):
    o = np.argsort(x)
    return float(np.interp(q, np.cumsum(w[o]) / w.sum(), x[o]))


class Study:
    """Holds the fixed inputs and scores one accessibility vector against the main result."""

    def __init__(self, data):
        grid = gpd.read_file(data / "accessibility.gpkg", layer="hex")
        grid = grid.merge(pd.read_parquet(data / "highrise.parquet"), on="h3", how="left")
        self.sup = gpd.read_file(data / "chargers.gpkg", layer="supply")
        z = np.load(data / "od_network.npz")
        assert (z["h3"] == grid["h3"].to_numpy().astype(str)).all()
        assert (z["site_id"] == self.sup["site_id"].to_numpy().astype(str)).all()
        self.od = z["od"].T
        self.eu = cdist(grid[["cx", "cy"]].to_numpy(),
                        np.c_[self.sup.geometry.x, self.sup.geometry.y]).astype(np.float32)
        pop_col = [c for c in grid.columns if c.startswith("pop_2")][0]
        self.pop_all = grid[pop_col].to_numpy()
        self.s = (grid["in_study_area"] & (self.pop_all > 0)).to_numpy()
        g = grid[self.s]
        self.pop = g[pop_col].to_numpy()
        self.hr_share = g["hr_share"].fillna(0).to_numpy()
        self.hr_single = g["hr_share_single"].fillna(0).to_numpy()
        self.district = g["district"].to_numpy()
        self.districts = sorted(set(self.district))
        self.base = None
        self.base_cut = None

    def district_means(self, acc):
        return np.array([np.average(acc[self.district == d], weights=self.pop[self.district == d])
                         for d in self.districts])

    def score(self, acc, hr_share=None):
        hr_share = self.hr_share if hr_share is None else hr_share
        hr_pop = self.pop * hr_share
        own = wquantile(acc, self.pop, 0.5)
        desert = (hr_share >= HR_CUT) & (acc < own)
        dm = self.district_means(acc)
        out = {
            "mean": np.average(acc, weights=self.pop), "median": own, "gini": wgini(acc, self.pop),
            "pop_zero_access_pct": 100 * self.pop[acc == 0].sum() / self.pop.sum(),
            "highrise_low_access_pct": 100 * hr_pop[acc < own].sum() / hr_pop.sum(),
            "desert_cells": int(desert.sum()), "desert_residents": self.pop[desert].sum(),
            "kl_to_lowest_district_ratio": dm[self.districts.index("W.P. Kuala Lumpur")] / dm.min(),
            "two_lowest_districts": " & ".join(sorted(np.array(self.districts)[np.argsort(dm)[:2]])),
        }
        if self.base is not None:
            b_des = (self.hr_share >= HR_CUT) & (self.base < self.base_cut)
            out["spearman_cells_vs_main"] = spearmanr(acc, self.base)[0]
            out["spearman_districts_vs_main"] = spearmanr(dm, self.district_means(self.base))[0]
            out["desert_overlap_jaccard"] = (desert & b_des).sum() / max((desert | b_des).sum(), 1)
            out["main_deserts_retained_pct"] = 100 * (desert & b_des).sum() / b_des.sum()
            out["highrise_below_main_cutoff_pct"] = 100 * hr_pop[acc < self.base_cut].sum() / hr_pop.sum()
        return out

    def access(self, w, cap):
        served = w.T @ self.pop_all
        ratio = np.divide(cap, served, out=np.zeros(len(cap)), where=served > 0)
        return (w[self.s] @ ratio) * PER


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--draws", type=int, default=500)
    a = ap.parse_args()
    data = Path(a.data)
    pd.set_option("display.width", 250)
    st = Study(data)
    sup = st.sup
    ex = sup["source"].isin(["mevnet_existing", "ocm_addition"]).to_numpy()
    prop = sup["source"].eq("mevnet_proposed").to_numpy()
    ac = np.where(ex, sup["ac"].to_numpy(), 0).astype(float)
    dc = np.where(ex, sup["dc"].to_numpy(), 0).astype(float)
    strata = sup["category"].fillna("").eq("Strata").to_numpy()

    w_main = gauss(st.od, 5_000)
    st.base = st.access(w_main, ac)
    st.base_cut = wquantile(st.base, st.pop, 0.5)

    # ---- A, B, C: specification tests --------------------------------------------------
    rows = [{"test": "main", "variant": "road, Gaussian, 5 km", **st.score(st.base)}]
    for name, d in (("road", st.od), ("straight-line", st.eu)):
        for d0 in (3_000, 5_000, 8_000):
            for dn, fn in (("Gaussian", gauss), ("binary", binary)):
                if (name, d0, dn) == ("road", 5_000, "Gaussian"):
                    continue
                rows.append({"test": "A catchment / decay / distance", "variant": f"{name}, {dn}, {d0 // 1000} km",
                             **st.score(st.access(fn(d, d0), ac))})
    rows.append({"test": "B high-rise measure", "variant": "one common height threshold",
                 **st.score(st.base, st.hr_single)})
    rows.append({"test": "B strata sites", "variant": "strata sites not counted as public",
                 **st.score(st.access(w_main, np.where(strata, 0, ac)))})
    klia = gpd.GeoSeries.from_xy([KLIA_XY_4326[0]], [KLIA_XY_4326[1]], crs=4326).to_crs(sup.crs).iloc[0]
    near_klia = (sup.geometry.distance(klia) < 4_000).to_numpy()
    acc_k = st.access(w_main, np.where(near_klia, 0, ac))
    rows.append({"test": "C airport", "variant": f"without {int((near_klia & ex).sum())} sites "
                 f"({int(ac[near_klia].sum())} AC) within 4 km of KLIA", **st.score(acc_k)})
    spec = pd.DataFrame(rows)
    spec.to_csv(data / "robustness_specification.csv", index=False)
    show = ["test", "variant", "gini", "pop_zero_access_pct", "highrise_low_access_pct", "desert_cells",
            "desert_residents", "desert_overlap_jaccard", "main_deserts_retained_pct", "spearman_cells_vs_main",
            "spearman_districts_vs_main", "kl_to_lowest_district_ratio", "two_lowest_districts"]
    print("A to C. Specification tests (AC, current merged network)")
    print(spec[show].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    i = st.districts.index("Sepang")
    print(f"\nSepang mean AC access: {st.district_means(st.base)[i]:.2f} with airport sites, "
          f"{st.district_means(acc_k)[i]:.2f} without")

    # DC catchment
    drows = []
    for d0 in (5_000, 10_000, 15_000):
        x = st.access(gauss(st.od, d0), dc)
        drows.append({"dc_catchment_km": d0 // 1000, "mean": np.average(x, weights=st.pop), "gini": wgini(x, st.pop),
                      "pop_zero_access_pct": 100 * st.pop[x == 0].sum() / st.pop.sum()})
    print("\nDC catchment size")
    print(pd.DataFrame(drows).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    # ---- D: AC share of the planned chargers --------------------------------------------
    inside = sup["in_study_area"].to_numpy()
    cur_share = ac[inside].sum() / (ac[inside].sum() + dc[inside].sum())
    npro = sup["n_proposed"].to_numpy().astype(float)
    prow = []
    for label, sh in (("50% AC", 0.5), (f"current share ({cur_share:.0%})", cur_share), ("90% AC (national target mix)", 0.9)):
        x = st.access(w_main, ac + npro * sh)
        r = st.score(x)
        prow.append({"planned_ac_share": label, "ac_chargers_in_area": round(float((ac + npro * sh)[inside].sum())),
                     "mean": r["mean"], "gini": r["gini"], "pop_zero_access_pct": r["pop_zero_access_pct"],
                     "highrise_below_today_median_pct": r["highrise_below_main_cutoff_pct"],
                     "klang_highrise_below_today_median_pct": 100 * (st.pop * st.hr_share)[(x < st.base_cut) & (st.district == "Klang")].sum()
                     / (st.pop * st.hr_share)[st.district == "Klang"].sum()})
    pl = pd.DataFrame(prow)
    pl.to_csv(data / "robustness_planned_share.csv", index=False)
    print("\nD. Planned rollout under different AC shares")
    print(pl.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    # ---- E: missing chargers Monte Carlo -------------------------------------------------
    rng = np.random.default_rng(SEED)
    served = w_main.T @ st.pop_all
    ok = served > 0
    w_s = w_main[st.s]
    placements = {
        "like existing sites": np.where(ex, ac, 0.0),
        "at proposed sites": np.where(prop, npro, 0.0),
        "any listed site": (ex | prop).astype(float),
    }
    total_ac = ac.sum()
    draws = []
    for level in (0.25, 0.50, 0.75, 1.00):
        n_add = int(round(level * total_ac))
        for pname, p in placements.items():
            caps = ac[None, :] + rng.multinomial(n_add, p / p.sum(), size=a.draws)
            ratio = np.divide(caps, served[None, :], out=np.zeros_like(caps, dtype=float), where=ok[None, :])
            acc = (w_s @ ratio.T.astype(np.float32)) * PER            # cells x draws
            for k in range(a.draws):
                r = st.score(acc[:, k].astype(float))
                draws.append({"added_pct": int(level * 100), "placement": pname, "draw": k,
                              **{c: r[c] for c in ("gini", "pop_zero_access_pct", "highrise_low_access_pct",
                                                   "highrise_below_main_cutoff_pct", "desert_overlap_jaccard",
                                                   "main_deserts_retained_pct", "spearman_cells_vs_main",
                                                   "spearman_districts_vs_main", "kl_to_lowest_district_ratio",
                                                   "two_lowest_districts")}})
        print(f"  Monte Carlo: +{int(level * 100)}% done", flush=True)
    dr = pd.DataFrame(draws)
    dr.to_parquet(data / "robustness_montecarlo_draws.parquet", index=False)
    num = [c for c in dr.columns if c not in ("added_pct", "placement", "draw", "two_lowest_districts")]
    g = dr.groupby(["added_pct", "placement"])
    mc = g[num].mean().add_suffix("_mean").join(g[num].quantile(0.05).add_suffix("_p05")).join(
        g[num].quantile(0.95).add_suffix("_p95"))
    mc["gombak_klang_lowest_pct"] = 100 * g["two_lowest_districts"].apply(lambda s: (s == "Gombak & Klang").mean())
    mc.to_csv(data / "robustness_montecarlo.csv")
    cols = ["gini_mean", "gini_p05", "gini_p95", "highrise_low_access_pct_mean", "main_deserts_retained_pct_mean",
            "main_deserts_retained_pct_p05", "spearman_cells_vs_main_mean", "spearman_districts_vs_main_mean",
            "kl_to_lowest_district_ratio_mean", "gombak_klang_lowest_pct"]
    print(f"\nE. Missing chargers, {a.draws} draws per row (main result: Gini {rows[0]['gini']:.2f}, "
          f"high-rise residents below median {rows[0]['highrise_low_access_pct']:.1f}%)")
    print(mc[cols].to_string(float_format=lambda v: f"{v:,.2f}"))
    print(f"\nWrote robustness_*.csv to {data}")


if __name__ == "__main__":
    main()
