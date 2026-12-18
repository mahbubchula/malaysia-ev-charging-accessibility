"""Stage 7. Model benchmark: what explains public AC accessibility?

Target   : log(1 + AC accessibility) of each populated study-area hexagon (merged baseline, road distance).
Features : cell-level density, high-rise share and road density; land use and residents within 5 km
           (the scale of the AC catchment); distances to the nearest mall, hospital, motorway
           interchange and the city centre. District income exists for seven districts only and is
           therefore kept out of the feature set.
Models   : mean baseline, linear regression, elastic net, random forest, extra trees, histogram
           gradient boosting, XGBoost, LightGBM, explainable boosting machine.
Design   : Stage 1 runs every model with default settings under three validation schemes:
           spatial blocks of about 250 km2 (main), spatial blocks of about 36 km2, and random folds.
           Stage 2 tunes the four best tunable models with nested cross-validation (Optuna inside
           the training blocks only) so the reported scores are untouched by tuning.
           Uncertainty comes from a bootstrap over spatial blocks; models are compared with a
           Wilcoxon signed-rank test on block-level errors.
No preprocessing is fitted outside a training fold.

Inputs : data/processed/deserts.gpkg, grid.gpkg, network_*.parquet, an OpenStreetMap extract (--pbf,
         first run only)
Outputs: data/processed/features.parquet, ml_benchmark.csv, ml_oof.parquet, ml_wilcoxon.csv,
         ml_feature_correlation.csv, ml_params.json

Run from the project root:  python -I code/09_models.py --pbf <extract.osm.pbf> --cache <dir>
"""
import argparse
import json
import subprocess
import time
import warnings
from pathlib import Path

import geopandas as gpd
import h3
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingRegressor
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore")
CRS_M = 32647
SEED = 20261126
KLCC = (101.7117, 3.1579)
FEATURES = {
    "log_pop_density": "Population density, cell (log)",
    "hr_share": "High-rise share, cell",
    "road_km_per_km2": "Road density, cell",
    "log_pop_5km": "Residents within 5 km (log)",
    "commercial_5km": "Commercial buildings, 5 km",
    "office_5km": "Offices, 5 km",
    "hotel_5km": "Hotels, 5 km",
    "fuel_5km": "Petrol stations, 5 km",
    "dist_mall_km": "Distance to mall",
    "dist_hospital_km": "Distance to hospital",
    "dist_interchange_km": "Distance to interchange",
    "dist_centre_km": "Distance to city center",
}
COUNT_COLS = ["commercial_5km", "office_5km", "hotel_5km", "fuel_5km"]
TAG_FILTER = ["nwr/amenity=hospital,fuel", "nwr/shop=mall", "nwr/tourism=hotel", "nwr/office",
              "nwr/building=office,commercial", "n/highway=motorway_junction"]
TUNABLE = ["Elastic net", "Random forest", "Extra trees", "Hist gradient boosting", "XGBoost", "LightGBM"]
ALL_MODELS = ["Mean baseline", "Linear regression", "Elastic net", "Random forest", "Extra trees",
              "Hist gradient boosting", "XGBoost", "LightGBM", "Explainable boosting"]


# ------------------------------------------------------------------ features
def poi_points(pbf, cache, bounds_m):
    cache.mkdir(parents=True, exist_ok=True)
    seq = cache / "poi.geojsonseq"
    if not seq.exists():
        tmp = cache / "poi.osm.pbf"
        subprocess.run(["osmium", "tags-filter", str(pbf), *TAG_FILTER, "-o", str(tmp), "--overwrite"], check=True)
        subprocess.run(["osmium", "export", str(tmp), "-f", "geojsonseq", "-o", str(seq), "--overwrite"], check=True)
    g = gpd.read_file(seq)
    g = g[g.geom_type != "LineString"].to_crs(CRS_M)       # closed ways are exported twice; keep the areas
    g["geometry"] = g.geometry.representative_point()
    x0, y0, x1, y1 = bounds_m
    g = g.cx[x0 - 15_000:x1 + 15_000, y0 - 15_000:y1 + 15_000]
    col = lambda k: g[k] if k in g else pd.Series(index=g.index, dtype=object)
    cats = {
        "mall": col("shop") == "mall", "hospital": col("amenity") == "hospital", "hotel": col("tourism") == "hotel",
        "fuel": col("amenity") == "fuel", "office": col("office").notna() | (col("building") == "office"),
        "commercial": col("building") == "commercial", "interchange": col("highway") == "motorway_junction",
    }
    return {k: np.c_[g[m].geometry.x, g[m].geometry.y] for k, m in cats.items()}


def build_features(data, pbf, cache):
    g = gpd.read_file(data / "deserts.gpkg", layer="hex")
    xy = g[["cx", "cy"]].to_numpy()
    f = pd.DataFrame({"h3": g["h3"], "district": g["district"]})
    f["log_pop_density"] = np.log10(g["pop_density_km2"].clip(lower=1))
    f["hr_share"] = g["hr_share"].fillna(0)

    n = pd.read_parquet(data / "network_nodes.parquet").set_index("osmid")
    e = pd.read_parquet(data / "network_edges.parquet")
    e["a"], e["b"] = np.minimum(e["u"], e["v"]), np.maximum(e["u"], e["v"])
    e = e.drop_duplicates(["a", "b"])                        # count two-way streets once
    mx = (n.loc[e["u"], "x"].to_numpy() + n.loc[e["v"], "x"].to_numpy()) / 2
    my = (n.loc[e["u"], "y"].to_numpy() + n.loc[e["v"], "y"].to_numpy()) / 2
    lon, lat = Transformer.from_crs(CRS_M, 4326, always_xy=True).transform(mx, my)
    cell = [h3.latlng_to_cell(la, lo, 8) for la, lo in zip(lat, lon)]
    km = pd.Series(e["length"].to_numpy() / 1000).groupby(cell).sum()
    f["road_km_per_km2"] = (g["h3"].map(km).fillna(0) / g["area_km2"]).to_numpy()

    allc = gpd.read_file(data / "grid.gpkg", layer="hex")    # includes the 20 km demand zone
    pcol = [c for c in allc.columns if c.startswith("pop_2")][0]
    tree = cKDTree(allc[["cx", "cy"]].to_numpy())
    pw = allc[pcol].to_numpy()
    f["log_pop_5km"] = np.log10([max(pw[i].sum(), 1) for i in tree.query_ball_point(xy, 5000)])

    pts = poi_points(pbf, cache, g.total_bounds)
    count = lambda k, r: np.array([len(i) for i in cKDTree(pts[k]).query_ball_point(xy, r)])
    near = lambda k: cKDTree(pts[k]).query(xy)[0] / 1000
    for k in ("commercial", "office", "hotel", "fuel"):
        f[f"{k}_5km"] = count(k, 5000)
    f["dist_mall_km"], f["dist_hospital_km"], f["dist_interchange_km"] = near("mall"), near("hospital"), near("interchange")
    c = gpd.GeoSeries.from_xy([KLCC[0]], [KLCC[1]], crs=4326).to_crs(CRS_M).iloc[0]
    f["dist_centre_km"] = np.hypot(xy[:, 0] - c.x, xy[:, 1] - c.y) / 1000

    f["y"] = np.log1p(g["ac_merged"].to_numpy())
    f["ac_merged"] = g["ac_merged"].to_numpy()
    f["block5"] = [h3.cell_to_parent(c_, 5) for c_ in f["h3"]]
    f["block6"] = [h3.cell_to_parent(c_, 6) for c_ in f["h3"]]
    f.to_parquet(data / "features.parquet", index=False)
    print("Land-use points used:", {k: len(v) for k, v in pts.items()})
    return f


# ------------------------------------------------------------------ models
def linear_prep(cols):
    idx = [cols.index(c) for c in COUNT_COLS]
    return make_pipeline(ColumnTransformer([("log", FunctionTransformer(np.log1p), idx)], remainder="passthrough"),
                         StandardScaler())


def make(name, cols, p=None, seed=SEED):
    p = dict(p or {})
    if name == "Mean baseline":
        return DummyRegressor()
    if name == "Linear regression":
        return make_pipeline(linear_prep(cols), LinearRegression())
    if name == "Elastic net":
        return make_pipeline(linear_prep(cols), ElasticNet(alpha=p.get("alpha", 0.01), l1_ratio=p.get("l1_ratio", 0.5),
                                                           max_iter=20000, random_state=seed))
    if name in ("Random forest", "Extra trees"):
        cls = RandomForestRegressor if name == "Random forest" else ExtraTreesRegressor
        d = p.get("max_depth", 0)
        return cls(n_estimators=p.get("n_estimators", 300), max_depth=None if d == 0 else d,
                   min_samples_leaf=p.get("min_samples_leaf", 1), max_features=p.get("max_features", 1.0),
                   n_jobs=4, random_state=seed)
    if name == "Hist gradient boosting":
        return HistGradientBoostingRegressor(learning_rate=p.get("learning_rate", 0.1), max_iter=p.get("max_iter", 200),
                                             max_leaf_nodes=p.get("max_leaf_nodes", 31),
                                             min_samples_leaf=p.get("min_samples_leaf", 20),
                                             l2_regularization=p.get("l2_regularization", 0.0), random_state=seed)
    if name == "XGBoost":
        d = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8)
        return xgb.XGBRegressor(**{**d, **p}, tree_method="hist", n_jobs=4, random_state=seed)
    if name == "LightGBM":
        d = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                 colsample_bytree=0.8)
        # one thread: LightGBM deadlocks on macOS when it shares an OpenMP runtime with other libraries
        return lgb.LGBMRegressor(**{**d, **p}, subsample_freq=1, verbose=-1, n_jobs=1, random_state=seed)
    if name == "Explainable boosting":
        return ExplainableBoostingRegressor(outer_bags=2, interactions=5, max_bins=128, random_state=seed, n_jobs=2)
    raise ValueError(name)


def space(name, t):
    if name == "Elastic net":
        return dict(alpha=t.suggest_float("alpha", 1e-4, 1.0, log=True), l1_ratio=t.suggest_float("l1_ratio", 0.0, 1.0))
    if name in ("Random forest", "Extra trees"):
        return dict(max_depth=t.suggest_int("max_depth", 3, 20), min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 25),
                    max_features=t.suggest_float("max_features", 0.25, 1.0))
    if name == "Hist gradient boosting":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    max_iter=t.suggest_int("max_iter", 100, 600, step=50),
                    max_leaf_nodes=t.suggest_int("max_leaf_nodes", 4, 40),
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 5, 80),
                    l2_regularization=t.suggest_float("l2_regularization", 1e-3, 20, log=True))
    if name == "XGBoost":
        return dict(n_estimators=t.suggest_int("n_estimators", 150, 700, step=50),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    max_depth=t.suggest_int("max_depth", 2, 7),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 30, log=True),
                    subsample=t.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 0.1, 20, log=True))
    if name == "LightGBM":
        return dict(n_estimators=t.suggest_int("n_estimators", 150, 700, step=50),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    num_leaves=t.suggest_int("num_leaves", 4, 48),
                    min_child_samples=t.suggest_int("min_child_samples", 5, 80),
                    subsample=t.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 0.1, 20, log=True))
    raise ValueError(name)


def tune(name, cols, X, y, groups, trials, seed):
    inner = list(GroupKFold(3).split(X, y, groups))

    def objective(t):
        p = space(name, t)
        err = [mean_squared_error(y[te], make(name, cols, p, seed).fit(X[tr], y[tr]).predict(X[te])) for tr, te in inner]
        return float(np.mean(err))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study.best_params, study.best_value


# ------------------------------------------------------------------ evaluation
def metrics(y, p):
    return {"r2": r2_score(y, p), "rmse": mean_squared_error(y, p) ** 0.5, "mae": mean_absolute_error(y, p)}


def block_bootstrap(y, p, blocks, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    ids = np.unique(blocks)
    where = {b: np.flatnonzero(blocks == b) for b in ids}
    out = []
    for _ in range(n):
        i = np.concatenate([where[b] for b in rng.choice(ids, len(ids))])
        out.append((r2_score(y[i], p[i]), mean_squared_error(y[i], p[i]) ** 0.5))
    a = np.array(out)
    return np.percentile(a[:, 0], [2.5, 97.5]), np.percentile(a[:, 1], [2.5, 97.5])


def row(stage, model, scheme, y, oof, folds, blocks):
    m = metrics(y, oof)
    fr = [r2_score(y[te], oof[te]) for te in folds]
    (r_lo, r_hi), (e_lo, e_hi) = block_bootstrap(y, oof, blocks)
    return {"stage": stage, "model": model, "validation": scheme, "r2": m["r2"], "r2_lo": r_lo, "r2_hi": r_hi,
            "rmse": m["rmse"], "rmse_lo": e_lo, "rmse_hi": e_hi, "mae": m["mae"],
            "r2_fold_mean": np.mean(fr), "r2_fold_sd": np.std(fr, ddof=1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--pbf")
    ap.add_argument("--cache", default="data/raw/osm_cache")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--rebuild", action="store_true", help="recompute features.parquet")
    a = ap.parse_args()
    data = Path(a.data)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pd.set_option("display.width", 230)
    t0 = time.time()

    fp = data / "features.parquet"
    f = build_features(data, a.pbf, Path(a.cache).expanduser()) if (a.rebuild or not fp.exists()) else pd.read_parquet(fp)
    cols = list(FEATURES)
    X, y = f[cols].to_numpy(float), f["y"].to_numpy()
    b5, b6 = f["block5"].to_numpy(), f["block6"].to_numpy()
    print(f"Cells: {len(f):,}; features: {len(cols)}; blocks: {len(set(b5))} large, {len(set(b6))} small")
    print(f[cols].describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())
    corr = f[cols].corr(method="spearman")
    corr.to_csv(data / "ml_feature_correlation.csv")
    hi = [(cols[i], cols[j], corr.iloc[i, j]) for i in range(len(cols)) for j in range(i) if abs(corr.iloc[i, j]) >= 0.8]
    print("Feature pairs with |Spearman| >= 0.8:", [(a_, b_, round(r, 2)) for a_, b_, r in hi] or "none")

    schemes = {
        "spatial blocks (250 km2)": [te for _, te in GroupKFold(5).split(X, y, b5)],
        "spatial blocks (36 km2)": [te for _, te in GroupKFold(5).split(X, y, b6)],
        "random folds": [te for _, te in KFold(5, shuffle=True, random_state=SEED).split(X)],
    }
    main_scheme = "spatial blocks (250 km2)"
    everything = np.arange(len(y))

    # ---- Stage 1: default settings, every model, every validation scheme
    rows, oof_default = [], {}
    for name in ALL_MODELS:
        for scheme, folds in schemes.items():
            oof = np.full(len(y), np.nan)
            for te in folds:
                tr = np.setdiff1d(everything, te)
                oof[te] = make(name, cols).fit(X[tr], y[tr]).predict(X[te])
            rows.append(row("default", name, scheme, y, oof, folds, b5))
            if scheme == main_scheme:
                oof_default[name] = oof
        print(f"  stage 1 done: {name} ({time.time() - t0:,.0f} s)", flush=True)
    s1 = pd.DataFrame(rows)
    rank = s1[(s1.validation == main_scheme) & s1.model.isin(TUNABLE)].sort_values("rmse")
    shortlist = rank["model"].head(4).tolist()
    print("\nStage 1, default settings")
    print(s1.pivot(index="model", columns="validation", values="r2").reindex(ALL_MODELS).round(3).to_string())
    print("Shortlist for tuning:", shortlist)

    # ---- Stage 2: nested cross-validation for the shortlist (main scheme)
    folds = schemes[main_scheme]
    oof_tuned, fold_params, inner_scores = {}, {}, {}
    for name in shortlist:
        oof, fold_params[name], inner_scores[name] = np.full(len(y), np.nan), [], []
        for k, te in enumerate(folds):
            tr = np.setdiff1d(everything, te)
            best, val = tune(name, cols, X[tr], y[tr], b5[tr], a.trials, SEED + k)
            oof[te] = make(name, cols, best).fit(X[tr], y[tr]).predict(X[te])
            fold_params[name].append(best)
            inner_scores[name].append(val)
        oof_tuned[name] = oof
        rows.append(row("tuned (nested)", name, main_scheme, y, oof, folds, b5))
        print(f"  stage 2 done: {name} ({time.time() - t0:,.0f} s)", flush=True)
    # the whole procedure "tune the shortlist, keep the model with the best inner score", scored on the outer folds
    auto = np.full(len(y), np.nan)
    picks = []
    for k, te in enumerate(folds):
        pick = min(shortlist, key=lambda m: inner_scores[m][k])
        picks.append(pick)
        auto[te] = oof_tuned[pick][te]
    rows.append(row("tuned (nested)", "Selected inside each fold", main_scheme, y, auto, folds, b5))

    bench = pd.DataFrame(rows)
    bench.to_csv(data / "ml_benchmark.csv", index=False)
    t2 = bench[bench.stage == "tuned (nested)"].sort_values("rmse")
    print("\nStage 2, tuned with nested spatial cross-validation (95% block-bootstrap intervals)")
    print(t2.drop(columns=["stage", "validation"]).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print("Model picked by the inner folds, per outer fold:", picks)
    selected = t2[t2.model.isin(shortlist)].iloc[0]["model"]

    # ---- paired comparison on block-level RMSE
    blocks = np.unique(b5)
    brmse = lambda p: np.array([mean_squared_error(y[b5 == b], p[b5 == b]) ** 0.5 for b in blocks])
    ref = brmse(oof_tuned[selected])
    comp = []
    cands = {**{f"{m} (tuned)": oof_tuned[m] for m in shortlist if m != selected},
             **{f"{m} (default)": oof_default[m] for m in ("Linear regression", "Mean baseline", "Explainable boosting")}}
    for label, p in cands.items():
        other = brmse(p)
        st, pv = wilcoxon(ref, other)
        comp.append({"reference": f"{selected} (tuned)", "compared_with": label, "blocks": len(blocks),
                     "median_block_rmse_reference": np.median(ref), "median_block_rmse_other": np.median(other),
                     "blocks_where_reference_better": int((ref < other).sum()), "wilcoxon_stat": st, "p_value": pv})
    wc = pd.DataFrame(comp)
    wc.to_csv(data / "ml_wilcoxon.csv", index=False)
    print("\nWilcoxon signed-rank test on block-level RMSE")
    print(wc.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    # ---- final hyperparameters on all cells (spatial inner folds), for the explanation stage
    final_params = {m: tune(m, cols, X, y, b5, max(a.trials, 40), SEED)[0] for m in shortlist}
    out = f[["h3", "district", "y", "block5"]].copy()
    out["fold"] = -1
    for k, te in enumerate(folds):
        out.loc[te, "fold"] = k
    for m, p in oof_tuned.items():
        out["oof_tuned_" + m] = p
    for m, p in oof_default.items():
        out["oof_default_" + m] = p
    out.to_parquet(data / "ml_oof.parquet", index=False)
    (data / "ml_params.json").write_text(json.dumps({
        "selected": selected, "shortlist": shortlist, "features": cols, "labels": FEATURES, "seed": SEED,
        "final_params": final_params, "fold_params": fold_params, "picked_inside_folds": picks}, indent=2))
    print(f"\nSelected model: {selected}. Total time {time.time() - t0:,.0f} s. Wrote ml_*.csv, ml_oof.parquet, ml_params.json")


if __name__ == "__main__":
    main()
