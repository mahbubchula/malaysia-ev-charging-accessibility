"""Stage 8. Explaining the selected model.

SHAP values describe how each feature moves the model's prediction. They are not causal effects.

What is computed
  1. Held-out SHAP: every cell is explained by a model that never saw its spatial block
     (the same outer folds and per-fold tuned settings as the benchmark).
  2. Global importance (mean absolute SHAP) with block-bootstrap intervals and direction.
  3. Stability: importance ranking in each fold and the mean pairwise rank correlation.
  4. Agreement: the same importance from the other shortlisted tree models, and a
     model-agnostic check with permutation importance on the held-out folds.
  5. Effect shapes: SHAP dependence (saved per cell) and accumulated local effects (ALE).
  6. Interactions: SHAP interaction values of the final model.
  7. Local explanations for six cases, including a home charging desert cell.
  8. Error analysis: held-out residuals by district and by desert zone.

Inputs : data/processed/features.parquet, ml_params.json, ml_oof.parquet, deserts.gpkg
Outputs: data/processed/ml_shap_oof.parquet, ml_shap_importance.csv, ml_shap_folds.csv,
         ml_shap_agreement.csv, ml_shap_interactions.csv, ml_ale.csv, ml_local_cases.csv,
         ml_residuals.csv, ml_xai_summary.json

Run from the project root:  python -I code/10_shap.py
"""
import argparse
import importlib.util
import json
import warnings
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("models", Path(__file__).resolve().parent / "09_models.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
SEED = M.SEED
TREE = {"Random forest", "Extra trees", "Hist gradient boosting", "XGBoost", "LightGBM"}


def tree_shap(model, X):
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X)
    return np.asarray(sv), float(np.ravel(ex.expected_value)[0])


def ale_1d(predict, X, j, bins=20):
    """First-order accumulated local effect of feature j, centred on its data-weighted mean."""
    x = X[:, j]
    q = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return None
    idx = np.clip(np.digitize(x, q[1:-1], right=True), 0, len(q) - 2)
    eff, n = np.zeros(len(q) - 1), np.zeros(len(q) - 1)
    for k in range(len(q) - 1):
        m = idx == k
        if not m.any():
            continue
        lo, hi = X[m].copy(), X[m].copy()
        lo[:, j], hi[:, j] = q[k], q[k + 1]
        eff[k], n[k] = (predict(hi) - predict(lo)).mean(), m.sum()
    ale = np.r_[0, np.cumsum(eff)]
    centre = np.sum(((ale[:-1] + ale[1:]) / 2) * n) / n.sum()
    return q, ale - centre, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    data = Path(a.data)
    pd.set_option("display.width", 230)

    f = pd.read_parquet(data / "features.parquet")
    P = json.loads((data / "ml_params.json").read_text())
    oof = pd.read_parquet(data / "ml_oof.parquet")
    assert (oof["h3"] == f["h3"]).all()
    cols, labels = P["features"], P["labels"]
    X, y, blocks, fold = f[cols].to_numpy(float), f["y"].to_numpy(), f["block5"].to_numpy(), oof["fold"].to_numpy()
    tree_models = [m for m in P["shortlist"] if m in TREE]
    # The tuned shortlist is statistically tied on pooled error, so the model to explain is chosen by rule:
    # the tree ensemble with the lowest pooled held-out RMSE (exact TreeSHAP and interaction values).
    bench = pd.read_csv(data / "ml_benchmark.csv")
    tuned = bench[(bench["stage"] == "tuned (nested)") & bench["model"].isin(tree_models)].sort_values("rmse")
    selected = tuned["model"].iloc[0]
    print(f"Lowest pooled RMSE overall: {P['selected']}. Tree ensemble with the lowest pooled RMSE: {selected}.")
    print(f"Explaining: {selected}. Other tree models for the agreement check: {[m for m in tree_models if m != selected]}")

    # ---- 1. held-out SHAP for every shortlisted tree model, plus permutation importance for the selected one
    rng = np.random.default_rng(SEED)
    held, base, fold_imp, perm = {}, {}, {}, []
    for name in tree_models:
        sv = np.zeros_like(X)
        b = np.zeros(len(y))
        fi = []
        for k in range(5):
            te, tr = fold == k, fold != k
            m = M.make(name, cols, P["fold_params"][name][k]).fit(X[tr], y[tr])
            sv[te], b[te] = tree_shap(m, X[te])
            fi.append(np.abs(sv[te]).mean(0))
            if name == selected:
                ref = mean_squared_error(y[te], m.predict(X[te])) ** 0.5
                for j in range(len(cols)):
                    inc = []
                    for _ in range(20):
                        Xp = X[te].copy()
                        Xp[:, j] = rng.permutation(Xp[:, j])
                        inc.append(mean_squared_error(y[te], m.predict(Xp)) ** 0.5 - ref)
                    perm.append({"fold": k, "feature": cols[j], "rmse_increase": float(np.mean(inc))})
        held[name], base[name], fold_imp[name] = sv, b, np.array(fi)
        print(f"  held-out SHAP done: {name}", flush=True)
    sv, b = held[selected], base[selected]
    pred = oof["oof_tuned_" + selected].to_numpy()
    add_err = float(np.abs(b + sv.sum(1) - pred).max())

    # ---- 2. global importance with block-bootstrap intervals
    ids = np.unique(blocks)
    where = {i: np.flatnonzero(blocks == i) for i in ids}
    absv = np.abs(sv)
    boot = np.array([absv[np.concatenate([where[i] for i in rng.choice(ids, len(ids))])].mean(0) for _ in range(a.boot)])
    imp = pd.DataFrame({"feature": cols, "label": [labels[c] for c in cols], "mean_abs_shap": absv.mean(0),
                        "lo": np.percentile(boot, 2.5, axis=0), "hi": np.percentile(boot, 97.5, axis=0)})
    imp["share_pct"] = 100 * imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    imp["direction_spearman"] = [spearmanr(X[:, j], sv[:, j])[0] for j in range(len(cols))]
    rank_boot = (-boot).argsort(1).argsort(1) + 1
    imp["rank"] = (-absv.mean(0)).argsort().argsort() + 1
    imp["rank_lo"], imp["rank_hi"] = np.percentile(rank_boot, 2.5, axis=0), np.percentile(rank_boot, 97.5, axis=0)

    # ---- 3. stability across folds
    fi = fold_imp[selected]
    pair = [spearmanr(fi[i], fi[j])[0] for i in range(5) for j in range(i + 1, 5)]
    fr = (-fi).argsort(1).argsort(1) + 1
    imp["fold_rank_min"], imp["fold_rank_max"] = fr.min(0), fr.max(0)
    folds_tbl = pd.DataFrame(fi, columns=cols)
    folds_tbl.insert(0, "fold", range(5))
    folds_tbl.to_csv(data / "ml_shap_folds.csv", index=False)

    # ---- 4. agreement across models and with permutation importance
    pm = pd.DataFrame(perm).groupby("feature")["rmse_increase"].agg(["mean", "std"]).reindex(cols)
    imp["perm_rmse_increase"], imp["perm_sd"] = pm["mean"].to_numpy(), pm["std"].to_numpy()
    vectors = {f"SHAP, {m}": np.abs(held[m]).mean(0) for m in tree_models}
    vectors[f"Permutation, {selected}"] = pm["mean"].to_numpy()
    final = M.make(selected, cols, P["final_params"][selected]).fit(X, y)
    sv_in, _ = tree_shap(final, X)
    vectors[f"SHAP in-sample, {selected}"] = np.abs(sv_in).mean(0)
    if "Elastic net" in P["final_params"]:        # linear cross-check: standardised coefficients
        en = M.make("Elastic net", cols, P["final_params"]["Elastic net"]).fit(X, y)
        first = [cols.index(c) for c in M.COUNT_COLS]            # the pipeline moves the log-count columns first
        order = first + [i for i in range(len(cols)) if i not in first]
        coef = np.zeros(len(cols))
        coef[order] = en[-1].coef_
        imp["elastic_net_coef"] = coef
        vectors["|coefficient|, Elastic net"] = np.abs(coef)
    for m in tree_models:
        if m != selected:
            imp["mean_abs_shap_" + m] = np.abs(held[m]).mean(0)
    agree = pd.DataFrame({a_: {b_: spearmanr(va, vb)[0] for b_, vb in vectors.items()} for a_, va in vectors.items()})
    agree.to_csv(data / "ml_shap_agreement.csv")
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(data / "ml_shap_importance.csv", index=False)

    # ---- 5. accumulated local effects for the six leading features (final model)
    top = imp["feature"].head(6).tolist()
    rows = []
    for c in top:
        j = cols.index(c)
        q, ale, n = ale_1d(final.predict, X, j)
        bs = []
        for _ in range(100):
            i = np.concatenate([where[k] for k in rng.choice(ids, len(ids))])
            r = ale_1d(final.predict, X[i], j)
            bs.append(np.interp(q, r[0], r[1]))
        bs = np.array(bs)
        for k in range(len(q)):
            rows.append({"feature": c, "label": labels[c], "x": q[k], "ale": ale[k],
                         "lo": np.percentile(bs[:, k], 2.5), "hi": np.percentile(bs[:, k], 97.5),
                         "n_in_bin": n[k] if k < len(n) else np.nan})
    pd.DataFrame(rows).to_csv(data / "ml_ale.csv", index=False)

    # ---- 6. SHAP interaction values (final model; a boosted model is used if the selected one cannot provide them)
    inter_model = selected if selected in ("XGBoost", "LightGBM") else next((m for m in tree_models if m in ("XGBoost", "LightGBM")), None)
    inter_rows = []
    if inter_model:
        fm = final if inter_model == selected else M.make(inter_model, cols, P["final_params"][inter_model]).fit(X, y)
        iv = np.abs(np.asarray(shap.TreeExplainer(fm).shap_interaction_values(X))).mean(0)
        main_total = np.trace(iv)
        for i in range(len(cols)):
            for j in range(i):
                inter_rows.append({"model": inter_model, "feature_a": labels[cols[i]], "feature_b": labels[cols[j]],
                                   "mean_abs_interaction": 2 * iv[i, j]})
        it = pd.DataFrame(inter_rows).sort_values("mean_abs_interaction", ascending=False)
        it["pct_of_all_attribution"] = 100 * it["mean_abs_interaction"] / iv.sum()
        it.to_csv(data / "ml_shap_interactions.csv", index=False)
        inter_share = 100 * (iv.sum() - main_total) / iv.sum()

    # ---- 7. held-out predictions, residuals and local cases
    z = gpd.read_file(data / "deserts.gpkg", layer="hex", ignore_geometry=True).set_index("h3")
    pop_col = [c for c in z.columns if c.startswith("pop_2")][0]
    out = f[["h3", "district"]].copy()
    out["fold"], out["y"], out["pred"], out["base"] = fold, y, pred, b
    out["residual"] = y - pred
    out["zone"] = out["h3"].map(z["zone_current"])
    out["population"] = out["h3"].map(z[pop_col])
    for j, c in enumerate(cols):
        out[c] = X[:, j]
        out["shap_" + c] = sv[:, j]
    out.to_parquet(data / "ml_shap_oof.parquet", index=False)

    res = out["residual"].to_numpy()
    klang_desert = out[(out["district"] == "Klang") & out["zone"].str.startswith("desert")]
    cases = {
        "Highest predicted access": int(np.argmax(pred)),
        "Lowest predicted access": int(np.argmin(pred)),
        "Largest over-prediction": int(np.argmin(res)),
        "Largest under-prediction": int(np.argmax(res)),
        "Typical cell": int(np.argmin(np.abs(pred - np.median(pred)) + np.abs(res))),
        "Desert cell, Klang": int(klang_desert["population"].idxmax()) if len(klang_desert) else int(np.argmin(pred)),
    }
    crow = []
    for name, i in cases.items():
        for j, c in enumerate(cols):
            crow.append({"case": name, "h3": f["h3"].iloc[i], "district": f["district"].iloc[i], "actual": y[i],
                         "predicted": pred[i], "base": b[i], "population": out["population"].iloc[i],
                         "feature": c, "label": labels[c], "value": X[i, j], "shap": sv[i, j]})
    pd.DataFrame(crow).to_csv(data / "ml_local_cases.csv", index=False)

    # ---- 8. error analysis
    w = out["population"].to_numpy()
    grp = lambda key: out.groupby(key).apply(lambda g: pd.Series({
        "cells": len(g), "mean_residual": g["residual"].mean(),
        "pop_weighted_residual": np.average(g["residual"], weights=g["population"]),
        "rmse": (g["residual"] ** 2).mean() ** 0.5,
        "share_below_prediction_pct": 100 * (g["residual"] < 0).mean()}), include_groups=False)
    resid = pd.concat([grp("district").assign(group="district"), grp("zone").assign(group="zone")]).reset_index(names="level")
    resid.to_csv(data / "ml_residuals.csv", index=False)
    from esda.moran import Moran
    from libpysal.weights import W
    cells = set(f["h3"])
    wt = W({c: [n_ for n_ in h3.grid_ring(c, 1) if n_ in cells] for c in f["h3"]}, silence_warnings=True)
    wt.transform = "r"
    np.random.seed(SEED)
    mi = Moran(res, wt, permutations=999)

    summary = {"explained_model": selected, "additivity_max_abs_error": add_err,
               "fold_rank_stability_mean_spearman": float(np.mean(pair)),
               "fold_rank_stability_min_spearman": float(np.min(pair)),
               "residual_moran_i": float(mi.I), "residual_moran_p": float(mi.p_sim),
               "interaction_model": inter_model, "interaction_share_pct": float(inter_share) if inter_model else None,
               "top_features": imp["label"].head(5).tolist()}
    (data / "ml_xai_summary.json").write_text(json.dumps(summary, indent=2))

    show = ["label", "mean_abs_shap", "lo", "hi", "share_pct", "direction_spearman", "rank", "rank_lo", "rank_hi",
            "fold_rank_min", "fold_rank_max", "perm_rmse_increase"]
    print(f"\nGlobal importance, held-out SHAP ({selected}); intervals from {a.boot} block-bootstrap resamples")
    print(imp[show].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print(f"\nAdditivity check, max |base + sum(SHAP) - prediction|: {add_err:.2e}")
    print(f"Fold stability of the ranking: mean pairwise Spearman {np.mean(pair):.3f} (min {np.min(pair):.3f})")
    print("\nAgreement between importance rankings (Spearman)")
    print(agree.round(2).to_string())
    if inter_model:
        print(f"\nInteractions ({inter_model}): {inter_share:.1f}% of total attribution; leading pairs")
        print(it.head(6)[["feature_a", "feature_b", "mean_abs_interaction", "pct_of_all_attribution"]].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print("\nHeld-out residuals (actual minus predicted, log scale)")
    print(resid.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print(f"Moran's I of held-out residuals: {mi.I:.3f} (pseudo p = {mi.p_sim:.3f})")
    print("\nLocal cases")
    lc = pd.DataFrame(crow).drop_duplicates("case")[["case", "district", "actual", "predicted", "base", "population"]]
    print(lc.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))


if __name__ == "__main__":
    main()
