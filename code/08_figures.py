"""Stage 9. Publication figures (figure-studio 'studio' theme, 600 dpi, png/tiff/pdf/svg).

Reads saved results only; nothing is re-estimated here.

  Fig01  Study area: population, charger sites, site types, districts, national fleet
  Fig02  Research framework (illustrated workflow)
  Fig03  High-rise housing measure and its census calibration
  Fig04  AC and DC accessibility: maps and residents by access class
  Fig05  Equity: Lorenz curves, districts, housing type, residents without access
  Fig06  Home charging desert zones and the flow of residents between scenarios
  Fig07  High-rise residents with low access, by district and scenario
  Fig08  Model benchmark
  Fig09  SHAP global importance, agreement and fold stability
  Fig10  SHAP dependence and accumulated local effects
  Fig11  What limits access: limiting factors, zones, interactions, local cases
  Fig12  Sensitivity analysis

Run from the project root:  python -I code/08_figures.py [--only fig03 fig11] [--preview]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

import fstudio as F
import plots as P
import plots_extra as PX

F.use_theme("studio")
mpl.rcParams.update({"font.weight": "bold"})

SHORT = {"W.P. Kuala Lumpur": "Kuala Lumpur", "W.P. Putrajaya": "Putrajaya"}
ORDER = ["W.P. Kuala Lumpur", "Sepang", "W.P. Putrajaya", "Petaling", "Ulu Langat", "Klang", "Gombak"]
ZONES = ["desert (high-rise, low access)", "high-rise, served", "landed, low access", "landed, served"]
ZONE_LABEL = ["High-rise, low access (desert)", "High-rise, served", "Landed, low access", "Landed, served"]
ZONE_COL = [F.G1, F.G0, F.tint(F.G1, 0.62), F.tint(F.G0, 0.72)]
KLCC, KLIA = (101.7117, 3.1579), (101.7099, 2.7456)
HALO = [pe.withStroke(linewidth=1.8, foreground=F.BG)]


# ================================================================ helpers
def short(d):
    return SHORT.get(d, d)


def us(t):
    return t.replace("centre", "center")


def wquantile(x, w, q):
    o = np.argsort(x)
    return float(np.interp(q, np.cumsum(w[o]) / w.sum(), x[o]))


def lorenz(x, w):
    o = np.argsort(x)
    cw = np.r_[0, np.cumsum(w[o]) / w.sum()]
    cx = np.r_[0, np.cumsum(x[o] * w[o]) / (x * w).sum()]
    gini = 1 - np.sum(np.diff(cw) * (cx[1:] + cx[:-1]))
    return cw, cx, gini


def ramp(n, lo=0.18):
    return [mpl.colors.to_hex(F.SEQ(v)) for v in np.linspace(lo, 1.0, n)]


def empty_colour():
    return F.tint(F.INK, 0.94)


def class_index(values, breaks, zero_class=False):
    """Class per value: breaks are upper bounds; with zero_class, exact zeros form class 0."""
    v = np.asarray(values, float)
    cls = np.digitize(v, breaks, right=True)
    return np.where(v == 0, 0, cls + 1) if zero_class else cls


def patches(colours, labels):
    return [Patch(facecolor=c, edgecolor=F.RULE, linewidth=0.4, label=l) for c, l in zip(colours, labels)]


def below_legend(ax, handles, ncol, title=None, y=0.0, fs=7):
    lg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=fs,
                   title=title, title_fontsize=fs + 0.4, columnspacing=1.0, handlelength=1.1, handleheight=0.9)
    if title:
        lg.get_title().set_fontweight("bold")
    return lg


class Data:
    def __init__(self, d):
        self.dir = d
        self.districts = gpd.read_file(d / "study_area.gpkg", layer="districts")
        allc = gpd.read_file(d / "accessibility.gpkg", layer="hex")
        self.pop_col = [c for c in allc.columns if c.startswith("pop_2")][0]
        self.study = allc[allc["in_study_area"]]
        self.empty = self.study[self.study[self.pop_col] <= 0]
        self.cells = gpd.read_file(d / "deserts.gpkg", layer="hex")          # populated study cells
        self.pop = self.cells[self.pop_col].to_numpy()
        self.supply = gpd.read_file(d / "chargers.gpkg", layer="supply")
        pts = gpd.GeoSeries.from_xy([KLCC[0], KLIA[0]], [KLCC[1], KLIA[1]], crs=4326).to_crs(self.districts.crs)
        self.klcc, self.klia = pts.iloc[0], pts.iloc[1]
        self._roads = None

    @property
    def roads(self):
        """Expressway segments: network edges whose two ends touch no ordinary street."""
        if self._roads is None:
            n = pd.read_parquet(self.dir / "network_nodes.parquet").set_index("osmid")
            e = pd.read_parquet(self.dir / "network_edges.parquet")
            fast = ~n["local"]
            m = fast.reindex(e["u"]).to_numpy() & fast.reindex(e["v"]).to_numpy()
            a = n.loc[e.loc[m, "u"], ["x", "y"]].to_numpy()
            b = n.loc[e.loc[m, "v"], ["x", "y"]].to_numpy()
            import shapely
            mid = (a + b) / 2
            keep = shapely.contains_xy(self.districts.union_all(), mid[:, 0], mid[:, 1])
            self._roads = np.stack([a[keep], b[keep]], axis=1)
        return self._roads


def map_frame(ax, D, labels=True, scale=True, roads=True, marks=(), label_size=6.6):
    if roads:
        ax.add_collection(LineCollection(D.roads, colors=F.INK2, linewidths=0.32, alpha=0.55, zorder=4))
    D.districts.boundary.plot(ax=ax, color=F.INK, linewidth=0.55, zorder=5)
    x0, y0, x1, y1 = D.districts.total_bounds
    pad = 0.02 * (x1 - x0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if labels:
        for _, r in D.districts.iterrows():
            p = r.geometry.representative_point()
            ax.text(p.x, p.y, short(r["district"]), fontsize=label_size, ha="center", va="center", color=F.INK,
                    path_effects=HALO, zorder=7)
    if "airport" in marks:
        ax.scatter([D.klia.x], [D.klia.y], marker="^", s=20, facecolor=F.BG, edgecolor=F.INK, linewidth=0.9, zorder=8)
        ax.text(D.klia.x + 1800, D.klia.y, "Airport", fontsize=6.2, ha="left", va="center", color=F.INK,
                path_effects=HALO, zorder=8)
    if scale:
        sx, sy = x0 + 0.03 * (x1 - x0), y0 + 0.035 * (y1 - y0)
        ax.plot([sx, sx + 20_000], [sy, sy], color=F.INK, lw=1.6, solid_capstyle="butt", zorder=8)
        ax.text(sx + 10_000, sy + 1_500, "20 km", fontsize=6.6, ha="center", va="bottom", color=F.INK,
                path_effects=HALO, zorder=8)
        ax.annotate("N", xy=(x1 - 0.04 * (x1 - x0), y1 - 0.02 * (y1 - y0)),
                    xytext=(x1 - 0.04 * (x1 - x0), y1 - 0.13 * (y1 - y0)), ha="center", va="center", fontsize=7.5,
                    color=F.INK, arrowprops=dict(arrowstyle="-|>", color=F.INK, lw=0.9), zorder=8)


def cell_map(ax, D, colours, empty=True, raster=False):
    if empty and len(D.empty):
        D.empty.plot(ax=ax, color=empty_colour(), edgecolor="face", linewidth=0.1, zorder=1, rasterized=raster)
    D.cells.plot(ax=ax, color=list(colours), edgecolor="face", linewidth=0.1, zorder=2, rasterized=raster)


def stacked_share(ax, D, idx, colours, order=ORDER, annotate_first=True):
    """Share of each district's residents in every class, as full-width stacked bars."""
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for k, colour in enumerate(colours):
        share = np.array([D.pop[(D.cells["district"] == d).to_numpy() & (idx == k)].sum()
                          / D.pop[(D.cells["district"] == d).to_numpy()].sum() for d in order])
        ax.barh(y, share, left=left, height=0.68, color=colour, edgecolor=F.BG, linewidth=0.4, zorder=2)
        if annotate_first and k == 0:
            for yi, s in zip(y, share):
                if s >= 0.06:
                    ax.text(s / 2, yi, f"{100 * s:.0f}%", ha="center", va="center", fontsize=6.8, color=F.text_on(colour))
        left += share
    ax.set_yticks(y, [short(d) for d in order], fontsize=7.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(order) - 0.4)
    F.pct_axis(ax, "x")
    F.clean_left(ax)


# ================================================================ Fig 1
def fig_study_area(D, out):
    fig = F.new_figure(180, 182)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.975), hspace=0.09)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1])
    top = gs[0].subgridspec(1, 2)
    bot = gs[1].subgridspec(1, 3, width_ratios=[1.18, 1.02, 0.9])
    c = D.cells

    ax = fig.add_subplot(top[0, 0])
    blues = [F.tint(F.G0, f) for f in (0.86, 0.66, 0.44, 0.22, 0.0)]
    cell_map(ax, D, np.array(blues, dtype=object)[class_index(c["pop_density_km2"], [500, 2000, 5000, 10000])])
    map_frame(ax, D)
    below_legend(ax, patches([empty_colour()] + blues, ["Unpopulated", "< 500", "500 to 2,000", "2,000 to 5,000",
                                                         "5,000 to 10,000", "> 10,000"]) +
                 [Line2D([], [], color=F.INK2, lw=0.8, alpha=0.7, label="Expressway")], 4, "Residents per km$^2$", fs=6.6)
    F.panel(fig, ax, "a", "Population density")

    ax = fig.add_subplot(top[0, 1])
    s = D.supply[D.supply["in_study_area"]]
    D.study.plot(ax=ax, color=empty_colour(), edgecolor="face", linewidth=0.1, zorder=1)
    pr, ex = s[s["source"] == "mevnet_proposed"], s[s["source"] != "mevnet_proposed"]
    size = lambda g: 2.5 + 2.2 * np.sqrt(g["ac"] + g["dc"])
    pr.plot(ax=ax, color=F.MUTED, markersize=1.8, linewidth=0, alpha=0.7, zorder=2)
    ac_only, with_dc = ex[ex["dc"] == 0], ex[ex["dc"] > 0]
    ac_only.plot(ax=ax, color=F.G0, markersize=size(ac_only), edgecolor=F.BG, linewidth=0.25, alpha=0.9, zorder=3)
    with_dc.plot(ax=ax, color=F.G1, markersize=size(with_dc), edgecolor=F.BG, linewidth=0.25, alpha=0.9, zorder=4)
    map_frame(ax, D, labels=False, roads=False)
    dot = lambda col, ms, lab: Line2D([], [], marker="o", ls="", color=col, mec=F.BG, mew=0.3, ms=ms, label=lab)
    below_legend(ax, [dot(F.G0, 4.2, f"Existing, AC only ({len(ac_only):,})"),
                      dot(F.G1, 4.2, f"Existing, with DC ({len(with_dc):,})"),
                      dot(F.MUTED, 2.6, f"Proposed site ({len(pr):,})"),
                      dot(F.INK2, 6.0, "Symbol area: chargers")], 2, "Public charger sites", fs=6.6)
    F.panel(fig, ax, "b", "Charger sites")

    # (c) what kind of place hosts the chargers
    ax = fig.add_subplot(bot[0, 0])
    m = gpd.read_file(D.dir / "chargers.gpkg", layer="mevnet", ignore_geometry=True)
    m = m[m["in_study_area"] & (m["n_existing"] > 0)].copy()
    m["category"] = m["category"].fillna("Not stated")
    t = m.groupby("category").agg(sites=("mevnet_id", "size"), ac=("ac", "sum"), dc=("dc", "sum"))
    t["all"] = t["ac"] + t["dc"]
    t = t.sort_values("all", ascending=False)
    head, tail = t.head(7), t.iloc[7:]
    t = pd.concat([head, pd.DataFrame({"sites": [tail["sites"].sum()], "ac": [tail["ac"].sum()], "dc": [tail["dc"].sum()],
                                       "all": [tail["all"].sum()]}, index=["Other types"])])
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["ac"], height=0.66, color=F.G0, zorder=2, label="AC")
    ax.barh(y, t["dc"], left=t["ac"], height=0.66, color=F.G1, zorder=2, label="DC")
    for yi, (tot, n_) in zip(y, zip(t["all"], t["sites"])):
        ax.text(tot + 12, yi, f"{int(n_)} sites", va="center", ha="left", fontsize=6.6)
    nice = lambda k: k if k in ("F&B",) else k.replace(" & ", " and ").capitalize()
    ax.set_yticks(y, [nice(k) for k in t.index], fontsize=7.6)
    ax.set_xlim(0, t["all"].max() * 1.34)
    ax.set_xlabel("Existing chargers")
    F.clean_left(ax)
    F.ygrid(ax, "x")
    ax.legend(loc="lower right", fontsize=7.2)
    F.panel(fig, ax, "c", "Host site type")

    # (d) chargers and residents by district
    ax = fig.add_subplot(bot[0, 1])
    g = ex.groupby("district")[["ac", "dc"]].sum().reindex(ORDER)
    popd = pd.Series(D.pop).groupby(c["district"].to_numpy()).sum().reindex(ORDER)
    y = np.arange(len(g))[::-1]
    ax.barh(y, g["ac"], height=0.66, color=F.G0, zorder=2)
    ax.barh(y, g["dc"], left=g["ac"], height=0.66, color=F.G1, zorder=2)
    for yi, d in zip(y, ORDER):
        tot = g.loc[d].sum()
        ax.text(tot + 18, yi, f"{1e4 * tot / popd[d]:.1f}", va="center", ha="left", fontsize=6.8)
    ax.set_yticks(y, [short(d) for d in ORDER], fontsize=7.6)
    ax.set_xlim(0, g.sum(axis=1).max() * 1.2)
    ax.set_xlabel("Existing chargers\n(label: per 10,000 residents)")
    F.clean_left(ax)
    F.ygrid(ax, "x")
    F.panel(fig, ax, "d", "Districts")

    # (e) national fleet growth
    ax = fig.add_subplot(bot[0, 2])
    ev = pd.read_csv(D.dir / "ev_registrations.csv")
    ev = ev[ev["year"] >= 2022]
    partial = ev["last_record"].str[5:] != "12-31"
    bars = ax.bar(ev["year"].astype(str), ev["electric"] / 1000, width=0.7, color=np.where(partial, F.tint(F.G0, 0.45), F.G0), zorder=2)
    for b_, sh in zip(bars, ev["electric_share_pct"]):
        ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 1.2, f"{sh:.1f}%", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(range(len(ev)), [(str(y_) + ("*" if p_ else "")) for y_, p_ in zip(ev["year"], partial)], fontsize=7.2)
    ax.set_ylim(0, ev["electric"].max() / 1000 * 1.2)
    ax.set_ylabel("Electric cars registered\n(thousand)", fontsize=8.4)
    ax.set_xlabel("Year (* to October)\nlabel: share of new cars", fontsize=8)
    F.ygrid(ax)
    F.panel(fig, ax, "e", "National fleet")
    F.save(fig, out / "Fig01_study_area")


# ================================================================ Fig 2
def fig_framework(D, out):
    """Illustrated workflow. Coordinates are millimetres on a 180 x 152 mm canvas."""
    W, H = 180.0, 152.0
    fig = plt.figure(figsize=(F.mm(W), F.mm(H)))
    fig._panels = []
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W)
    bg.set_ylim(0, H)
    bg.set_axis_off()
    c = D.cells
    stage_col = {"data": F.INK2, "proc": F.G0, "scen": F.S4[2], "ana": F.G1, "sens": F.S4[3]}

    def card(x, y, w, h, title, colour, head=5.2):
        bg.add_patch(FancyBboxPatch((x + 0.5, y - 0.5), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=F.INK, ec="none",
                                    alpha=0.10, zorder=1))
        body = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=F.BG, ec=colour, lw=0.9, zorder=2)
        bg.add_patch(body)
        band = Rectangle((x, y + h - head), w, head, fc=colour, ec="none", zorder=2.1)
        bg.add_patch(band)
        band.set_clip_path(body)
        bg.text(x + w / 2, y + h - head / 2 - 0.1, title, ha="center", va="center", fontsize=7.2, fontweight="bold",
                color="#FFFFFF", zorder=3)

    def note(x, y, text, size=6.3, **kw):
        bg.text(x, y, text, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), fontsize=size, fontweight="normal",
                color=F.INK, linespacing=1.25, zorder=3, **kw)

    def arrow(x0, y0, x1, y1, rad=0.0, colour=None):
        bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=1.0, color=colour or F.INK2,
                                     connectionstyle=f"arc3,rad={rad}", zorder=1.5))

    def stage(y0, y1, number, text, colour):
        bg.add_patch(Circle((3.6, y1 - 2.6), 2.4, fc=colour, ec="none", zorder=3))
        bg.text(3.6, y1 - 2.7, str(number), ha="center", va="center", fontsize=7.4, fontweight="bold", color="#FFFFFF", zorder=4)
        bg.text(3.6, (y0 + y1) / 2 - 2.6, text, ha="center", va="center", rotation=90, fontsize=7.2, fontweight="bold",
                color=colour, zorder=3)

    def thumb(x, y, w, h):
        ax = fig.add_axes([x / W, y / H, w / W, h / H])
        ax.set_axis_off()
        return ax

    def mini_map(ax, colours, pts=None):
        if len(D.empty):
            D.empty.plot(ax=ax, color=empty_colour(), linewidth=0, rasterized=True)
        if colours is not None:
            c.plot(ax=ax, color=list(colours), linewidth=0, rasterized=True)
        D.districts.boundary.plot(ax=ax, color=F.INK, linewidth=0.3)
        ax.set_aspect("equal")
        ax.set_axis_off()

    x5 = [9 + i * 34.2 for i in range(5)]
    w5 = 31.2
    # ---- 1 data
    stage(134, 148, 1, "Data", stage_col["data"])
    data = [("Charger registers", "MEVnet register\nOpen Charge Map"), ("Population", "WorldPop 100 m\nDOSM district totals"),
            ("Road network", "OpenStreetMap\nextract, Nov 2026"), ("Housing", "GHSL height, volume\nCensus 2020"),
            ("Land use", "OpenStreetMap\npoints of interest")]
    for x, (t, b_) in zip(x5, data):
        card(x, 134, w5, 14, t, stage_col["data"], head=4.8)
        note(x + w5 / 2, 138.4, b_)
        arrow(x + w5 / 2, 134, x + w5 / 2, 128.6)

    # ---- 2 processing, with miniatures of the derived layers
    stage(93, 128, 2, "Processing", stage_col["proc"])
    proc = [("Supply sites", "806 existing sites\n5,487 proposed chargers"), ("Hexagon grid", "2,985 populated cells\n8.65 million residents"),
            ("Road distances", "cell to site,\none-way streets kept"), ("High-rise share", "per cell, calibrated\nto each district"),
            ("Model features", "land use within 5 km,\ndistances, density")]
    for x, (t, b_) in zip(x5, proc):
        card(x, 93, w5, 35, t, stage_col["proc"])
        note(x + w5 / 2, 97.6, b_)
        arrow(x + w5 / 2, 93, x + w5 / 2, 87.6)
    s = D.supply[D.supply["in_study_area"]]
    ax = thumb(x5[0] + 1.5, 102, w5 - 3, 20)
    mini_map(ax, None)
    s[s["source"] == "mevnet_proposed"].plot(ax=ax, color=F.MUTED, markersize=0.5, linewidth=0, rasterized=True)
    s[s["source"] != "mevnet_proposed"].plot(ax=ax, color=F.G1, markersize=1.6, linewidth=0, rasterized=True)
    blues = np.array([F.tint(F.G0, f) for f in (0.86, 0.66, 0.44, 0.22, 0.0)], dtype=object)
    mini_map(thumb(x5[1] + 1.5, 102, w5 - 3, 20), blues[class_index(c["pop_density_km2"], [500, 2000, 5000, 10000])])
    ax = thumb(x5[2] + 1.5, 102, w5 - 3, 20)
    mini_map(ax, None)
    ax.add_collection(LineCollection(D.roads, colors=F.G0, linewidths=0.35, rasterized=True))
    reds4 = np.array([F.tint(F.G0, 0.78)] + ramp(4, lo=0.22), dtype=object)
    mini_map(thumb(x5[3] + 1.5, 102, w5 - 3, 20), reds4[class_index(c["hr_share"].fillna(0), [0.25, 0.5, 0.75], zero_class=True)])
    feat = pd.read_parquet(D.dir / "features.parquet").set_index("h3")["dist_mall_km"].reindex(c["h3"]).to_numpy()
    greens = np.array([F.tint(F.S4[3], f) for f in (0.0, 0.3, 0.55, 0.75, 0.9)], dtype=object)
    mini_map(thumb(x5[4] + 1.5, 102, w5 - 3, 20), greens[class_index(feat, [1, 2.5, 5, 10])])

    # ---- 3 scenarios
    stage(77, 87, 3, "", stage_col["scen"])
    bg.add_patch(FancyBboxPatch((9, 79), 168, 8, boxstyle="round,pad=0,rounding_size=1.4", fc=F.tint(stage_col["scen"], 0.86),
                                ec=stage_col["scen"], lw=0.9, zorder=2))
    bg.text(12, 83, "Scenarios", ha="left", va="center", fontsize=7.4, fontweight="bold", color=F.INK, zorder=3)
    for x, t in zip((66, 110, 154), ("Current network\n1,951 AC, 630 DC", "Strata sites excluded\n1,217 AC",
                                      "With planned chargers\n6,099 AC")):
        bg.add_patch(FancyBboxPatch((x - 19, 80), 38, 6, boxstyle="round,pad=0,rounding_size=1.2", fc=F.BG, ec=stage_col["scen"],
                                    lw=0.7, zorder=2.5))
        note(x, 83, t, size=6.2)

    # ---- 4 analysis, with miniatures of the results
    stage(26, 73, 4, "Analysis", stage_col["ana"])
    x4 = [9 + i * 42.75 for i in range(4)]
    w4 = 39.75
    ana = [("Accessibility (RQ1)", "Gaussian two-step floating\ncatchment, AC 5 km, DC 10 km"),
           ("Equity (RQ2)", "Lorenz curves, Gini,\ndistricts, housing type"),
           ("Charging deserts (RQ3)", "high-rise and low access,\nbivariate local Moran"),
           ("Explanation (RQ4)", "nine models, nested spatial\ncross-validation, SHAP")]
    for i, (x, (t, b_)) in enumerate(zip(x4, ana)):
        card(x, 26, w4, 47, t, stage_col["ana"])
        note(x + w4 / 2, 31.0, b_)
        arrow(x + w4 / 2, 79, x + w4 / 2, 73.6)
        if i < 3:
            arrow(x + w4 + 0.2, 49, x + w4 + 2.8, 49, colour=stage_col["ana"])
    zero, reds = F.tint(F.G0, 0.35), ramp(5)
    med = wquantile(c["ac_merged"].to_numpy(), D.pop, 0.5)
    acc_col = np.array([zero] + reds, dtype=object)[class_index(c["ac_merged"], [0.5, med, 3, 6], zero_class=True)]
    mini_map(thumb(x4[0] + 2, 36, w4 - 4, 30), acc_col)
    ax = thumb(x4[1] + 6.5, 39, w4 - 11, 26)
    ax.set_axis_on()
    ax.plot([0, 1], [0, 1], color=F.RULE, lw=0.7, ls=(0, (3, 2)))
    for col_, colour in (("ac_merged", F.S4[0]), ("ac_planned", F.S4[2]), ("dc_merged", F.S4[3])):
        cw, cx, _ = lorenz(c[col_].to_numpy(), D.pop)
        ax.plot(cw, cx, color=colour, lw=1.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Residents", fontsize=6, labelpad=1.5, fontweight="normal")
    ax.set_ylabel("Access", fontsize=6, labelpad=1.5, fontweight="normal")
    ax.set_facecolor(F.BG)
    idx = c["zone_current"].map({z: i for i, z in enumerate(ZONES)}).to_numpy()
    mini_map(thumb(x4[2] + 2, 36, w4 - 4, 30), np.array(ZONE_COL, dtype=object)[idx])
    imp = pd.read_csv(D.dir / "ml_shap_importance.csv").head(6)
    ax = thumb(x4[3] + 16.5, 37.5, w4 - 19, 28)
    yy = np.arange(len(imp))[::-1]
    ax.barh(yy, imp["share_pct"], height=0.66, color=F.G1)
    lab = {"Distance to mall": "Mall distance", "Offices, 5 km": "Offices", "Hotels, 5 km": "Hotels",
           "Distance to interchange": "Interchange", "Residents within 5 km (log)": "Residents", "Distance to hospital": "Hospital"}
    for yi, l in zip(yy, imp["label"]):
        ax.text(-1.5, yi, lab.get(l, l), ha="right", va="center", fontsize=5.8, fontweight="normal", color=F.INK)
    ax.set_xlim(0, imp["share_pct"].max() * 1.05)

    # ---- 5 sensitivity and outputs
    stage(8, 20, 5, "", stage_col["sens"])
    for x in x4[:3]:
        arrow(x + w4 / 2, 26, x + w4 / 2, 20.6)
    arrow(x4[3] + w4 / 2, 26, x4[3] + w4 / 2, 20.6)
    bg.add_patch(FancyBboxPatch((9, 8), 125.25, 12, boxstyle="round,pad=0,rounding_size=1.4", fc=F.tint(stage_col["sens"], 0.86),
                                ec=stage_col["sens"], lw=0.9, zorder=2))
    bg.text(71.6, 16.4, "Sensitivity analysis", ha="center", va="center", fontsize=7.4, fontweight="bold", color=F.INK, zorder=3)
    note(71.6, 11.6, "15 specifications of distance, decay and catchment   |   simulation of unregistered chargers   |   planned AC share")
    bg.add_patch(FancyBboxPatch((137.25, 8), 39.75, 12, boxstyle="round,pad=0,rounding_size=1.4", fc=F.tint(F.INK, 0.92),
                                ec=F.INK2, lw=0.9, zorder=2))
    bg.text(157.1, 16.4, "Policy outputs", ha="center", va="center", fontsize=7.4, fontweight="bold", color=F.INK, zorder=3)
    note(157.1, 11.6, "priority clusters, monitoring\nindicators, siting criteria", size=6.2)
    F.save(fig, out / "Fig02_framework")


# ================================================================ Fig 3
def fig_highrise_measure(D, out):
    c = D.cells
    fig = F.new_figure(180, 172)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], height_ratios=[1.3, 1])
    reds = ramp(4, lo=0.22)
    none = F.tint(F.G0, 0.78)
    hr_cols = [none] + reds
    hr_idx = class_index(c["hr_share"].fillna(0), [0.25, 0.5, 0.75], zero_class=True)

    ax = fig.add_subplot(gs[0, 0])
    cell_map(ax, D, np.array(hr_cols, dtype=object)[hr_idx])
    map_frame(ax, D)
    below_legend(ax, patches(hr_cols, ["None", "< 25%", "25 to 50%", "50 to 75%", "> 75%"]), 5,
                 "Residents in high-rise housing")
    F.panel(fig, ax, "a", "High-rise share")

    ax = fig.add_subplot(gs[0, 1])
    cen = pd.read_csv(D.dir / "census_housing_2020.csv").set_index("district")["highrise_pop_share"]
    w = c["pop_worldpop_2020"].to_numpy()
    est = lambda col: c.assign(w=w).groupby("district").apply(
        lambda g: np.average(g[col].fillna(0), weights=g["w"]), include_groups=False)
    one, own = est("hr_share_single").reindex(cen.index), est("hr_share").reindex(cen.index)
    ax.plot([0, 0.85], [0, 0.85], color=F.RULE, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for d in cen.index:
        ax.plot([cen[d], cen[d]], [one[d], own[d]], color=F.RULE, lw=0.8, zorder=1)
    ax.scatter(cen, one, s=34, facecolor=F.BG, edgecolor=F.G0, linewidth=1.3, zorder=3, label="One threshold (11.75 m)")
    ax.scatter(cen, own, s=34, color=F.G1, edgecolor=F.BG, linewidth=0.8, zorder=4, label="District thresholds")
    place = {"Klang": (0.02, -0.035, "left", "own"), "Sepang": (0.02, 0.0, "left", "one"),
             "Gombak": (-0.02, 0.03, "right", "one"), "Ulu Langat": (0.02, -0.02, "left", "own"),
             "Petaling": (0.02, -0.04, "left", "one"), "W.P. Kuala Lumpur": (0.02, -0.035, "left", "own"),
             "W.P. Putrajaya": (-0.02, 0.0, "right", "one")}
    for d in cen.index:
        dx, dy, ha, ref = place[d]
        ax.text(cen[d] + dx, (own[d] if ref == "own" else one[d]) + dy, short(d), fontsize=7.2, ha=ha, va="center",
                path_effects=HALO)
    ax.set_xlim(0.1, 0.85)
    ax.set_ylim(0.1, 0.85)
    ax.set_aspect("equal")
    F.pct_axis(ax, "x")
    F.pct_axis(ax, "y")
    ax.set_xlabel("Census 2020 share of residents")
    ax.set_ylabel("Building-data estimate")
    ax.legend(loc="upper left", fontsize=7.6)
    F.panel(fig, ax, "b", "Census calibration")

    # (c) how the district share responds to the height threshold
    ax = fig.add_subplot(gs[1, 0])
    cur = pd.read_csv(D.dir / "highrise_calibration_curves.csv").set_index("threshold_m")
    thr = c.groupby("district")["threshold_m"].first()
    style = {"W.P. Putrajaya": (F.G1, 1.8), "Sepang": (F.S4[2], 1.8)}
    for d in cur.columns:
        colour, lw = style.get(d, (F.G0, 1.0))
        ax.plot(cur.index, cur[d], color=colour, lw=lw, alpha=1.0 if d in style else 0.75, zorder=3 if d in style else 2)
        ax.scatter([thr[d]], [cen[d]], s=30, color=colour, edgecolor=F.BG, linewidth=0.9, zorder=5)
    ax.axvline(11.75, color=F.INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(3.4, 0.04, "dashed line: one threshold\nfor all districts, 11.75 m", fontsize=7, ha="left", va="bottom")
    ax.set_xlim(3, 24)
    ax.set_ylim(0, 1)
    F.pct_axis(ax, "y")
    ax.set_xlabel("Height threshold (m)")
    ax.set_ylabel("High-rise share of residents")
    F.ygrid(ax)
    ax.legend(handles=[Line2D([], [], color=F.G1, lw=1.8, label="Putrajaya"), Line2D([], [], color=F.S4[2], lw=1.8, label="Sepang"),
                       Line2D([], [], color=F.G0, lw=1.0, label="Five other districts"),
                       Line2D([], [], marker="o", ls="", color=F.INK2, mec=F.BG, ms=5, label="Census share at\nthe chosen threshold")],
              loc="upper right", fontsize=7.2)
    F.panel(fig, ax, "c", "Threshold response")

    # (d) residents by high-rise class
    ax = fig.add_subplot(gs[1, 1])
    order = cen.sort_values(ascending=False).index.tolist()
    stacked_share(ax, D, hr_idx, hr_cols, order=order, annotate_first=False)
    ax.set_xlabel("Residents by high-rise share of their cell")
    F.panel(fig, ax, "d", "Residents by class")
    F.save(fig, out / "Fig03_highrise_measure")


# ================================================================ Fig 4
def fig_accessibility(D, out):
    c = D.cells
    fig = F.new_figure(180, 172)
    fig.get_layout_engine().set(rect=(0, 0.0, 1, 0.975), hspace=0.08)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.42, 1])
    zero, reds = F.tint(F.G0, 0.35), ramp(5)
    cols6 = [zero] + reds
    med_ac = wquantile(c["ac_merged"].to_numpy(), D.pop, 0.5)
    med_dc = wquantile(c["dc_merged"].to_numpy(), D.pop, 0.5)
    specs = [("ac_merged", [0.5, med_ac, 3, 6], ["None in reach", "< 0.5", f"0.5 to {med_ac:.1f}", f"{med_ac:.1f} to 3", "3 to 6",
                                                 "> 6"], "AC, 5 km by road", "AC classes"),
             ("dc_merged", [0.25, med_dc, 1, 2], ["None in reach", "< 0.25", f"0.25 to {med_dc:.1f}", f"{med_dc:.1f} to 1", "1 to 2",
                                                  "> 2"], "DC, 10 km by road", "DC classes")]
    for k, (col, br, labs, title, title2) in enumerate(specs):
        idx = class_index(c[col], br, zero_class=True)
        ax = fig.add_subplot(gs[0, k])
        cell_map(ax, D, np.array(cols6, dtype=object)[idx])
        map_frame(ax, D, marks=("airport",))
        below_legend(ax, patches(cols6, labs), 3, "Chargers per 10,000 residents")
        F.panel(fig, ax, "ab"[k], title)
        ax = fig.add_subplot(gs[1, k])
        stacked_share(ax, D, idx, cols6)
        ax.set_xlabel("Share of district residents by class")
        F.panel(fig, ax, "cd"[k], title2)
    F.save(fig, out / "Fig04_accessibility_maps")


# ================================================================ Fig 5
def fig_equity(D, out):
    c = D.cells
    pop = D.pop
    hr = c["pop_highrise"].to_numpy()
    fig = F.new_figure(180, 150)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 0.92])

    ax = fig.add_subplot(gs[0, 0])
    series = [("ac_merged", "AC, current"), ("ac_no_strata", "AC, no strata sites"),
              ("ac_planned", "AC, planned"), ("dc_merged", "DC, current")]
    ax.plot([0, 1], [0, 1], color=F.RULE, lw=0.9, ls=(0, (4, 3)))
    for i, ((col, lab), colour) in enumerate(zip(series, F.series(4))):
        cw, cx, g = lorenz(c[col].to_numpy(), pop)
        if i == 0:
            ax.fill_between(cw, cx, cw, color=colour, alpha=0.10, lw=0, zorder=1)
            half = float(np.interp(0.5, cw, cx))
            ax.plot([0.5, 0.5], [0, half], color=colour, lw=0.8, ls=(0, (2, 2)))
            ax.annotate(f"lowest half of residents:\n{100 * half:.0f}% of AC access", xy=(0.5, half), xytext=(0.30, 0.34),
                        fontsize=6.8, ha="center", arrowprops=dict(arrowstyle="-", color=F.INK2, lw=0.6))
        ax.plot(cw, cx, color=colour, lw=1.7, ls=F.line_style(i)[0], label=f"{lab} ({g:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    F.pct_axis(ax, "x")
    F.pct_axis(ax, "y")
    ax.set_xlabel("Residents, lowest access first")
    ax.set_ylabel("Share of total accessibility")
    ax.legend(loc="upper left", fontsize=7.2, title="Gini in brackets", title_fontsize=7.2)
    F.panel(fig, ax, "a", "Lorenz curves")

    ax = fig.add_subplot(gs[0, 1])
    by = pd.read_csv(D.dir / "accessibility_by_district.csv").set_index("district").sort_values("ac_merged", ascending=False)
    P.dumbbell(ax, [short(d) for d in by.index], by["ac_merged"].to_numpy(), by["ac_planned"].to_numpy(),
               names=("Current", "Planned"), ratio=True, pct=False)
    ax.set_xlim(0, 13.9)
    ax.legend(handles=ax.get_legend().legend_handles, loc="lower right", bbox_to_anchor=(0.9, 0.0), ncol=2, fontsize=7.8)
    ax.set_xlabel("AC chargers per 10,000 residents")
    F.panel(fig, ax, "b", "Districts")

    ax = fig.add_subplot(gs[1, 0])
    scen = [("ac_merged", "Current"), ("ac_no_strata", "No strata\nsites"), ("ac_planned", "Planned")]
    hi = [np.average(c[k], weights=hr) for k, _ in scen]
    la = [np.average(c[k], weights=pop - hr) for k, _ in scen]
    x = np.arange(3)
    for off, vals, colour, lab in ((-0.19, la, F.G0, "Landed residents"), (0.19, hi, F.G1, "High-rise residents")):
        ax.bar(x + off, vals, width=0.36, color=colour, label=lab)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x, [s for _, s in scen])
    ax.set_ylabel("AC chargers per 10,000")
    ax.set_ylim(0, max(hi) * 1.16)
    F.ygrid(ax)
    ax.legend(loc="upper left", fontsize=7.6)
    F.panel(fig, ax, "c", "Housing type")

    ax = fig.add_subplot(gs[1, 1])
    z = c.assign(p=pop)
    share = lambda col: z.groupby("district").apply(lambda g: g.loc[g[col] == 0, "p"].sum() / g["p"].sum(), include_groups=False)
    cur, pla = share("ac_merged"), share("ac_planned")
    o = cur.sort_values(ascending=False).index
    P.dumbbell(ax, [short(d) for d in o], cur[o].to_numpy(), pla[o].to_numpy(), names=("Current", "Planned"), ratio=False, pct=True)
    ax.set_xlabel("Residents with no AC charger within 5 km")
    F.panel(fig, ax, "d", "No access")
    F.save(fig, out / "Fig05_equity")


# ================================================================ Fig 6
def alluvial_weighted(ax, stages, weights, names, order, colours, labels, gap=0.022, width=0.05):
    """Flows of residents between zones across scenarios; ribbon colour follows the origin zone."""
    Wt = weights.sum()
    k_ = len(order)
    xs = np.linspace(0, 1, len(stages))
    pos = []
    for s in stages:
        y, d = 0.0, {}
        for z in order:
            h = weights[s == z].sum() / Wt * (1 - gap * (k_ - 1))
            d[z] = [y, y + h]
            y += h + gap
        pos.append(d)
    for k in range(len(stages) - 1):
        off_a = {z: pos[k][z][0] for z in order}
        off_b = {z: pos[k + 1][z][0] for z in order}
        for za in order:
            for zb in order:
                m = (stages[k] == za) & (stages[k + 1] == zb)
                if not m.any():
                    continue
                h = weights[m].sum() / Wt * (1 - gap * (k_ - 1))
                P._ribbon(ax, xs[k] + width / 2, xs[k + 1] - width / 2, off_a[za], off_a[za] + h, off_b[zb], off_b[zb] + h,
                          colours[za], 0.5)
                off_a[za] += h
                off_b[zb] += h
    for k, (x, d) in enumerate(zip(xs, pos)):
        for z, (y0, y1) in d.items():
            ax.add_patch(Rectangle((x - width / 2, y0), width, y1 - y0, fc=colours[z], ec=F.BG, lw=0.6, zorder=3))
            val = weights[stages[k] == z].sum() / 1e6
            if k == 0:
                ax.text(x - width * 0.75, (y0 + y1) / 2, f"{labels[z]}\n{val:.2f} million", ha="right", va="center", fontsize=7)
            else:
                ax.text(x + width * 0.75, (y0 + y1) / 2, f"{val:.2f} million", ha="left", va="center", fontsize=7,
                        bbox=dict(fc=F.BG, ec="none", pad=0.5, alpha=0.8) if k < len(xs) - 1 else None, zorder=4)
        ax.text(x, -0.045, names[k], ha="center", va="bottom", fontsize=8.4)
    ax.set_xlim(-0.33, 1.2)
    ax.set_ylim(1.02, -0.11)
    ax.axis("off")


def fig_deserts(D, out):
    fig = F.new_figure(180, 186)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.98))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1])
    c = D.cells
    for k, (key, letter, title) in enumerate((("current", "a", "Current network"), ("planned", "b", "With planned chargers"))):
        a = fig.add_subplot(gs[0, k])
        idx = c["zone_" + key].map({z: i for i, z in enumerate(ZONES)}).to_numpy()
        cell_map(a, D, np.array(ZONE_COL, dtype=object)[idx])
        hot = c[c["lisa_" + key] == "high-rise / low access"]
        if len(hot):
            gpd.GeoSeries([hot.union_all()], crs=c.crs).boundary.plot(ax=a, color=F.INK, linewidth=0.9, zorder=6)
        map_frame(a, D, roads=False)
        F.panel(fig, a, letter, title)
        if k == 0:
            below_legend(a, patches(ZONE_COL, ZONE_LABEL), 2, fs=7.2)
        else:
            below_legend(a, [Patch(facecolor="none", edgecolor=F.INK, linewidth=0.9, label="Significant high-rise,\nlow-access cluster")], 1, fs=7.2)
    ax = fig.add_subplot(gs[1, :])
    stages = [c["zone_without_strata"].to_numpy(), c["zone_current"].to_numpy(), c["zone_planned"].to_numpy()]
    alluvial_weighted(ax, stages, D.pop, ["Strata sites excluded", "Current network", "With planned chargers"], ZONES,
                      dict(zip(ZONES, ZONE_COL)), dict(zip(ZONES, ["High-rise, low access", "High-rise, served", "Landed, low access",
                                                                   "Landed, served"])))
    F.panel(fig, ax, "c", "Residents moving between zones")
    F.save(fig, out / "Fig06_desert_zones")


# ================================================================ Fig 7
def fig_highrise_access(D, out):
    t = pd.read_csv(D.dir / "deserts_by_district.csv")
    t = t[t["district"] != "STUDY AREA"]
    cnt = t.pivot(index="district", columns="scenario", values="highrise_residents_low_access") / 1000
    pct = t.pivot(index="district", columns="scenario", values="pct_highrise_residents_low_access")
    o = cnt["current"].sort_values().index
    fig = F.new_figure(180, 96)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])

    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(o))
    scen = [("without strata", "Strata sites not counted", F.S4[2]), ("current", "Current network", F.S4[0]),
            ("planned", "With planned chargers", F.S4[3])]
    for k, (key, lab, colour) in enumerate(scen):
        v = cnt.loc[o, key].to_numpy()
        ax.barh(y + (1 - k) * 0.27, v, height=0.25, color=colour, label=lab)
        for yi, vi in zip(y + (1 - k) * 0.27, v):
            ax.text(vi + 8, yi, f"{vi:,.0f}", va="center", ha="left", fontsize=6.8)
    ax.set_yticks(y, [short(d) for d in o])
    ax.set_xlim(0, cnt.to_numpy().max() * 1.14)
    ax.set_xlabel("High-rise residents with low AC access (thousand)")
    F.clean_left(ax)
    F.ygrid(ax, "x")
    ax.legend(loc="lower right", fontsize=7.4)
    F.panel(fig, ax, "a", "Residents affected")

    ax = fig.add_subplot(gs[0, 1])
    labels = [short(d) for d in pct.index]
    key = {"Klang": F.G1, "Gombak": F.S4[2], "Kuala Lumpur": F.G0}
    PX.slope_smooth(ax, labels, pct["current"].to_numpy(), pct["planned"].to_numpy(), ("Current", "Planned"),
                    [key.get(l, F.INK2) for l in labels], fmt="{:.0f}%", lw=2.0)
    F.panel(fig, ax, "b", "Share of high-rise residents")
    F.save(fig, out / "Fig07_highrise_low_access")


# ================================================================ Fig 8
def fig_benchmark(D, out):
    b = pd.read_csv(D.dir / "ml_benchmark.csv")
    o = pd.read_parquet(D.dir / "ml_shap_oof.parquet")
    xai = json.loads((D.dir / "ml_xai_summary.json").read_text())
    main = "spatial blocks (250 km2)"
    fig = F.new_figure(180, 168)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], height_ratios=[1.12, 1])

    ax = fig.add_subplot(gs[0, 0])
    d = b[(b.stage == "default") & (b.validation == main)].set_index("model")
    t = b[b.stage == "tuned (nested)"].set_index("model")
    order = d["r2"].sort_values().index.tolist()
    rows = order + (["Selected inside each fold"] if "Selected inside each fold" in t.index else [])
    for yi, m in enumerate(rows):
        if yi % 2 == 0:
            ax.axhspan(yi - 0.5, yi + 0.5, color=F.tint(F.INK, 0.965), lw=0, zorder=0)
        if m in d.index:
            ax.hlines(yi - 0.14, d.loc[m, "r2_lo"], d.loc[m, "r2_hi"], color=F.G0, lw=1.3, zorder=2)
            ax.scatter(d.loc[m, "r2"], yi - 0.14, s=26, facecolor=F.BG, edgecolor=F.G0, linewidth=1.3, zorder=3)
        if m in t.index:
            ax.hlines(yi + 0.14, t.loc[m, "r2_lo"], t.loc[m, "r2_hi"], color=F.G1, lw=1.3, zorder=2)
            ax.scatter(t.loc[m, "r2"], yi + 0.14, s=28, color=F.G1, edgecolor=F.BG, linewidth=0.7, zorder=3)
    ax.axvline(0, color=F.INK2, lw=0.8, zorder=1)
    ax.set_yticks(range(len(rows)), [m.replace("Selected inside each fold", "Chosen inside folds") for m in rows], fontsize=7.8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Held-out $R^2$, spatial blocks")
    F.clean_left(ax)
    F.ygrid(ax, "x")
    ax.legend(handles=[Line2D([], [], marker="o", ls="-", color=F.G0, mfc=F.BG, mew=1.3, ms=5, label="Default settings"),
                       Line2D([], [], marker="o", ls="-", color=F.G1, mec=F.BG, ms=5.5, label="Tuned, nested")],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.2, columnspacing=1.2)
    F.panel(fig, ax, "a", "Model comparison")

    ax = fig.add_subplot(gs[0, 1])
    dd = b[(b.stage == "default") & (b.model != "Mean baseline")]
    pv = dd.pivot(index="model", columns="validation", values="r2").reindex([m for m in order if m != "Mean baseline"])
    schemes = [("random folds", "Random folds", F.S4[1]), ("spatial blocks (36 km2)", "Blocks, 36 km$^2$", F.S4[2]),
               (main, "Blocks, 250 km$^2$", F.S4[0])]
    y = np.arange(len(pv))
    ax.hlines(y, pv.min(axis=1), pv.max(axis=1), color=F.RULE, lw=1.4, zorder=1)
    for i, (key, lab, colour) in enumerate(schemes):
        ax.scatter(pv[key], y, s=30, color=colour, marker=F.line_style(i)[1], edgecolor=F.BG, linewidth=0.7, zorder=3, label=lab)
    for yi, m in zip(y, pv.index):
        ax.text(pv.loc[m, "random folds"] + 0.012, yi, f"{pv.loc[m, 'random folds'] / pv.loc[m, main]:.1f}x", va="center",
                ha="left", fontsize=6.8)
    ax.set_yticks(y, pv.index, fontsize=7.8)
    ax.set_ylim(-0.6, len(pv) - 0.4)
    ax.set_xlim(0.28, 0.84)
    ax.set_xlabel("Held-out $R^2$, default settings")
    F.clean_left(ax)
    F.ygrid(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7.2, columnspacing=1.0, handletextpad=0.3)
    F.panel(fig, ax, "b", "Validation scheme")

    ax = fig.add_subplot(gs[1, 0])
    lim = (0, float(max(o["y"].max(), o["pred"].max())) * 1.03)
    desert = o["zone"].str.startswith("desert").to_numpy()
    ax.scatter(o["pred"][~desert], o["y"][~desert], s=5, color=F.G0, alpha=0.28, linewidth=0, rasterized=True, zorder=2,
               label="Other cells")
    ax.scatter(o["pred"][desert], o["y"][desert], s=7, color=F.G1, alpha=0.75, linewidth=0, rasterized=True, zorder=3,
               label="Desert cells")
    ax.plot(lim, lim, color=F.INK2, lw=0.9, ls=(0, (4, 3)), zorder=4)
    sel = t.loc[xai["explained_model"]]
    ax.text(0.97, 0.05, f"{xai['explained_model']}\n$R^2$ = {sel['r2']:.2f}, RMSE = {sel['rmse']:.2f}", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=7.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Predicted, held-out (log scale)")
    ax.set_ylabel("Observed (log scale)")
    F.ygrid(ax)
    lg = ax.legend(loc="center right", fontsize=7.2, markerscale=2)
    for h_ in lg.legend_handles:
        h_.set_alpha(1)
    F.panel(fig, ax, "c", "Held-out fit")

    ax = fig.add_subplot(gs[1, 1])
    r = D.cells[["h3"]].merge(o[["h3", "residual"]], on="h3", how="left")["residual"].fillna(0).to_numpy()
    cols7 = [mpl.colors.to_hex(F.DIV(v)) for v in np.linspace(0.04, 0.96, 7)]
    cell_map(ax, D, np.array(cols7, dtype=object)[class_index(r, [-1.0, -0.4, -0.15, 0.15, 0.4, 1.0])])
    map_frame(ax, D, labels=False, scale=False, roads=False, marks=("airport",))
    lg = ax.legend(handles=patches(cols7, [F.minus("< -1.0"), F.minus("-1.0 to -0.4"), F.minus("-0.4 to -0.15"), "near 0",
                                           "0.15 to 0.4", "0.4 to 1.0", "> 1.0"]), loc="upper center",
                   bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=6.6, title="Observed minus predicted", title_fontsize=7.2,
                   columnspacing=0.8, handlelength=1.0, handleheight=0.9)
    lg.get_title().set_fontweight("bold")
    F.panel(fig, ax, "d", "Residual map")
    F.save(fig, out / "Fig08_model_benchmark")


# ================================================================ Fig 9 to 11
def _shap(D):
    o = pd.read_parquet(D.dir / "ml_shap_oof.parquet")
    imp = pd.read_csv(D.dir / "ml_shap_importance.csv")
    imp["label"] = imp["label"].map(us)
    return o, imp


TINY = {"Distance to mall": "Mall distance", "Offices, 5 km": "Offices", "Hotels, 5 km": "Hotels",
        "Distance to interchange": "Interchange", "Residents within 5 km (log)": "Residents, 5 km",
        "Distance to hospital": "Hospital", "Distance to city center": "City center", "Petrol stations, 5 km": "Petrol stations",
        "Commercial buildings, 5 km": "Commercial", "Road density, cell": "Road density",
        "Population density, cell (log)": "Density, cell", "High-rise share, cell": "High-rise share"}


def fig_shap_global(D, out):
    o, imp = _shap(D)
    feats, labs = imp["feature"].tolist(), imp["label"].tolist()
    xai = json.loads((D.dir / "ml_xai_summary.json").read_text())
    fig = F.new_figure(180, 168)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1])
    ax = fig.add_subplot(gs[0, 0])
    P.beeswarm(ax, o[["shap_" + f for f in feats]].to_numpy(), o[feats].to_numpy(), labs, order=np.arange(len(feats))[::-1])
    ax.tick_params(axis="y", labelsize=7.6)
    ax.set_xlabel("SHAP value (effect on log accessibility)")
    F.panel(fig, ax, "a", "Held-out SHAP")

    right = gs[0, 1].subgridspec(2, 1, height_ratios=[1.12, 1])
    ax = fig.add_subplot(right[0, 0])
    y = np.arange(len(feats))[::-1]
    tot = imp["mean_abs_shap"].sum()
    ax.barh(y, 100 * imp["mean_abs_shap"] / tot, height=0.62, color=F.tint(F.G0, 0.45), zorder=2, label=xai["explained_model"])
    ax.hlines(y, 100 * imp["lo"] / tot, 100 * imp["hi"] / tot, color=F.INK, lw=1.0, zorder=3)
    others = [c_ for c_ in imp.columns if c_.startswith("mean_abs_shap_")]
    for i, c_ in enumerate(others):
        ax.scatter(100 * imp[c_] / imp[c_].sum(), y, s=22, color=F.S4[1 + i % 3], marker=F.line_style(i + 1)[1], edgecolor=F.BG,
                   linewidth=0.6, zorder=4, label=c_.replace("mean_abs_shap_", ""))
    pi = imp["perm_rmse_increase"].clip(lower=0)
    ax.scatter(100 * pi / pi.sum(), y, s=26, facecolor="none", edgecolor=F.INK, marker="D", linewidth=1.0, zorder=5, label="Permutation")
    ax.set_yticks(y, [TINY.get(l, l) for l in labs], fontsize=7)
    ax.set_ylim(-0.6, len(y) - 0.4)
    ax.set_xlabel("Share of total importance (%)")
    F.clean_left(ax)
    F.ygrid(ax, "x")
    ax.legend(loc="lower right", fontsize=7)
    F.panel(fig, ax, "b", "Agreement across methods")

    # (c) is the ranking the same in every spatial fold?
    ax = fig.add_subplot(right[1, 0])
    fo = pd.read_csv(D.dir / "ml_shap_folds.csv").set_index("fold")
    ranks = (-fo).rank(axis=1, method="first").astype(int)
    keep = feats[:7]
    colours = list(F.S4) + [F.INK2] * 3
    PX.bump_smooth(ax, ranks[keep].to_numpy().T, [TINY.get(l, l).replace(", 5 km", "") for l in labs[:7]],
                   [str(i + 1) for i in fo.index], colours, lw=2.0)
    ax.set_xlabel("Spatial fold")
    ax.set_ylim(ranks[keep].to_numpy().max() + 0.6, 0.4)
    ax.set_yticks(range(1, int(ranks[keep].to_numpy().max()) + 1))
    ax.set_xlim(-0.3, len(fo) - 1 + 2.3)
    ax.set_ylabel("Importance rank")
    F.panel(fig, ax, "c", "Rank by spatial fold")
    F.save(fig, out / "Fig09_shap_global")


def fig_shap_effects(D, out):
    o, imp = _shap(D)
    ale = pd.read_csv(D.dir / "ml_ale.csv")
    ale["label"] = ale["label"].map(us)
    top = ale["feature"].drop_duplicates().tolist()[:6]
    desert = o["zone"].str.startswith("desert").to_numpy()
    unit = {"dist_mall_km": " km", "dist_interchange_km": " km", "dist_hospital_km": " km"}
    fig = F.new_figure(180, 132)
    axes = fig.subplots(2, 3, sharey=True)
    for k, (ax, f) in enumerate(zip(axes.ravel(), top)):
        a = ale[ale["feature"] == f].reset_index(drop=True)
        x = o[f].to_numpy()
        hi = np.quantile(x, 0.99)
        ax.scatter(x[~desert], o["shap_" + f][~desert], s=4, color=F.G0, alpha=0.20, linewidth=0, rasterized=True, zorder=2,
                   label="Other cells (held-out SHAP)")
        ax.scatter(x[desert], o["shap_" + f][desert], s=6, color=F.G1, alpha=0.75, linewidth=0, rasterized=True, zorder=3,
                   label="Desert cells (held-out SHAP)")
        ax.fill_between(a["x"], a["lo"], a["hi"], color=F.INK, alpha=0.14, lw=0, zorder=4)
        ax.plot(a["x"], a["ale"], color=F.INK, lw=1.6, zorder=5, label="Accumulated local effect")
        ax.axhline(0, color=F.INK2, lw=0.7, zorder=1)
        cross = next((a["x"][i - 1] + (a["x"][i] - a["x"][i - 1]) * a["ale"][i - 1] / (a["ale"][i - 1] - a["ale"][i])
                      for i in range(1, len(a)) if a["ale"][i - 1] * a["ale"][i] < 0), None)
        if cross is not None and cross < hi:
            ax.axvline(cross, color=F.INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
            txt = f"{10 ** cross / 1000:,.0f} thousand" if f == "log_pop_5km" else f"{cross:,.1f}{unit.get(f, '')}" if cross < 20 else f"{cross:,.0f}"
            ax.text(cross, 0.93, " " + txt, transform=ax.get_xaxis_transform(), fontsize=6.8, ha="left", va="top")
        lo_x = x.min() - 0.02 * (hi - x.min())
        ax.set_xlim(lo_x, hi)
        rug_y = -0.86
        ax.plot(x[~desert], np.full((~desert).sum(), rug_y), "|", color=F.G0, ms=3.2, mew=0.4, alpha=0.10, zorder=2)
        ax.plot(x[desert], np.full(desert.sum(), rug_y - 0.07), "|", color=F.G1, ms=3.2, mew=0.4, alpha=0.35, zorder=2)
        ax.set_ylim(-1.0, 0.95)
        ax.set_xlabel(a["label"].iloc[0] + (" (km)" if f in unit else ""), fontsize=8.6)
        if k % 3 == 0:
            ax.set_ylabel("Effect on log accessibility", fontsize=8.6)
        F.ygrid(ax)
        F.panel(fig, ax, "abcdef"[k], "")
    h, l = axes[0, 0].get_legend_handles_labels()
    lg = fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7.4, markerscale=3)
    for lh in lg.legend_handles:
        lh.set_alpha(1)
    F.save(fig, out / "Fig10_shap_effects")


GROUPS = {"Far from a mall": ["dist_mall_km"], "Few offices and hotels": ["office_5km", "hotel_5km"],
          "Far from interchange or hospital": ["dist_interchange_km", "dist_hospital_km"],
          "Many residents nearby": ["log_pop_5km", "log_pop_density"],
          "Other features": ["commercial_5km", "fuel_5km", "dist_centre_km", "road_km_per_km2", "hr_share"]}
GROUP_SHORT = ["Mall\ndistance", "Offices,\nhotels", "Interchange,\nhospital", "Residents\nnearby", "Other\nfeatures"]


def fig_local(D, out):
    o, imp = _shap(D)
    cases = pd.read_csv(D.dir / "ml_local_cases.csv")
    cases["label"] = cases["label"].map(us)
    inter = pd.read_csv(D.dir / "ml_shap_interactions.csv")
    for c_ in ("feature_a", "feature_b"):
        inter[c_] = inter[c_].map(us)
    o = D.cells[["h3"]].merge(o, on="h3", how="left")
    grp = np.column_stack([o[["shap_" + f for f in fs]].sum(axis=1).to_numpy() for fs in GROUPS.values()])
    gcol = list(F.C6[:4]) + [F.INK2]
    low = o["zone"].str.contains("low access").to_numpy()
    desert = o["zone"].str.startswith("desert").to_numpy()
    worst = grp.argmin(axis=1)

    fig = F.new_figure(180, 214)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.72, 1.05, 0.95], width_ratios=[1.08, 1])

    # (a) what holds each low-access cell back
    ax = fig.add_subplot(gs[0, 0])
    colours = np.where(low, np.array(gcol, dtype=object)[worst], F.tint(F.INK, 0.86))
    cell_map(ax, D, colours)
    d_ = D.cells[desert]
    gpd.GeoSeries([d_.union_all()], crs=D.cells.crs).boundary.plot(ax=ax, color=F.INK, linewidth=0.5, zorder=6)
    map_frame(ax, D, roads=False, label_size=6.2)
    share = [100 * D.pop[low & (worst == k)].sum() / D.pop[low].sum() for k in range(len(GROUPS))]
    below_legend(ax, patches(gcol, [f"{g} ({s:.0f}%)" for g, s in zip(GROUPS, share)]) +
                 [Patch(facecolor=F.tint(F.INK, 0.86), edgecolor=F.RULE, linewidth=0.4, label="Access above median"),
                  Patch(facecolor="none", edgecolor=F.INK, linewidth=0.8, label="Desert cells")], 2,
                 "Largest negative contribution (share of low-access residents)", fs=6.5)
    F.panel(fig, ax, "a", "Limiting factor")

    # (b) mean contribution of each factor group in each zone
    ax = fig.add_subplot(gs[0, 1])
    zmean = np.array([[grp[(o["zone"] == z).to_numpy(), k].mean() for k in range(len(GROUPS))] for z in ZONES])
    vmax = np.abs(zmean).max()
    for i in range(len(ZONES)):
        for k in range(len(GROUPS)):
            fc = F.DIV(0.5 + 0.5 * zmean[i, k] / vmax)
            ax.add_patch(Rectangle((k, -i), 0.96, 0.94, fc=fc, lw=0))
            val = "0.00" if abs(zmean[i, k]) < 0.005 else F.minus(f"{zmean[i, k]:+.2f}")
            ax.text(k + 0.48, -i + 0.47, val, ha="center", va="center", fontsize=8, color=F.text_on(fc))
    ax.set_xlim(-0.02, len(GROUPS))
    ax.set_ylim(-len(ZONES) + 0.94, 1)
    ax.set_xticks(np.arange(len(GROUPS)) + 0.48, GROUP_SHORT, fontsize=6.8)
    ax.xaxis.tick_top()
    ax.set_yticks(-np.arange(len(ZONES)) + 0.47, ["High-rise,\nlow access", "High-rise,\nserved", "Landed,\nlow access", "Landed,\nserved"],
                  fontsize=7.4)
    for t_, col_ in zip(ax.get_yticklabels(), [F.G1, F.G0, F.INK, F.INK]):
        t_.set_color(col_)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xlabel("Mean SHAP contribution to log accessibility", fontsize=8.4)
    F.panel(fig, ax, "b", "Contribution by zone")

    # (c) pairwise interactions among the eight leading features
    ax = fig.add_subplot(gs[1, 0])
    top8 = imp["label"].tolist()[:8]
    mat = np.full((8, 8), np.nan)
    for r in inter.itertuples():
        if r.feature_a in top8 and r.feature_b in top8:
            i, j = sorted((top8.index(r.feature_a), top8.index(r.feature_b)))
            mat[j, i] = r.pct_of_all_attribution
    vm = np.nanmax(mat)
    for j in range(1, 8):
        for i in range(j):
            fc = F.HEAT(0.12 + 0.8 * mat[j, i] / vm)
            ax.add_patch(Rectangle((i, -j), 0.95, 0.93, fc=fc, lw=0))
            ax.text(i + 0.475, -j + 0.465, f"{mat[j, i]:.1f}", ha="center", va="center", fontsize=6.8, color=F.text_on(fc))
    ax.set_xlim(-0.02, 7)
    ax.set_ylim(-7.05, 0.02)
    ax.set_xticks(np.arange(7) + 0.475, [TINY.get(l, l) for l in top8[:7]], fontsize=6.6, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(-np.arange(1, 8) + 0.465, [TINY.get(l, l) for l in top8[1:]], fontsize=6.8)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.text(6.95, -0.6, "Share of total\nattribution (%)", ha="right", va="top", fontsize=7.2)
    F.panel(fig, ax, "c", "Interactions")

    # (d) joint effect of the two leading features
    ax = fig.add_subplot(gs[1, 1])
    joint = (o["shap_dist_mall_km"] + o["shap_office_5km"]).to_numpy()
    lim_ = np.abs(joint).max()
    sc = ax.scatter(o["dist_mall_km"], o["office_5km"] + 1, c=joint, cmap=F.DIV, vmin=-lim_, vmax=lim_, s=6, linewidth=0,
                    rasterized=True, zorder=2)
    ax.scatter(o["dist_mall_km"][desert], o["office_5km"][desert] + 1, s=9, facecolor="none", edgecolor=F.INK, linewidth=0.35,
               rasterized=True, zorder=3, label="Desert cells")
    ax.set_yscale("log")
    F.plain_log(ax, [1, 11, 101, 1001], axis="y")
    ax.set_yticklabels(["0", "10", "100", "1,000"])
    ax.set_xlim(0, 15)
    ax.set_xlabel("Distance to mall (km)")
    ax.set_ylabel("Offices within 5 km")
    cax = ax.inset_axes([0.55, 0.9, 0.4, 0.035])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([-lim_, 0, lim_], labels=[F.minus(f"{-lim_:.1f}"), "0", f"+{lim_:.1f}"])
    cb.ax.tick_params(labelsize=6.6, length=0, pad=1)
    cb.outline.set_visible(False)
    cax.set_title("Joint SHAP contribution", fontsize=6.8, pad=2, fontweight="bold")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.68), fontsize=7, markerscale=1.6)
    F.ygrid(ax)
    F.panel(fig, ax, "d", "Mall and offices")

    picks = [("Desert cell, Klang", "e", "Desert cell, Klang"), ("Largest over-prediction", "f", "Unserved despite a mall")]
    for (name, letter, title), spot in zip(picks, [gs[2, 0], gs[2, 1]]):
        ax = fig.add_subplot(spot)
        cc = cases[cases["case"] == name].copy()
        cc["a"] = cc["shap"].abs()
        cc = cc.sort_values("a", ascending=False)
        keep, rest = cc.head(6), cc.iloc[6:]
        P.waterfall(ax, [TINY.get(l, l) for l in keep["label"]] + ["Other features"], keep["shap"].tolist() + [rest["shap"].sum()],
                    float(cc["base"].iloc[0]))
        ax.tick_params(axis="y", labelsize=7.4)
        ax.set_xlabel(f"log(1 + accessibility); observed {cc['actual'].iloc[0]:.2f}, {cc['population'].iloc[0]:,.0f} residents", fontsize=8)
        F.panel(fig, ax, letter, title)
    F.save(fig, out / "Fig11_limiting_factors")


# ================================================================ Fig 12
def fig_robustness(D, out):
    spec = pd.read_csv(D.dir / "robustness_specification.csv")
    mc = pd.read_csv(D.dir / "robustness_montecarlo.csv")
    fig = F.new_figure(180, 150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1])

    ax = fig.add_subplot(gs[0, 0])
    lab = spec["variant"].str.replace("straight-line", "Straight").str.replace("road", "Road") \
        .str.replace("one common height threshold", "One height threshold") \
        .str.replace("strata sites not counted as public", "No strata sites") \
        .str.replace(r"without .* KLIA", "No airport sites", regex=True).tolist()
    v = (spec["desert_residents"] / 1e6).to_numpy()
    y = np.arange(len(v))[::-1]
    main = spec["test"].eq("main").to_numpy()
    kind = np.where(main, 0, np.where(spec["variant"].str.startswith("road"), 1, np.where(spec["variant"].str.startswith("straight"), 2, 3)))
    kcol = np.array([F.G1, F.G0, F.S4[2], F.INK2], dtype=object)
    for yi in y[::2]:
        ax.axhspan(yi - 0.5, yi + 0.5, color=F.tint(F.INK, 0.965), lw=0, zorder=0)
    ax.axvspan(v.min(), v.max(), color=F.tint(F.G1, 0.9), lw=0, zorder=0.5)
    ax.axvline(v[main][0], color=F.G1, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.hlines(y, 0, v, color=F.RULE, lw=1.0, zorder=1)
    ax.scatter(v, y, s=36, color=list(kcol[kind]), edgecolor=F.BG, linewidth=0.8, zorder=3)
    for yi, vi, ov in zip(y, v, spec["main_deserts_retained_pct"]):
        ax.text(v.max() + 0.07, yi, f"{vi:.2f}  ({ov:.0f}%)", va="center", ha="left", fontsize=7)
    ax.set_yticks(y, lab, fontsize=7.6)
    ax.set_xlim(0, v.max() * 1.5)
    ax.set_ylim(-0.7, len(v) - 0.3)
    ax.set_xlabel("Residents in desert cells (million)\nbrackets: main desert cells retained")
    F.clean_left(ax)
    F.ygrid(ax, "x")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c_, mec=F.BG, ms=5.5, label=l_) for c_, l_ in
                       zip(kcol, ["Main specification", "Road distance", "Straight-line distance", "Housing and supply"])],
              loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2, fontsize=7.2)
    F.panel(fig, ax, "a", "Specification tests")

    right = gs[0, 1].subgridspec(3, 1)
    panels = [("gini", "Gini coefficient", "b", "Inequality", float(spec.loc[main, "gini"].iloc[0])),
              ("main_deserts_retained_pct", "Deserts retained (%)", "c", "Desert stability", 100.0),
              ("kl_to_lowest_district_ratio", "KL to lowest ratio", "d", "District gap",
               float(spec.loc[main, "kl_to_lowest_district_ratio"].iloc[0]))]
    places = ["like existing sites", "at proposed sites", "any listed site"]
    names = ["Like existing sites", "At proposed sites", "Any listed site"]
    for k, (col, ylab, letter, title, base) in enumerate(panels):
        ax = fig.add_subplot(right[k, 0])
        for i, (pl, nm, colour) in enumerate(zip(places, names, F.series(3))):
            m = mc[mc["placement"] == pl].sort_values("added_pct")
            x = np.r_[0, m["added_pct"]]
            ax.fill_between(x, np.r_[base, m[col + "_p05"]], np.r_[base, m[col + "_p95"]], color=colour, alpha=0.22, lw=0)
            ax.plot(x, np.r_[base, m[col + "_mean"]], color=colour, lw=1.6, ls=F.line_style(i)[0], marker="o", ms=3.4, mec=F.BG,
                    mew=0.6, label=nm)
        ax.set_ylabel(ylab, fontsize=8.4)
        ax.set_xticks([0, 25, 50, 75, 100])
        if col == "main_deserts_retained_pct":
            ax.set_ylim(80, 101)
        F.ygrid(ax)
        if k == 2:
            ax.set_xlabel("AC chargers added (%)")
        else:
            ax.tick_params(labelbottom=False)
        if k == 1:
            ax.legend(loc="lower left", fontsize=7.2, title="Where the missing chargers are", title_fontsize=7.2)
        F.panel(fig, ax, letter, title)
    F.save(fig, out / "Fig12_robustness")


FIGS = {"fig01": fig_study_area, "fig02": fig_framework, "fig03": fig_highrise_measure, "fig04": fig_accessibility,
        "fig05": fig_equity, "fig06": fig_deserts, "fig07": fig_highrise_access, "fig08": fig_benchmark,
        "fig09": fig_shap_global, "fig10": fig_shap_effects, "fig11": fig_local, "fig12": fig_robustness}


def contact_sheet(out):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    thumbs = []
    for f in sorted((out / "png").glob("Fig*.png")):
        im = Image.open(f).convert("RGB")
        im.thumbnail((1200, 1500))
        thumbs.append(im)
    cols = 3
    rows = -(-len(thumbs) // cols)
    cw, ch = max(t.width for t in thumbs), max(t.height for t in thumbs)
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * 30, rows * ch + (rows + 1) * 30), "white")
    for i, t in enumerate(thumbs):
        sheet.paste(t, (30 + (i % cols) * (cw + 30), 30 + (i // cols) * (ch + 30)))
    sheet.save(out / "contact_sheet.jpg", quality=86)
    print("  wrote contact_sheet.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", nargs="*", help="e.g. fig03 fig06")
    ap.add_argument("--preview", action="store_true", help="png only, for a quick look")
    a = ap.parse_args()
    out = Path(a.out)
    D = Data(Path(a.data))
    if a.preview:
        save = F.save
        F.save = lambda fig, path, **kw: save(fig, path, formats=("png",))
    for name in (a.only or FIGS):
        FIGS[name](D, out)
    if not a.only:
        contact_sheet(out)


if __name__ == "__main__":
    main()
