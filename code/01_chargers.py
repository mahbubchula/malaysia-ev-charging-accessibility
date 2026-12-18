"""Stage 1a. Build the cleaned charger datasets for the Klang Valley study area.

Inputs  (raw, as downloaded):
  data/raw/boundaries/administrative_2_district.geojson   DOSM district polygons
  data/raw/mevnet/mevnet_*.json                           PLANMalaysia MEVnet register
  data/raw/ocm/ocm_my_*.json, ocm_referencedata.json      Open Charge Map
Outputs (data/processed):
  study_area.gpkg      layers: districts, boundary, buffer_10km
  chargers.gpkg        layers: mevnet (existing + proposed), ocm, supply (analysis table)
  chargers_summary.csv counts by district and scenario

Run from the project root:  python -I code/01_chargers.py
"""
import argparse
import glob
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

CRS_M = 32647            # WGS 84 / UTM zone 47N, metres
BUFFER_M = 10_000        # chargers this far outside the boundary still serve edge cells
MATCH_M = 250            # an OCM site farther than this from any MEVnet site counts as new
DISTRICTS = {
    ("Selangor", "Gombak"), ("Selangor", "Klang"), ("Selangor", "Petaling"),
    ("Selangor", "Sepang"), ("Selangor", "Ulu Langat"),
    ("W.P. Kuala Lumpur", "W.P. Kuala Lumpur"), ("W.P. Putrajaya", "W.P. Putrajaya"),
}
OCM_PUBLIC = {1, 4, 5, 7}     # public, membership, pay at location, notice required
OCM_PRIVATE = {2, 3, 6}


def load_study_area(path):
    d = gpd.read_file(path)
    d = d[[(s, x) in DISTRICTS for s, x in zip(d["state"], d["district"])]].copy()
    assert len(d) == len(DISTRICTS), f"expected {len(DISTRICTS)} districts, found {len(d)}"
    d = d[["state", "district", "code_state_district", "geometry"]].to_crs(CRS_M)
    boundary = gpd.GeoDataFrame({"name": ["Klang Valley"]}, geometry=[d.union_all()], crs=CRS_M)
    buffer = gpd.GeoDataFrame({"name": ["Klang Valley + 10 km"]},
                              geometry=[boundary.geometry.iloc[0].buffer(BUFFER_M)], crs=CRS_M)
    return d, boundary, buffer


def demand_area(boundary):
    """Residents this far out compete for chargers in the 10 km buffer (DC catchment is 10 km)."""
    return gpd.GeoDataFrame({"name": ["Klang Valley + 20 km"]},
                            geometry=[boundary.geometry.iloc[0].buffer(2 * BUFFER_M)], crs=CRS_M)


def load_mevnet(folder):
    rows = []
    for f in sorted(glob.glob(str(Path(folder) / "mevnet_*.json"))):
        rows += [x["attributes"] for x in json.load(open(f, encoding="utf-8"))["features"]]
    m = pd.DataFrame(rows)
    net_cols = [c for c in m.columns if c.startswith("number_of_ev_charger_by_net")]
    num = lambda s: pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
    out = pd.DataFrame({
        "mevnet_id": m["objectid"],
        "location": m["location"].astype("string").str.strip(),
        "state": m["state"].astype("string").str.strip(),
        "pbt": m["pbt"].astype("string").str.strip(),
        "category": m["category"].astype("string").str.strip(),
        "status": m["status"].astype("string").str.strip(),
        "data_as": m["data_as"].astype("string").str.strip(),
        "indoor_outdoor": m["indoor___outdoor"].astype("string").str.strip(),
        "n_existing": num(m["number_of_existing_ev_charger_s"]),
        "n_proposed": num(m["number_of_proposed_ev_charger__"]),
        "ac": num(m["type_ac"]),
        "dc": num(m["type_dc"]),
        "n_networks": (m[net_cols].apply(pd.to_numeric, errors="coerce").fillna(0) > 0).sum(axis=1),
        "lat": pd.to_numeric(m["latitude"], errors="coerce"),
        "lon": pd.to_numeric(m["longitude"], errors="coerce"),
    })
    ok = out["lat"].between(0.8, 7.5) & out["lon"].between(99.5, 119.5)
    print(f"MEVnet: {len(out)} records, {int((~ok).sum())} dropped for unusable coordinates")
    out = out[ok]
    return gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out["lon"], out["lat"]), crs=4326).to_crs(CRS_M)


def load_ocm(poi_path, ref_path):
    pois = json.load(open(poi_path, encoding="utf-8"))
    ops = {o["ID"]: o["Title"] for o in json.load(open(ref_path, encoding="utf-8"))["Operators"]}
    rows = []
    for p in pois:
        ac = dc = 0
        ac_kw = dc_kw = max_kw = 0.0
        for c in p.get("Connections") or []:
            q = c.get("Quantity") or 1
            kw = c.get("PowerKW") or 0.0
            cur = c.get("CurrentTypeID")
            is_dc = cur == 30 or (cur not in (10, 20) and kw > 22)
            if is_dc:
                dc += q; dc_kw += kw * q
            else:
                ac += q; ac_kw += kw * q
            max_kw = max(max_kw, kw)
        a = p["AddressInfo"]
        rows.append({
            "ocm_id": p["ID"], "operator": ops.get(p.get("OperatorID"), "unknown"),
            "status_id": p.get("StatusTypeID"), "usage_id": p.get("UsageTypeID"),
            "ac": ac, "dc": dc, "ac_kw": ac_kw, "dc_kw": dc_kw, "max_kw": max_kw,
            "date_created": (p.get("DateCreated") or "")[:10],
            "lat": a["Latitude"], "lon": a["Longitude"],
        })
    o = pd.DataFrame(rows)
    o["operational"] = o["status_id"] == 50
    o["usage"] = np.select([o["usage_id"].isin(list(OCM_PUBLIC)), o["usage_id"].isin(list(OCM_PRIVATE))],
                           ["public", "private"], "unknown")
    return gpd.GeoDataFrame(o, geometry=gpd.points_from_xy(o["lon"], o["lat"]), crs=4326).to_crs(CRS_M)


def tag_area(g, districts, buffer):
    g = g[g.within(buffer.geometry.iloc[0])].copy()
    j = gpd.sjoin(g, districts[["district", "geometry"]], how="left", predicate="within")
    g["district"] = j["district"].reindex(g.index).fillna("buffer")
    g["in_study_area"] = g["district"] != "buffer"
    return g


def ev_registrations(raw, out):
    """National context: electric car registrations per year from the JPJ transaction files."""
    files = sorted(glob.glob(str(raw / "jpj/cars_*.parquet")))
    if not files:
        return
    c = pd.concat([pd.read_parquet(f, columns=["date_reg", "fuel"]) for f in files])
    c["year"] = pd.to_datetime(c["date_reg"]).dt.year
    t = pd.DataFrame({"all_cars": c.groupby("year").size(),
                      "electric": c[c["fuel"] == "electric"].groupby("year").size()}).fillna(0).astype(int)
    t["electric_share_pct"] = 100 * t["electric"] / t["all_cars"]
    t["last_record"] = c.groupby("year")["date_reg"].max().astype(str)
    t.to_csv(out / "ev_registrations.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev_registrations(raw, out)

    districts, boundary, buffer = load_study_area(raw / "boundaries/administrative_2_district.geojson")
    print(f"Study area: {len(districts)} districts, {boundary.area.iloc[0] / 1e6:,.0f} km2")

    mev = tag_area(load_mevnet(raw / "mevnet"), districts, buffer)
    ocm_file = sorted(glob.glob(str(raw / "ocm/ocm_my_*.json")))[-1]
    ocm = tag_area(load_ocm(ocm_file, raw / "ocm/ocm_referencedata.json"), districts, buffer)

    # distance from every OCM site to the nearest MEVnet existing site
    mev_ex = mev[mev["n_existing"] > 0]
    near = gpd.sjoin_nearest(ocm[["ocm_id", "geometry"]], mev_ex[["mevnet_id", "geometry"]],
                             distance_col="dist_mevnet_m")
    near = near.drop_duplicates("ocm_id").set_index("ocm_id")
    ocm["dist_mevnet_m"] = ocm["ocm_id"].map(near["dist_mevnet_m"]).round(1)
    ocm["nearest_mevnet_id"] = ocm["ocm_id"].map(near["mevnet_id"])
    ocm["adds_to_mevnet"] = (ocm["dist_mevnet_m"] > MATCH_M) & ocm["operational"] & (ocm["usage"] != "private")

    # analysis table: one row per supply site, flags say which scenario includes it
    s_mev = mev_ex[["mevnet_id", "ac", "dc", "category", "district", "in_study_area", "geometry"]].copy()
    s_mev.insert(0, "site_id", "M" + s_mev.pop("mevnet_id").astype(str))
    s_mev["source"] = "mevnet_existing"
    add = ocm[ocm["adds_to_mevnet"]][["ocm_id", "ac", "dc", "district", "in_study_area", "geometry"]].copy()
    add.insert(0, "site_id", "O" + add.pop("ocm_id").astype(str))
    add["source"] = "ocm_addition"
    add["category"] = pd.NA
    prop = mev[mev["n_proposed"] > 0][["mevnet_id", "n_proposed", "category", "district", "in_study_area", "geometry"]].copy()
    prop.insert(0, "site_id", "P" + prop.pop("mevnet_id").astype(str))
    prop["source"] = "mevnet_proposed"
    prop["ac"] = 0
    prop["dc"] = 0          # the register gives no AC/DC split for proposed chargers
    supply = pd.concat([s_mev, add, prop], ignore_index=True)
    supply["n_proposed"] = supply["n_proposed"].fillna(0).astype(int)
    supply["base_mevnet"] = supply["source"] == "mevnet_existing"
    supply["base_merged"] = supply["source"].isin(["mevnet_existing", "ocm_addition"])
    supply = gpd.GeoDataFrame(supply, geometry="geometry", crs=CRS_M)

    sa = out / "study_area.gpkg"
    districts.to_file(sa, layer="districts", driver="GPKG")
    boundary.to_file(sa, layer="boundary", driver="GPKG")
    buffer.to_file(sa, layer="buffer_10km", driver="GPKG")
    demand_area(boundary).to_file(sa, layer="demand_20km", driver="GPKG")
    ch = out / "chargers.gpkg"
    mev.to_file(ch, layer="mevnet", driver="GPKG")
    ocm.to_file(ch, layer="ocm", driver="GPKG")
    supply.to_file(ch, layer="supply", driver="GPKG")

    # summary
    order = sorted(districts["district"]) + ["buffer"]
    t = pd.DataFrame(index=order)
    g = supply.groupby("district")
    t["mevnet_sites"] = g["base_mevnet"].sum()
    t["mevnet_ac"] = supply[supply.base_mevnet].groupby("district")["ac"].sum()
    t["mevnet_dc"] = supply[supply.base_mevnet].groupby("district")["dc"].sum()
    t["ocm_added_sites"] = (supply["source"] == "ocm_addition").groupby(supply["district"]).sum()
    t["ocm_added_ac"] = supply[supply.source == "ocm_addition"].groupby("district")["ac"].sum()
    t["ocm_added_dc"] = supply[supply.source == "ocm_addition"].groupby("district")["dc"].sum()
    t["proposed_sites"] = (supply["source"] == "mevnet_proposed").groupby(supply["district"]).sum()
    t["proposed_chargers"] = g["n_proposed"].sum()
    t = t.fillna(0).astype(int)
    t.loc["STUDY AREA"] = t.drop(index="buffer").sum()
    t.to_csv(out / "chargers_summary.csv")
    print("\n" + t.to_string())

    inside = mev[mev["in_study_area"]]
    print("\nMEVnet site categories inside the study area (existing sites):")
    print(inside[inside.n_existing > 0]["category"].fillna("not stated").value_counts().head(12).to_string())
    print("\nMEVnet 'data as' dates, existing sites inside the study area:")
    print(inside[inside.n_existing > 0]["data_as"].value_counts().head(8).to_string())
    print("\nProposed chargers at sites that already have chargers:",
          int(inside[(inside.n_existing > 0)]["n_proposed"].sum()),
          "| at new sites:", int(inside[(inside.n_existing == 0)]["n_proposed"].sum()))
    k = ocm[ocm["in_study_area"] & ocm["operational"] & (ocm["dist_mevnet_m"] <= MATCH_M)]
    print(f"OCM sites matched to a MEVnet site within {MATCH_M} m (kW available): {len(k)}; "
          f"distinct MEVnet sites covered: {k['nearest_mevnet_id'].nunique()} of {int(inside.n_existing.gt(0).sum())}")
    print(f"\nWrote {sa} and {ch}")


if __name__ == "__main__":
    main()
