from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN, Queen
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
SHP = ROOT / "data/county_shapefile/cb_2024_us_county_500k.shp"
RATES = ROOT / "data/glp1_county_rates_map_ready.csv"
OUT = ROOT / "results/lisa_results.csv"
DROPPED = ROOT / "results/dropped_counties.csv"

PERMUTATIONS = 9999
SEED = 42
FDR_ALPHA = 0.05
KNN_K = 4

QUADRANTS = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}


def pad_geoid(series):
    return series.astype(str).str.zfill(5)


# Load county map and rate table, merge on GEOID
counties = gpd.read_file(SHP)
rates = pd.read_csv(RATES)
if "GEOID" not in rates.columns and "geoid" in rates.columns:
    rates = rates.rename(columns={"geoid": "GEOID"})

if "GEOID" in counties.columns:
    counties["GEOID"] = pad_geoid(counties["GEOID"])
else:
    counties["GEOID"] = pad_geoid(counties["STATEFP"] + counties["COUNTYFP"])

rates["GEOID"] = pad_geoid(rates["GEOID"])
gdf = counties.merge(rates, on="GEOID", how="left")

# Keep exact-rate counties; save suppressed/missing separately
has_rate = gdf["glp_t2d_rate"].notna()
if "data_status" in gdf.columns:
    has_rate &= gdf["data_status"].str.strip().str.lower().eq("exact")

gdf_dropped = gdf.loc[~has_rate].copy()
gdf = gdf.loc[has_rate].reset_index(drop=True)
gdf_dropped.to_csv(DROPPED, index=False)

# Queen neighbors, KNN fallback for counties with no neighbors
w = Queen.from_dataframe(gdf, use_index=True)
islands = [i for i, nbrs in w.neighbors.items() if not nbrs]
if islands:
    w_knn = KNN.from_dataframe(gdf, k=8)
    w.transform = "r"
    for i in islands:
        w.neighbors[i] = w_knn.neighbors[i]
        w.weights[i] = w_knn.weights[i]
w.transform = "r"

y = gdf["glp_t2d_rate"].to_numpy()
n_neighbors = pd.Series({i: len(w.neighbors[i]) for i in w.neighbors})

# Global Moran's I — check overall spatial clustering before LISA
np.random.seed(SEED)
global_mi = Moran(y, w, permutations=PERMUTATIONS)
print(f"Global Moran's I = {global_mi.I:.4f}, p = {global_mi.p_sim:.4f}")

# Local Moran's I on raw rates
lisa = Moran_Local(y, w, permutations=PERMUTATIONS, seed=SEED)

# FDR-corrected significance and cluster labels
sig, p_fdr, _, _ = multipletests(lisa.p_sim, alpha=FDR_ALPHA, method="fdr_bh")
cluster_label = [
    QUADRANTS[q] if is_sig else "Not Significant"
    for q, is_sig in zip(lisa.q, sig)
]

# Export Figure 3 table
results = pd.DataFrame({"GEOID": gdf["GEOID"], "glp_t2d_rate": gdf["glp_t2d_rate"]})
for src, label in [("county_name", "county"), ("county", "county"), ("NAME", "county"),
                   ("state_name", "state"), ("state", "state"), ("STUSPS", "state")]:
    if src in gdf.columns and label not in results.columns:
        results[label] = gdf[src]
results["n_neighbors"] = n_neighbors.values
results["local_I"] = lisa.Is
results["z_sim"] = lisa.z_sim
results["p_sim"] = lisa.p_sim
results["p_fdr"] = p_fdr
results["quadrant"] = lisa.q
results["cluster_label"] = cluster_label

OUT.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUT, index=False)
print(f"Wrote {len(results)} counties to {OUT}")
print(results["cluster_label"].value_counts())
