"""
03_clustering.py -- Clustering & Segment Profiling for Hey!I
Outputs: kmeans.pkl, scaler.pkl, imputer.pkl,
         segmentos_usuarios.csv, cluster_profiles.csv,
         and several PNGs in clustering_plots/
"""

import warnings
import json

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
import joblib


# ── Utility: derive segment names from cluster z-scores ──────────────────────
def _derive_segment_names(cluster_z, n_clusters):
    """
    Assign a descriptive name to each cluster based on its top positive
    z-scores. Rules are ordered from most specific to least specific.
    A uniqueness suffix is appended if two clusters resolve to the same label.
    """
    RULES = [
        # (candidate_name, condition_fn)
        ("Estresado financiero",
         lambda top: "fail_rate" in top[:2] and "max_utilizacion_credito" in top[:3]),
        ("Inversor premium",
         lambda top: "has_inversion" in top[:2] or
                     ("ingreso_log" in top[:2] and "score_buro" in top[:2])),
        ("Empresario diversificado",
         lambda top: "has_cuenta_negocios" in top[:2]),
        ("Pagador gobierno / Pasivo",
         lambda top: "ratio_gobierno" in top[:2] and "dias_desde_ultimo_login" in top[:4]),
        ("Inactivo en riesgo",
         lambda top: "dias_desde_ultimo_login" in top[:2] and
                     "n_txns_total" not in cluster_z.loc[0].nlargest(5).index),
        ("Nativo digital",
         lambda top: "ratio_servicios_digitales" in top[:2] or
                     "recurrente_ratio" in top[:2]),
        ("Asalariado fiel",
         lambda top: "nomina_domiciliada" in top[:2]),
        ("Receptor de remesas",
         lambda top: "recibe_remesas" in top[:2]),
        ("Viajero cosmopolita",
         lambda top: "ratio_viajes" in top[:2] or "intl_ratio" in top[:2]),
        ("Comprador activo MSI",
         lambda top: "n_msi_txns" in top[:2]),
    ]

    names = {}
    used = {}

    for k in range(n_clusters):
        top = cluster_z.loc[k].nlargest(5).index.tolist()
        label = f"Segmento {k} ({top[0]})"  # fallback
        for candidate, condition in RULES:
            try:
                if condition(top):
                    label = candidate
                    break
            except Exception:
                pass
        # Ensure uniqueness
        if label in used:
            used[label] += 1
            label = f"{label} {used[label]}"
        else:
            used[label] = 1
        names[k] = label

    return names


# ── Constants ──────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OUTPUTS_DIR   = ROOT_DIR / "outputs"
PLOTS_DIR     = ROOT_DIR / "plots" / "clustering_plots"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED   = 42
K_RANGE       = range(2, 13)          # test K from 2 to 12
KMEANS_INIT   = "k-means++"
KMEANS_N_INIT = 20                    
KMEANS_MAX_ITER = 500
PALETTE = "tab10"

sns.set_theme(style="whitegrid", font_scale=1.1)

# ── Load feature matrix ────────────────────────────────────────────────────────
features = pd.read_csv(OUTPUTS_DIR / "features_final.csv")

with open(OUTPUTS_DIR / "feature_names.json") as f:
    meta = json.load(f)

feature_cols = meta["feature_cols"]
user_ids = features["user_id"].values
X_raw = features[feature_cols].values



# STEP 1: IMPUTE + SCALE

# DECISION: median imputer for robustness against any remaining outlier-driven NaN.
# In practice there are 0 nulls after 02_features.py, but the saved imputer
# is needed at inference time for the API (new users may have missing fields).
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X_raw)

# DECISION: StandardScaler (zero-mean, unit-variance) before K-Means.
# K-Means uses Euclidean distance — unscaled features with large ranges
# (e.g. saldo_total_log 0..14) would dominate over binary flags (0/1).
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)


joblib.dump(imputer, ARTIFACTS_DIR / "imputer.pkl")
joblib.dump(scaler,  ARTIFACTS_DIR / "scaler.pkl")



# STEP 2: ELBOW + SILHOUETTE PLOTS → choose optimal K
inertias    = []
silhouettes = []

for k in K_RANGE:
    km = KMeans(n_clusters=k, init=KMEANS_INIT, n_init=KMEANS_N_INIT,
                max_iter=KMEANS_MAX_ITER, random_state=RANDOM_SEED)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_scaled, labels, sample_size=5000, random_state=RANDOM_SEED)
    silhouettes.append(sil)
    print(f"  K={k:2d}  inertia={km.inertia_:,.0f}  silhouette={sil:.4f}")

# ── Elbow: compute second derivative to find the "knee" programmatically ───────
inertia_arr  = np.array(inertias)
delta1       = np.diff(inertia_arr)           # first derivative
delta2       = np.diff(delta1)                # second derivative (curvature)
# knee = index where curvature is largest (most concave point)
knee_k = list(K_RANGE)[np.argmax(delta2) + 1]   # +1 because diff shrinks array

best_sil_k = list(K_RANGE)[np.argmax(silhouettes)]

print(f"\n  Elbow (2nd derivative) suggests K = {knee_k}")
print(f"  Best silhouette score  suggests K = {best_sil_k}")

# DECISION: use silhouette as the primary criterion since it measures cluster
# separation quality directly. The elbow is secondary — it measures compactness.
# If both agree, that K is chosen. If not, prefer silhouette.
OPTIMAL_K = best_sil_k
print(f"  --> Selected K = {OPTIMAL_K}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("K-Means Model Selection: Elbow + Silhouette", fontsize=14, fontweight="bold")

k_vals = list(K_RANGE)
axes[0].plot(k_vals, inertias, "o-", color="steelblue", linewidth=2, markersize=7)
axes[0].axvline(OPTIMAL_K, color="crimson", linestyle="--", linewidth=2,
                label=f"Selected K={OPTIMAL_K}")
axes[0].axvline(knee_k, color="orange", linestyle=":", linewidth=2,
                label=f"Elbow K={knee_k}")
axes[0].set_xlabel("K (number of clusters)")
axes[0].set_ylabel("Inertia (within-cluster SSE)")
axes[0].set_title("Elbow Curve", fontweight="bold")
axes[0].set_xticks(k_vals)
axes[0].legend()

axes[1].plot(k_vals, silhouettes, "s-", color="forestgreen", linewidth=2, markersize=7)
axes[1].axvline(OPTIMAL_K, color="crimson", linestyle="--", linewidth=2,
                label=f"Selected K={OPTIMAL_K}")
axes[1].set_xlabel("K (number of clusters)")
axes[1].set_ylabel("Silhouette Score (higher = better)")
axes[1].set_title("Silhouette Scores", fontweight="bold")
axes[1].set_xticks(k_vals)
axes[1].legend()

plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_elbow_silhouette.png", dpi=150, bbox_inches="tight")
plt.close()



# STEP 3: FIT FINAL K-MEANS & SILHOUETTE PER SAMPLE
kmeans = KMeans(n_clusters=OPTIMAL_K, init=KMEANS_INIT, n_init=KMEANS_N_INIT,
                max_iter=KMEANS_MAX_ITER, random_state=RANDOM_SEED)
cluster_labels = kmeans.fit_predict(X_scaled)

joblib.dump(kmeans, ARTIFACTS_DIR / "kmeans.pkl")

# Cluster size distribution
cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
print("  Cluster sizes:")
for k, n in cluster_counts.items():
    print(f"    Cluster {k}: {n:,} users ({n/len(cluster_labels)*100:.1f}%)")

# Per-sample silhouette scores (useful for identifying weak-border users)
sil_samples = silhouette_samples(X_scaled, cluster_labels)
overall_sil  = sil_samples.mean()
print(f"  Overall silhouette (all samples): {overall_sil:.4f}")

# Silhouette subplot per cluster
fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle(f"Silhouette Plot — K={OPTIMAL_K} Clusters", fontsize=14, fontweight="bold")

colors = plt.cm.get_cmap(PALETTE)(np.linspace(0, 1, OPTIMAL_K))
y_lower = 10
for k in range(OPTIMAL_K):
    kth_sil = np.sort(sil_samples[cluster_labels == k])
    size_k  = kth_sil.shape[0]
    y_upper = y_lower + size_k
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, kth_sil,
                     facecolor=colors[k], edgecolor=colors[k], alpha=0.75)
    ax.text(-0.03, y_lower + 0.5 * size_k, str(k), fontsize=9, va="center")
    y_lower = y_upper + 10

ax.axvline(overall_sil, color="crimson", linestyle="--", linewidth=2,
           label=f"Avg silhouette: {overall_sil:.3f}")
ax.set_xlabel("Silhouette coefficient")
ax.set_ylabel("Cluster")
ax.set_title(f"Per-sample silhouette — K={OPTIMAL_K}")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_silhouette_per_cluster.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: 02_silhouette_per_cluster.png")



# STEP 4: PCA + UMAP VISUALIZATION
colors_map = plt.cm.get_cmap(PALETTE)(np.linspace(0, 1, OPTIMAL_K))
cluster_color = [colors_map[c] for c in cluster_labels]

# ── 4A: PCA 2D ────────────────────────────────────────────────────────────────
print("  PCA 2D...")
pca2d = PCA(n_components=2, random_state=RANDOM_SEED)
X_pca2d = pca2d.fit_transform(X_scaled)
ev1, ev2 = pca2d.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(10, 8))
for k in range(OPTIMAL_K):
    mask = cluster_labels == k
    ax.scatter(X_pca2d[mask, 0], X_pca2d[mask, 1],
               c=[colors_map[k]], s=8, alpha=0.4, label=f"Cluster {k}")
    cx = X_pca2d[mask, 0].mean()
    cy = X_pca2d[mask, 1].mean()
    ax.annotate(str(k), (cx, cy), fontsize=14, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))
ax.set_xlabel(f"PC1 ({ev1*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({ev2*100:.1f}% var)")
ax.set_title(f"PCA 2D — K={OPTIMAL_K} Clusters ({(ev1+ev2)*100:.1f}% variance)", fontweight="bold")
ax.legend(markerscale=3, loc="best")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_pca_2d_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  PCA 2D saved ({(ev1+ev2)*100:.1f}% variance explained)")

# ── 4B: UMAP 2D ───────────────────────────────────────────────────────────────
try:
    import umap
    print("  UMAP 2D (fitting on 5k sample for speed)...")
    # DECISION: fit UMAP on a 5k stratified sample for speed (~2 min vs ~15 min full),
    # then transform all points. Structure is representative since sample is large.
    np.random.seed(RANDOM_SEED)
    sample_idx = np.random.choice(len(X_scaled), size=min(5000, len(X_scaled)), replace=False)

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, n_components=2,
                        metric="euclidean", random_state=RANDOM_SEED)
    reducer.fit(X_scaled[sample_idx])
    X_umap = reducer.transform(X_scaled)

    fig, ax = plt.subplots(figsize=(10, 8))
    for k in range(OPTIMAL_K):
        mask = cluster_labels == k
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1],
                   c=[colors_map[k]], s=8, alpha=0.4, label=f"Cluster {k}")
        cx = X_umap[mask, 0].mean()
        cy = X_umap[mask, 1].mean()
        ax.annotate(str(k), (cx, cy), fontsize=14, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"UMAP 2D — K={OPTIMAL_K} Clusters", fontweight="bold")
    ax.legend(markerscale=3, loc="best")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_umap_2d_clusters.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  UMAP 2D saved.")
except Exception as e:
    print(f"  UMAP skipped ({e}). PCA plot is sufficient.")



# STEP 5: CLUSTER PROFILING — name each segment from data

# Attach cluster labels to the raw (un-scaled) features for interpretability
profile_df = features[["user_id"] + feature_cols].copy()
profile_df["cluster"] = cluster_labels

# Global mean for context
global_means = profile_df[feature_cols].mean()

# Per-cluster mean
cluster_means = profile_df.groupby("cluster")[feature_cols].mean()

# Standardized deviation from global mean (z-score style, using global std)
global_stds = profile_df[feature_cols].std().replace(0, 1)
cluster_z   = (cluster_means - global_means) / global_stds

for k in range(OPTIMAL_K):
    top_pos = cluster_z.loc[k].nlargest(5)
    top_neg = cluster_z.loc[k].nsmallest(5)
    n_users = (cluster_labels == k).sum()
    print(f"\n  Cluster {k} (n={n_users:,}):")
    print(f"    HIGH: {', '.join([f'{f}={v:.2f}' for f, v in top_pos.items()])}")
    print(f"    LOW:  {', '.join([f'{f}={v:.2f}' for f, v in top_neg.items()])}")

# ── Segment name assignment based on top discriminating features ──────────────
# Names are derived from data-driven z-scores above, not assumed in advance.
SEGMENT_NAMES = _derive_segment_names(cluster_z, OPTIMAL_K)

for k, name in SEGMENT_NAMES.items():
    n = (cluster_labels == k).sum()
    print(f"    Cluster {k}: {name}  (n={n:,})")

# ── Heatmap: cluster means for key interpretable features ────────────────────
KEY_FEATURES = [
    "ingreso_log", "score_buro", "edad", "antiguedad_dias",
    "max_utilizacion_credito", "total_spend_log", "fail_rate",
    "n_msi_txns", "cashback_total_log", "intl_ratio",
    "has_credito", "has_inversion", "has_cuenta_negocios",
    "ratio_restaurante", "ratio_viajes", "ratio_servicios_digitales",
    "ratio_gobierno", "n_convs", "es_hey_pro", "nomina_domiciliada",
    "spend_concentration", "n_canales",
]
KEY_FEATURES = [f for f in KEY_FEATURES if f in feature_cols]

fig, ax = plt.subplots(figsize=(16, max(6, OPTIMAL_K * 1.2)))
heatmap_data = cluster_z[KEY_FEATURES]
heatmap_data.index = [f"C{k}: {SEGMENT_NAMES[k]}" for k in heatmap_data.index]

sns.heatmap(heatmap_data.T, ax=ax, cmap="RdBu_r", center=0,
            vmin=-2.5, vmax=2.5, annot=True, fmt=".2f",
            linewidths=0.5, cbar_kws={"label": "z-score vs. global mean"})
ax.set_title(f"Cluster Profiles — z-score deviation from global mean (K={OPTIMAL_K})",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Cluster")
ax.set_ylabel("Feature")
ax.tick_params(axis="y", labelsize=9)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_cluster_profile_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Saved: 05_cluster_profile_heatmap.png")

# ── Radar / spider chart per cluster ─────────────────────────────────────────
RADAR_FEATURES = [
    "ingreso_log", "score_buro", "max_utilizacion_credito",
    "total_spend_log", "fail_rate", "n_msi_txns",
    "has_credito", "has_inversion", "n_convs", "es_hey_pro",
]
RADAR_FEATURES = [f for f in RADAR_FEATURES if f in feature_cols]
n_radar = len(RADAR_FEATURES)

# Normalize each feature to 0-1 range across cluster centroids for radar
radar_data = cluster_means[RADAR_FEATURES].copy()
r_min = radar_data.min()
r_max = radar_data.max()
radar_norm = (radar_data - r_min) / (r_max - r_min + 1e-9)

angles = np.linspace(0, 2 * np.pi, n_radar, endpoint=False).tolist()
angles += angles[:1]

fig, axes = plt.subplots(1, OPTIMAL_K, figsize=(4 * OPTIMAL_K, 5),
                          subplot_kw={"polar": True})
if OPTIMAL_K == 1:
    axes = [axes]

for k, ax in enumerate(axes):
    vals = radar_norm.loc[k].tolist()
    vals += vals[:1]
    ax.plot(angles, vals, "o-", linewidth=2, color=colors_map[k])
    ax.fill(angles, vals, alpha=0.25, color=colors_map[k])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(RADAR_FEATURES, size=7)
    ax.set_ylim(0, 1)
    ax.set_title(f"C{k}: {SEGMENT_NAMES[k]}", size=9, fontweight="bold", pad=15)
    ax.tick_params(axis="y", labelsize=6)

fig.suptitle("Cluster Radar Profiles (normalized 0-1)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "06_cluster_radar.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: 06_cluster_radar.png")



# SAVE OUTPUTS

# User-cluster assignments
seg_df = pd.DataFrame({
    "user_id": user_ids,
    "cluster": cluster_labels,
    "segment_name": [SEGMENT_NAMES[k] for k in cluster_labels],
    "silhouette_score": sil_samples,
})
seg_df.to_csv(OUTPUTS_DIR / "segmentos_usuarios.csv", index=False)

# Full cluster profile table
profile_export = cluster_means.copy()
profile_export.index = [SEGMENT_NAMES[k] for k in profile_export.index]
profile_export.to_csv(OUTPUTS_DIR / "cluster_profiles.csv")

# Update meta with K and segment names
meta["optimal_k"] = OPTIMAL_K
meta["segment_names"] = SEGMENT_NAMES
meta["silhouette_overall"] = float(overall_sil)
with open(OUTPUTS_DIR / "feature_names.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("CLUSTERING COMPLETE")
print("=" * 70)
print(f"  Optimal K:          {OPTIMAL_K}")
print(f"  Silhouette (overall): {overall_sil:.4f}")
print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# WEIGHTS & BIASES EXPERIMENT TRACKING
# ═══════════════════════════════════════════════════════════════════════════════
import wandb
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score

LABELS_PATH  = ARTIFACTS_DIR / "labels.npy"
XSCALED_PATH = ARTIFACTS_DIR / "X_scaled.npy"

# Persist labels + scaled matrix so the block is re-runnable standalone
if not LABELS_PATH.exists():
    np.save(LABELS_PATH, cluster_labels)
if not XSCALED_PATH.exists():
    np.save(XSCALED_PATH, X_scaled)

# Load from disk — self-contained regardless of whether the pipeline ran above
_labels  = np.load(LABELS_PATH)
_X       = np.load(XSCALED_PATH)
_km      = joblib.load(ARTIFACTS_DIR / "kmeans.pkl")
_profile = pd.read_csv(OUTPUTS_DIR / "cluster_profiles.csv", index_col=0)
with open(OUTPUTS_DIR / "feature_names.json") as _f:
    _meta = json.load(_f)

# Compute cluster quality metrics
_sil = silhouette_score(_X, _labels, sample_size=5000, random_state=RANDOM_SEED)
_db  = davies_bouldin_score(_X, _labels)    # lower = better separated
_ch  = calinski_harabasz_score(_X, _labels) # higher = denser clusters
_counts = pd.Series(_labels).value_counts().sort_index()

# ── Initialize run ────────────────────────────────────────────────────────────
run = wandb.init(
    project="heyi-clustering",
    name="kmeans-k7-final",
    config={
        "n_clusters":           int(_km.n_clusters),
        "n_features":           len(_meta["feature_cols"]),
        "n_usuarios":           int(len(_labels)),
        "kmeans_init":          KMEANS_INIT,
        "kmeans_n_init":        KMEANS_N_INIT,
        "kmeans_max_iter":      KMEANS_MAX_ITER,
        "random_seed":          RANDOM_SEED,
        "sbert_model":          _meta.get("sbert_model", "paraphrase-multilingual-mpnet-base-v2"),
        "sbert_pca_components": _meta.get("sbert_pca_components", 8),
    },
)

# ── Scalar metrics ────────────────────────────────────────────────────────────
wandb.log({
    "silhouette_score":     float(_sil),
    "davies_bouldin_index": float(_db),
    "calinski_harabasz":    float(_ch),
    "inertia":              float(_km.inertia_),
    "n_clusters":           int(_km.n_clusters),
    "n_features":           len(_meta["feature_cols"]),
    "n_usuarios":           int(len(_labels)),
})

# ── Cluster size distribution ─────────────────────────────────────────────────
wandb.log({
    **{f"cluster_{k}_size": int(n) for k, n in _counts.items()},
    **{f"cluster_{k}_pct":  round(int(n) / len(_labels) * 100, 2) for k, n in _counts.items()},
})

# ── PNG plots ─────────────────────────────────────────────────────────────────
_plot_dir = ROOT_DIR / "plots" / "clustering_plots"
_plot_labels = {
    "01_elbow_silhouette.png":        "Model Selection — Elbow & Silhouette",
    "02_silhouette_per_cluster.png":  "Silhouette per Cluster",
    "03_pca_2d_clusters.png":         "PCA 2D Cluster Projection",
    "04_umap_2d_clusters.png":        "UMAP 2D Cluster Projection",
    "05_cluster_profile_heatmap.png": "Cluster Profile Heatmap",
    "06_cluster_radar.png":           "Cluster Radar Profiles",
}
wandb.log({
    label: wandb.Image(str(_plot_dir / fname))
    for fname, label in _plot_labels.items()
    if (_plot_dir / fname).exists()
})

# ── Cluster profiles table ────────────────────────────────────────────────────
_tbl = wandb.Table(dataframe=_profile.reset_index().rename(columns={"index": "segment"}))
wandb.log({"cluster_profiles": _tbl})

# ── Model artifacts ───────────────────────────────────────────────────────────
_artifact = wandb.Artifact("heyi-clustering-artifacts", type="model")
for _fname in ["kmeans.pkl", "scaler.pkl", "imputer.pkl", "sbert_pca.pkl"]:
    _fpath = ARTIFACTS_DIR / _fname
    if _fpath.exists():
        _artifact.add_file(str(_fpath), name=_fname)
_artifact.add_file(str(OUTPUTS_DIR / "feature_names.json"), name="feature_names.json")
run.log_artifact(_artifact)

wandb.finish()
print("W&B logging complete.")
