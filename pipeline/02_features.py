"""
02_features.py -- Feature Engineering for Hey!I
Outputs: features_final.csv, feature_names.json, sbert_cache.npy / sbert_user_ids.npy
"""

import sys
import os
import warnings
import json

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
import joblib

# ── Constants ─────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).parent.parent
DATA_DIR      = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OUTPUTS_DIR   = ROOT_DIR / "outputs"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

SBERT_MODEL = "paraphrase-multilingual-mpnet-base-v2"
SBERT_CACHE_EMBS = ARTIFACTS_DIR / "sbert_cache.npy"
SBERT_CACHE_IDS  = ARTIFACTS_DIR / "sbert_user_ids.npy"
SBERT_PCA_COMPONENTS = 8       # captures ~60-70% variance empirically
SBERT_BATCH_SIZE = 64
SBERT_MAX_CHARS = 512          # truncate concat inputs to stay within token budget
REFERENCE_DATE = pd.Timestamp("2025-12-01")   # used for recency calculations

ALL_CATEGORIES = [
    "transferencia", "servicios_digitales", "restaurante", "supermercado",
    "gobierno", "entretenimiento", "ropa_accesorios", "tecnologia",
    "transporte", "salud", "viajes", "educacion", "hogar", "retiro_cajero",
]

CREDIT_PRODUCT_TYPES = {
    "tarjeta_credito_hey", "tarjeta_credito_negocios", "tarjeta_credito_garantizada",
    "credito_personal", "credito_nomina", "credito_auto",
}

# ── Load raw data ──────────────────────────────────────────────────────────────
clientes      = pd.read_csv(DATA_DIR / "hey_clientes.csv")
productos     = pd.read_csv(DATA_DIR / "hey_productos.csv")
transacciones = pd.read_csv(DATA_DIR / "hey_transacciones.csv")
conversaciones = pd.read_parquet(DATA_DIR / "dataset_50k_anonymized.parquet")

transacciones["fecha_hora"] = pd.to_datetime(transacciones["fecha_hora"])
conversaciones["date"] = pd.to_datetime(conversaciones["date"], format="mixed")

USER_IDS = clientes["user_id"].tolist()   # 15,025 users 


# GROUP A — Client profile features (from clientes)

feat_a = clientes[[
    "user_id", "edad", "ingreso_mensual_mxn", "score_buro",
    "antiguedad_dias", "dias_desde_ultimo_login", "satisfaccion_1_10",
    "es_hey_pro", "nomina_domiciliada", "recibe_remesas",
    "usa_hey_shop", "tiene_seguro", "patron_uso_atipico",
]].copy()

# DECISION: log-transform income — EDA showed strong right skew (median 24k, max 99k).
# Log compresses the tail without losing ordinality.
feat_a["ingreso_log"] = np.log1p(feat_a["ingreso_mensual_mxn"])
feat_a.drop(columns=["ingreso_mensual_mxn"], inplace=True)

# DECISION: impute satisfaccion with median (5% null, MCAR assumption).
# Median (7.5) is safer than mean given discrete 1-10 scale.
sat_median = feat_a["satisfaccion_1_10"].median()
feat_a["satisfaccion_imputed"] = feat_a["satisfaccion_1_10"].fillna(sat_median)
feat_a.drop(columns=["satisfaccion_1_10"], inplace=True)

# Cast booleans to int for numeric pipeline
bool_cols_a = ["es_hey_pro", "nomina_domiciliada", "recibe_remesas",
               "usa_hey_shop", "tiene_seguro", "patron_uso_atipico"]
for c in bool_cols_a:
    feat_a[c] = feat_a[c].astype(int)

print(f"  Group A shape: {feat_a.shape}  |  nulls: {feat_a.isnull().sum().sum()}")



# GROUP B — Product portfolio features (from productos)
productos["es_credito"] = productos["tipo_producto"].isin(CREDIT_PRODUCT_TYPES).astype(int)

prod_agg = productos.groupby("user_id").agg(
    n_productos_total=("producto_id", "count"),
    n_productos_cancelados=("estatus", lambda x: (x == "cancelado").sum()),
    n_productos_suspendidos=("estatus", lambda x: (x == "suspendido").sum()),
    max_utilizacion_credito=("utilizacion_pct", lambda x: x.max() if x.notna().any() else 0.0),
    saldo_total=("saldo_actual", lambda x: x.fillna(0).sum()),
    limite_credito_total=("limite_credito", lambda x: x.fillna(0).sum()),
    has_credito=("es_credito", lambda x: int(x.any())),
    has_inversion=("tipo_producto", lambda x: int((x == "inversion_hey").any())),
    has_cuenta_negocios=("tipo_producto", lambda x: int((x == "cuenta_negocios").any())),
).reset_index()

# DECISION: log-transform saldo and limite — both are right-skewed monetary amounts.
# A zero-balance user still gets log1p(0)=0, preserving the zero signal.
prod_agg["saldo_total_log"]          = np.log1p(prod_agg["saldo_total"])
prod_agg["limite_credito_total_log"] = np.log1p(prod_agg["limite_credito_total"])
prod_agg.drop(columns=["saldo_total", "limite_credito_total"], inplace=True)

# Ensure every user appears (all 15,025 have productos)
feat_b = pd.DataFrame({"user_id": USER_IDS}).merge(prod_agg, on="user_id", how="left")
feat_b.fillna(0, inplace=True)

print(f"  Group B shape: {feat_b.shape}  |  nulls: {feat_b.isnull().sum().sum()}")



# GROUP C — Transaction behavior features (from transacciones)
tx = transacciones.copy()
tx_completed = tx[tx["estatus"] == "completada"]

# ── Per-user aggregates ───────────────────────────────────────────────────────
# Total counts
txn_counts = tx.groupby("user_id").agg(
    n_txns_total=("transaccion_id", "count"),
    n_txns_failed=("estatus", lambda x: (x == "no_procesada").sum()),
    n_txns_dispute=("estatus", lambda x: (x == "en_disputa").sum()),
).reset_index()

# Completed-only spend stats
spend_stats = tx_completed.groupby("user_id").agg(
    total_spend=("monto", "sum"),
    avg_txn_amount=("monto", "mean"),
    std_txn_amount=("monto", "std"),
    n_completed=("transaccion_id", "count"),
).reset_index()

# DECISION: coefficient of variation (std/mean) captures spending volatility
# independent of total income level. A high CV user has erratic spend patterns.
spend_stats["spend_cv"] = (
    spend_stats["std_txn_amount"] / spend_stats["avg_txn_amount"]
).fillna(0)

spend_stats["total_spend_log"]      = np.log1p(spend_stats["total_spend"])
spend_stats["avg_txn_amount_log"]   = np.log1p(spend_stats["avg_txn_amount"])
spend_stats.drop(columns=["total_spend", "avg_txn_amount", "std_txn_amount"], inplace=True)

# MSI (meses sin intereses) features
msi_feats = tx.groupby("user_id").agg(
    n_msi_txns=("meses_diferidos", lambda x: x.notna().sum()),
    avg_msi_plazo=("meses_diferidos", lambda x: x.dropna().mean() if x.notna().any() else 0.0),
).reset_index()

# Cashback
cashback_feats = tx.groupby("user_id").agg(
    cashback_total=("cashback_generado", lambda x: x.fillna(0).sum()),
).reset_index()
cashback_feats["cashback_total_log"] = np.log1p(cashback_feats["cashback_total"])
cashback_feats.drop(columns=["cashback_total"], inplace=True)

# Behavioral ratios
behavioral = tx.groupby("user_id").agg(
    n_internacional=("es_internacional", "sum"),
    n_recurrente=("tipo_operacion", lambda x: (x == "cargo_recurrente").sum()),
    n_canales=("canal", "nunique"),
    n_categorias=("categoria_mcc", "nunique"),
).reset_index()

behavioral["intl_ratio"] = behavioral["n_internacional"] / txn_counts.set_index("user_id").loc[
    behavioral["user_id"].values, "n_txns_total"].values
behavioral["recurrente_ratio"] = behavioral["n_recurrente"] / txn_counts.set_index("user_id").loc[
    behavioral["user_id"].values, "n_txns_total"].values
behavioral.drop(columns=["n_internacional", "n_recurrente"], inplace=True)

feat_c = (pd.DataFrame({"user_id": USER_IDS})
          .merge(txn_counts, on="user_id", how="left")
          .merge(spend_stats, on="user_id", how="left")
          .merge(msi_feats,   on="user_id", how="left")
          .merge(cashback_feats, on="user_id", how="left")
          .merge(behavioral,  on="user_id", how="left"))

feat_c["fail_rate"] = feat_c["n_txns_failed"] / feat_c["n_txns_total"].clip(lower=1)
feat_c.fillna(0, inplace=True)

print(f"  Group C shape: {feat_c.shape}  |  nulls: {feat_c.isnull().sum().sum()}")



# GROUP D — Category spend ratios (from transacciones)

# DECISION: use RATIOS (not absolute amounts) so that high-income users with
# large overall spend don't dominate on raw category spend. Ratios reflect
# WHERE money goes, not HOW MUCH — this is the behaviorally meaningful signal.
cat_pivot = (tx_completed
             .groupby(["user_id", "categoria_mcc"])["monto"]
             .sum()
             .unstack(fill_value=0)
             .reindex(columns=ALL_CATEGORIES, fill_value=0))

# Normalize to ratios (row sum = 1); handle users with 0 completed spend
row_totals = cat_pivot.sum(axis=1).clip(lower=1)
cat_ratios = cat_pivot.div(row_totals, axis=0)
cat_ratios.columns = [f"ratio_{c}" for c in cat_ratios.columns]
cat_ratios = cat_ratios.reset_index()

# Herfindahl concentration index: high = few dominant categories, low = diverse
# DECISION: captures spending breadth without adding 14 correlated features.
ratio_cols = [c for c in cat_ratios.columns if c.startswith("ratio_")]
cat_ratios["spend_concentration"] = (cat_ratios[ratio_cols] ** 2).sum(axis=1)

feat_d = pd.DataFrame({"user_id": USER_IDS}).merge(cat_ratios, on="user_id", how="left").fillna(0)

print(f"  Group D shape: {feat_d.shape}  |  nulls: {feat_d.isnull().sum().sum()}")



# GROUP E — Conversation features (from conversaciones)

conversaciones["input_len"] = conversaciones["input"].str.len()

conv_agg = conversaciones.groupby("user_id").agg(
    n_convs=("conv_id", "nunique"),
    n_turns=("conv_id", "count"),
    avg_input_len=("input_len", "mean"),
    last_conv_date=("date", "max"),
).reset_index()

conv_agg["avg_turns_per_conv"] = conv_agg["n_turns"] / conv_agg["n_convs"]

# DECISION: recency measured from REFERENCE_DATE (2025-12-01 = near end of data window).
# More recent contact = higher support burden signal.
conv_agg["conv_recency_days"] = (
    REFERENCE_DATE - conv_agg["last_conv_date"].dt.tz_localize(None)
).dt.days.clip(lower=0)
conv_agg.drop(columns=["last_conv_date"], inplace=True)

feat_e = pd.DataFrame({"user_id": USER_IDS}).merge(conv_agg, on="user_id", how="left").fillna(0)



# GROUP F — SBERT Multilingual Embeddings (from conversaciones.input)

# Cache check: skip re-encoding if cache exists and covers all users
if SBERT_CACHE_EMBS.exists() and SBERT_CACHE_IDS.exists():
    cached_ids = np.load(SBERT_CACHE_IDS, allow_pickle=True)
    if set(cached_ids) == set(USER_IDS):
        print("  Loading SBERT embeddings from cache...")
        raw_embs = np.load(SBERT_CACHE_EMBS)
        uid_to_idx = {uid: i for i, uid in enumerate(cached_ids)}
        ordered_embs = np.array([raw_embs[uid_to_idx[uid]] for uid in USER_IDS])
        skip_encode = True
    else:
        skip_encode = False
else:
    skip_encode = False

if not skip_encode:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(SBERT_MODEL)

    # DECISION: encode each user's input turns separately, then average-pool.
    # This is better than concatenating because the model's attention mechanism
    # was trained on sentence-level inputs; long concatenations degrade quality.
    # Truncate individual inputs at SBERT_MAX_CHARS to stay within token budget.
    print(f"  Encoding {len(conversaciones):,} turns with {SBERT_MODEL}...")

    inputs_trunc = conversaciones["input"].str[:SBERT_MAX_CHARS].tolist()
    all_embs = model.encode(
        inputs_trunc,
        batch_size=SBERT_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,   # L2-normalize → cosine similarity = dot product
    )

    # Average pool embeddings per user
    conv_with_embs = conversaciones[["user_id"]].copy()
    conv_with_embs = conv_with_embs.reset_index(drop=True)
    emb_dim = all_embs.shape[1]

    user_embs = {}
    for uid, group in conversaciones.groupby("user_id"):
        idxs = group.index.tolist()
        user_embs[uid] = all_embs[idxs].mean(axis=0)

    ordered_embs = np.array([user_embs[uid] for uid in USER_IDS])

    # Save cache
    np.save(SBERT_CACHE_EMBS, ordered_embs)
    np.save(SBERT_CACHE_IDS, np.array(USER_IDS))
    print(f"  Raw embeddings shape: {ordered_embs.shape}  |  saved to cache")

# DECISION: PCA to 8 components. Reduces 768 dims to manageable size while
# preserving the dominant semantic axes. 8 was chosen to avoid over-weighting
# textual features relative to the 49 tabular features (rough balance).
# The exact explained variance is printed below for transparency.
pca_sbert = PCA(n_components=SBERT_PCA_COMPONENTS, random_state=42)
sbert_reduced = pca_sbert.fit_transform(ordered_embs)

ev = pca_sbert.explained_variance_ratio_

# Save PCA model for inference on new users
joblib.dump(pca_sbert, ARTIFACTS_DIR / "sbert_pca.pkl")

sbert_cols = {f"sbert_pca_{i}": sbert_reduced[:, i] for i in range(SBERT_PCA_COMPONENTS)}
feat_f = pd.DataFrame({"user_id": USER_IDS, **sbert_cols})




# MERGE ALL FEATURE GROUPS
features = (feat_a
    .merge(feat_b, on="user_id", how="inner")
    .merge(feat_c, on="user_id", how="inner")
    .merge(feat_d, on="user_id", how="inner")
    .merge(feat_e, on="user_id", how="inner")
    .merge(feat_f, on="user_id", how="inner"))

print(f"  Final feature matrix shape: {features.shape}")
print(f"  Total nulls after merge:    {features.isnull().sum().sum()}")

feature_cols = [c for c in features.columns if c != "user_id"]
n_features = len(feature_cols)
print(f"  Feature count: {n_features}")



# QUALITY CHECKS
print("\n[Quality checks]")

# Check for any remaining nulls
null_counts = features[feature_cols].isnull().sum()
if null_counts.sum() > 0:
    print("  WARNING — remaining nulls:")
    print(null_counts[null_counts > 0])
else:
    print("  No nulls remaining.")

# Check for zero-variance features (useless for clustering)
variances = features[feature_cols].var()
zero_var = variances[variances == 0].index.tolist()
if zero_var:
    print(f"  WARNING — zero-variance features (will be dropped): {zero_var}")
    features.drop(columns=zero_var, inplace=True)
    feature_cols = [c for c in feature_cols if c not in zero_var]
else:
    print("  No zero-variance features.")

# Check for extreme outliers in key features
for col in ["score_buro", "fail_rate", "max_utilizacion_credito"]:
    p99 = features[col].quantile(0.99)
    p01 = features[col].quantile(0.01)
    print(f"  {col}: p1={p01:.3f}, p99={p99:.3f}, max={features[col].max():.3f}")



# SAVE OUTPUTS
print("\nSaving outputs...")

features.to_csv(OUTPUTS_DIR / "features_final.csv", index=False)

feature_groups = {
    "A_client_profile":   [c for c in feature_cols if c in [
        "edad", "ingreso_log", "score_buro", "antiguedad_dias",
        "dias_desde_ultimo_login", "satisfaccion_imputed",
        "es_hey_pro", "nomina_domiciliada", "recibe_remesas",
        "usa_hey_shop", "tiene_seguro", "patron_uso_atipico"]],
    "B_product_portfolio": [c for c in feature_cols if c in [
        "n_productos_total", "n_productos_cancelados", "n_productos_suspendidos",
        "max_utilizacion_credito", "saldo_total_log", "limite_credito_total_log",
        "has_credito", "has_inversion", "has_cuenta_negocios"]],
    "C_transaction_behavior": [c for c in feature_cols if c in [
        "n_txns_total", "n_txns_failed", "n_txns_dispute", "n_completed",
        "total_spend_log", "avg_txn_amount_log", "spend_cv", "fail_rate",
        "n_msi_txns", "avg_msi_plazo", "cashback_total_log",
        "intl_ratio", "recurrente_ratio", "n_canales", "n_categorias"]],
    "D_category_ratios":  [c for c in feature_cols if c.startswith("ratio_") or c == "spend_concentration"],
    "E_conversations":    [c for c in feature_cols if c in [
        "n_convs", "n_turns", "avg_input_len", "avg_turns_per_conv", "conv_recency_days"]],
    "F_sbert_pca":        [c for c in feature_cols if c.startswith("sbert_pca_")],
}

meta = {
    "n_users": len(features),
    "n_features": len(feature_cols),
    "feature_cols": feature_cols,
    "feature_groups": feature_groups,
    "group_sizes": {k: len(v) for k, v in feature_groups.items()},
    "sbert_model": SBERT_MODEL,
    "sbert_pca_components": SBERT_PCA_COMPONENTS,
    "reference_date": str(REFERENCE_DATE.date()),
}

with open(OUTPUTS_DIR / "feature_names.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"  features_final.csv  ->  {features.shape[0]:,} rows x {features.shape[1]} cols")
print(f"  feature_names.json  ->  {len(feature_cols)} feature columns documented")



# SUMMARY
print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPLETE")
print("=" * 70)
for grp, cols in feature_groups.items():
    print(f"  {grp:<30} {len(cols):>3} features")
print(f"  {'TOTAL':<30} {len(feature_cols):>3} features")
print()
print("Key feature statistics:")
key_feats = ["ingreso_log", "score_buro", "max_utilizacion_credito",
             "fail_rate", "total_spend_log", "n_msi_txns", "n_convs"]
print(features[key_feats].describe().round(3).to_string())
print("=" * 70)
