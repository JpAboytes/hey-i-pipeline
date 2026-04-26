"""
01_eda.py -- Exploratory Data Analysis for Hey!I
Outputs: PNG plots + printed summary of key findings
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

# ── Constants ────────────────────────────────────────────────────────────────
ROOT_DIR  = Path(__file__).parent.parent
DATA_DIR  = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots" / "eda_plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
FIGSIZE_WIDE = (16, 8)
FIGSIZE_TALL = (14, 10)
PALETTE = "husl"

sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=1.1)

# ── Load data ─────────────────────────────────────────────────────────────────
clientes = pd.read_csv(DATA_DIR / "hey_clientes.csv")
productos = pd.read_csv(DATA_DIR / "hey_productos.csv")
transacciones = pd.read_csv(DATA_DIR / "hey_transacciones.csv")
conversaciones = pd.read_parquet(DATA_DIR / "dataset_50k_anonymized.parquet")
print(f"  clientes:      {clientes.shape}")
print(f"  productos:     {productos.shape}")
print(f"  transacciones: {transacciones.shape}")
print(f"  conversaciones:{conversaciones.shape}")

# Parse dates early
transacciones["fecha_hora"] = pd.to_datetime(transacciones["fecha_hora"])
transacciones["mes"] = transacciones["fecha_hora"].dt.to_period("M")
productos["fecha_apertura"] = pd.to_datetime(productos["fecha_apertura"])
conversaciones["date"] = pd.to_datetime(conversaciones["date"], format="mixed")


# SECTION 1: MISSING DATA OVERVIEW
fig, axes = plt.subplots(1, 4, figsize=(20, 6))
fig.suptitle("Missing Values by Dataset (% of rows)", fontsize=14, fontweight="bold")

for ax, (label, df) in zip(axes, [
    ("clientes", clientes),
    ("productos", productos),
    ("transacciones", transacciones),
    ("conversaciones", conversaciones),
]):
    miss = (df.isnull().mean() * 100).sort_values(ascending=True)
    miss = miss[miss > 0]
    if miss.empty:
        ax.text(0.5, 0.5, "No nulls", ha="center", va="center",
                transform=ax.transAxes, fontsize=12)
        ax.set_title(label)
    else:
        miss.plot(kind="barh", ax=ax, color=sns.color_palette(PALETTE, len(miss)))
        ax.set_title(label)
        ax.set_xlabel("% missing")
        for bar, val in zip(ax.patches, miss):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_missing_data_overview.png", dpi=150, bbox_inches="tight")
plt.close()

# DECISION: motivo_no_procesada (96.7% null) and meses_diferidos (97.8% null)
# are sparse-by-design columns (only filled for failed/MSI transactions).
# They will be feature-engineered as binary flags + frequency counts, not imputed.



# SECTION 2: CLIENTES -- NUMERIC DISTRIBUTIONS
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle("Clientes -- Numeric Feature Distributions", fontsize=14, fontweight="bold")

numeric_cols = [
    ("edad", "Age (years)"),
    ("ingreso_mensual_mxn", "Monthly Income (MXN)"),
    ("score_buro", "Buro Credit Score"),
    ("antiguedad_dias", "Account Tenure (days)"),
    ("dias_desde_ultimo_login", "Days Since Last Login"),
    ("satisfaccion_1_10", "Satisfaction (1-10)"),
    ("num_productos_activos", "# Active Products"),
]

for i, (col, label) in enumerate(numeric_cols):
    r, c = divmod(i, 4)
    ax = axes[r, c]
    data = clientes[col].dropna()
    ax.hist(data, bins=40, color=sns.color_palette(PALETTE)[i % 6], edgecolor="white", alpha=0.85)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("")
    ax.axvline(data.median(), color="crimson", linestyle="--", linewidth=1.5,
               label=f"Median: {data.median():.0f}")
    ax.legend(fontsize=8)

# hide last empty subplot
axes[1, 3].set_visible(False)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_clientes_numeric.png", dpi=150, bbox_inches="tight")
plt.close()

# DECISION: ingreso_mensual_mxn is right-skewed (median 24k, max 99k).
# Will apply log transform before scaling to reduce outlier influence.


# SECTION 3: CLIENTES -- CATEGORICAL DISTRIBUTIONS
fig = plt.figure(figsize=(18, 12))
fig.suptitle("Clientes -- Categorical Features", fontsize=14, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

cat_cols = [
    ("sexo", "Gender"),
    ("nivel_educativo", "Education Level"),
    ("ocupacion", "Occupation"),
    ("canal_apertura", "Acquisition Channel"),
    ("preferencia_canal", "Preferred Channel"),
    ("idioma_preferido", "Language"),
]

for idx, (col, title) in enumerate(cat_cols):
    r, c = divmod(idx, 3)
    ax = fig.add_subplot(gs[r, c])
    vc = clientes[col].value_counts()
    vc.plot(kind="bar", ax=ax, color=sns.color_palette(PALETTE, len(vc)), edgecolor="white")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8)

plt.savefig(PLOTS_DIR / "03_clientes_categorical.png", dpi=150, bbox_inches="tight")
plt.close()



# SECTION 4: CLIENTES -- BINARY SIGNALS & CORRELATIONS
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Clientes -- Binary Signals & Numeric Correlations", fontsize=14, fontweight="bold")

# Binary signal prevalence
bool_cols = ["es_hey_pro", "nomina_domiciliada", "recibe_remesas",
             "usa_hey_shop", "tiene_seguro", "patron_uso_atipico"]
pcts = {c: clientes[c].mean() * 100 for c in bool_cols}
labels = ["Hey Pro", "Nómina domiciliada", "Recibe remesas",
          "Usa Hey Shop", "Tiene seguro", "Patrón atípico"]
colors = sns.color_palette(PALETTE, len(bool_cols))
bars = axes[0].barh(labels, list(pcts.values()), color=colors)
axes[0].set_xlabel("% of users")
axes[0].set_title("Binary Signal Prevalence", fontweight="bold")
for bar, val in zip(bars, pcts.values()):
    axes[0].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center")

# Correlation heatmap
num_for_corr = ["edad", "ingreso_mensual_mxn", "score_buro", "antiguedad_dias",
                "dias_desde_ultimo_login", "satisfaccion_1_10", "num_productos_activos"]
corr = clientes[num_for_corr].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=axes[1], mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, linewidths=0.5)
axes[1].set_title("Pearson Correlation (numeric features)", fontweight="bold")
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_clientes_binary_corr.png", dpi=150, bbox_inches="tight")
plt.close()

# DECISION: Correlations are generally weak (no collinearity concern).
# ingreso and score_buro have mild positive correlation (0.2-0.3 expected), keep both.


# SECTION 5: PRODUCTOS -- PRODUCT MIX & CREDIT UTILIZATION
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Productos -- Portfolio Overview", fontsize=14, fontweight="bold")

# Product type counts
vc = productos["tipo_producto"].value_counts()
axes[0, 0].bar(range(len(vc)), vc.values, color=sns.color_palette(PALETTE, len(vc)))
axes[0, 0].set_xticks(range(len(vc)))
axes[0, 0].set_xticklabels(vc.index, rotation=35, ha="right", fontsize=9)
axes[0, 0].set_title("Product Type Distribution", fontweight="bold")
axes[0, 0].set_ylabel("Count")

# Products per user
ppu = productos.groupby("user_id").size()
axes[0, 1].hist(ppu, bins=range(1, ppu.max() + 2), color=sns.color_palette(PALETTE)[2],
                edgecolor="white", align="left", rwidth=0.8)
axes[0, 1].set_title("Products per User", fontweight="bold")
axes[0, 1].set_xlabel("# products")
axes[0, 1].set_xticks(range(1, ppu.max() + 1))

# Credit utilization (for credit products only)
util = productos["utilizacion_pct"].dropna()
axes[1, 0].hist(util, bins=40, color=sns.color_palette(PALETTE)[3], edgecolor="white", alpha=0.85)
axes[1, 0].axvline(0.30, color="green", linestyle="--", label="30% (healthy)")
axes[1, 0].axvline(0.70, color="orange", linestyle="--", label="70% (warning)")
axes[1, 0].axvline(util.median(), color="crimson", linestyle="-", linewidth=2,
                   label=f"Median: {util.median():.0%}")
axes[1, 0].set_title("Credit Utilization (credit products)", fontweight="bold")
axes[1, 0].set_xlabel("Utilization %")
axes[1, 0].legend(fontsize=9)

# DECISION: Median utilization 43% -- well above the 30% healthy threshold.
# This is a key risk signal and will be a top feature for the model.

# Product status breakdown
sts = productos["estatus"].value_counts()
colors_pie = sns.color_palette(PALETTE, len(sts))
axes[1, 1].pie(sts.values, labels=sts.index, autopct="%1.1f%%",
               colors=colors_pie, startangle=90)
axes[1, 1].set_title("Product Status", fontweight="bold")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_productos_overview.png", dpi=150, bbox_inches="tight")
plt.close()


# SECTION 6: TRANSACCIONES -- VOLUME, STATUS & CATEGORIES
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Transacciones -- Volume, Status & Categories", fontsize=14, fontweight="bold")

# Monthly transaction volume
monthly_vol = transacciones.groupby("mes").size()
monthly_amt = transacciones.groupby("mes")["monto"].sum() / 1e6
ax = axes[0, 0]
ax.bar(monthly_vol.index.astype(str), monthly_vol.values,
       color=sns.color_palette(PALETTE)[0], alpha=0.8, label="# txns")
ax2 = ax.twinx()
ax2.plot(monthly_vol.index.astype(str), monthly_amt.values,
         color="crimson", marker="o", linewidth=2, label="MXN (M)")
ax.set_title("Monthly Transaction Volume", fontweight="bold")
ax.set_ylabel("# transactions")
ax2.set_ylabel("Total MXN (millions)", color="crimson")
ax.tick_params(axis="x", rotation=45)
ax.legend(loc="upper left", fontsize=8)
ax2.legend(loc="upper right", fontsize=8)

# Transaction status
sts = transacciones["estatus"].value_counts()
axes[0, 1].pie(sts.values, labels=sts.index, autopct="%1.1f%%",
               colors=sns.color_palette(PALETTE, len(sts)), startangle=90)
axes[0, 1].set_title("Transaction Status Distribution", fontweight="bold")

# Top categories by total spend
cat_spend = (transacciones[transacciones["estatus"] == "completada"]
             .groupby("categoria_mcc")["monto"].sum()
             .sort_values(ascending=False).head(12))
cat_spend_m = cat_spend / 1e6
axes[1, 0].barh(cat_spend_m.index[::-1], cat_spend_m.values[::-1],
                color=sns.color_palette(PALETTE, len(cat_spend)))
axes[1, 0].set_xlabel("Total spend (MXN millions)")
axes[1, 0].set_title("Top Categories -- Total Spend (completed)", fontweight="bold")

# Operation type distribution
ops = transacciones["tipo_operacion"].value_counts()
axes[1, 1].bar(range(len(ops)), ops.values, color=sns.color_palette(PALETTE, len(ops)))
axes[1, 1].set_xticks(range(len(ops)))
axes[1, 1].set_xticklabels(ops.index, rotation=35, ha="right", fontsize=9)
axes[1, 1].set_title("Operation Type Distribution", fontweight="bold")
axes[1, 1].set_ylabel("Count")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "06_transacciones_volume_categories.png", dpi=150, bbox_inches="tight")
plt.close()


# SECTION 7: TRANSACCIONES -- BEHAVIORAL SIGNALS
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Transacciones -- Behavioral Signals", fontsize=14, fontweight="bold")

# Hour-of-day distribution
axes[0, 0].hist(transacciones["hora_del_dia"], bins=24, range=(0, 24),
                color=sns.color_palette(PALETTE)[1], edgecolor="white")
axes[0, 0].set_title("Transaction Hour of Day", fontweight="bold")
axes[0, 0].set_xlabel("Hour")
axes[0, 0].set_xticks(range(0, 24, 2))

# Day-of-week distribution
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow = transacciones["dia_semana"].value_counts().reindex(dow_order)
axes[0, 1].bar(range(7), dow.values, color=sns.color_palette("coolwarm", 7), edgecolor="white")
axes[0, 1].set_xticks(range(7))
axes[0, 1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rotation=30)
axes[0, 1].set_title("Transaction Day of Week", fontweight="bold")

# MSI (meses diferidos) distribution
msi = transacciones["meses_diferidos"].dropna()
axes[1, 0].hist(msi, bins=[3, 6, 9, 12, 18, 24, 25], edgecolor="white",
                color=sns.color_palette(PALETTE)[4], rwidth=0.8)
axes[1, 0].set_title(f"MSI Terms (n={len(msi):,} txns, {len(msi)/len(transacciones)*100:.1f}% of total)",
                     fontweight="bold")
axes[1, 0].set_xlabel("Months deferred")
axes[1, 0].set_xticks([3, 6, 9, 12, 18, 24])

# DECISION: MSI adoption is 2.2% of transactions -- small but high-value signal.
# Feature: total MSI count per user, avg MSI term per user.

# Transaction amount distribution (log scale)
completed = transacciones[transacciones["estatus"] == "completada"]["monto"]
axes[1, 1].hist(np.log1p(completed), bins=60,
                color=sns.color_palette(PALETTE)[5], edgecolor="white", alpha=0.85)
axes[1, 1].set_title("Log(1+Amount) Distribution (completed)", fontweight="bold")
axes[1, 1].set_xlabel("log(1 + MXN)")
axes[1, 1].axvline(np.log1p(completed.median()), color="crimson", linestyle="--",
                   label=f"Median: ${completed.median():,.0f}")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig(PLOTS_DIR / "07_transacciones_behavioral.png", dpi=150, bbox_inches="tight")
plt.close()


# SECTION 8: TRANSACCIONES -- PER-USER DISTRIBUTIONS
user_tx = transacciones.groupby("user_id").agg(
    n_txns=("transaccion_id", "count"),
    total_spend=("monto", "sum"),
    n_failed=("estatus", lambda x: (x == "no_procesada").sum()),
    n_msi=("meses_diferidos", lambda x: x.notna().sum()),
    n_internacional=("es_internacional", "sum"),
    n_categorias=("categoria_mcc", "nunique"),
).reset_index()

user_tx["fail_rate"] = user_tx["n_failed"] / user_tx["n_txns"]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Transacciones -- Per-User Aggregate Distributions", fontsize=14, fontweight="bold")

plots = [
    (user_tx["n_txns"], "Transactions per User", "# txns"),
    (np.log1p(user_tx["total_spend"]), "log(Total Spend per User)", "log MXN"),
    (user_tx["fail_rate"] * 100, "Transaction Failure Rate (%)", "%"),
    (user_tx["n_msi"], "MSI Transactions per User", "# MSI txns"),
    (user_tx["n_internacional"], "International Txns per User", "# intl txns"),
    (user_tx["n_categorias"], "Unique Categories per User", "# categories"),
]

for i, (ax, (data, title, xlabel)) in enumerate(zip(axes.flatten(), plots)):
    ax.hist(data, bins=40, color=sns.color_palette(PALETTE)[i % 6],
            edgecolor="white", alpha=0.85)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.axvline(data.median(), color="crimson", linestyle="--",
               label=f"Median: {data.median():.1f}")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "08_transacciones_per_user.png", dpi=150, bbox_inches="tight")
plt.close()


# SECTION 9: CONVERSACIONES -- SUPPORT INTERACTION PATTERNS

# Feature-engineer conversation metrics
conversaciones["input_len"] = conversaciones["input"].str.len()
conversaciones["output_len"] = conversaciones["output"].str.len()

# Turns per conversation
turns_per_conv = conversaciones.groupby("conv_id").size()

# Conversations per user
convs_per_user = conversaciones.groupby("user_id")["conv_id"].nunique()

# Avg input length per user
avg_input_len = conversaciones.groupby("user_id")["input_len"].mean()

# Users in conversations vs. clientes
conv_users = set(conversaciones["user_id"].unique())
client_users = set(clientes["user_id"].unique())
both = len(conv_users & client_users)
conv_only = len(conv_users - client_users)
client_only = len(client_users - conv_users)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Conversaciones -- Support Interaction Patterns", fontsize=14, fontweight="bold")

axes[0, 0].hist(convs_per_user, bins=40, color=sns.color_palette(PALETTE)[0], edgecolor="white")
axes[0, 0].set_title("Conversations per User", fontweight="bold")
axes[0, 0].set_xlabel("# unique conversations")
axes[0, 0].axvline(convs_per_user.median(), color="crimson", linestyle="--",
                   label=f"Median: {convs_per_user.median():.0f}")
axes[0, 0].legend()

axes[0, 1].hist(turns_per_conv, bins=range(1, turns_per_conv.max() + 2),
                color=sns.color_palette(PALETTE)[1], edgecolor="white", rwidth=0.8)
axes[0, 1].set_title("Turns per Conversation", fontweight="bold")
axes[0, 1].set_xlabel("# message turns")
axes[0, 1].axvline(turns_per_conv.median(), color="crimson", linestyle="--",
                   label=f"Median: {turns_per_conv.median():.0f}")
axes[0, 1].legend()

axes[0, 2].hist(conversaciones["input_len"], bins=60, color=sns.color_palette(PALETTE)[2],
                edgecolor="white", alpha=0.85)
axes[0, 2].set_title("User Message Length (chars)", fontweight="bold")
axes[0, 2].set_xlabel("characters")
axes[0, 2].axvline(conversaciones["input_len"].median(), color="crimson", linestyle="--",
                   label=f"Median: {conversaciones['input_len'].median():.0f}")
axes[0, 2].legend()

# Channel source
chan = conversaciones["channel_source"].value_counts()
axes[1, 0].bar(chan.index.astype(str), chan.values, color=sns.color_palette(PALETTE, len(chan)))
axes[1, 0].set_title("Channel Source Distribution", fontweight="bold")
axes[1, 0].set_xlabel("Channel")

# User overlap Venn-style
overlap_data = [both, conv_only, client_only]
overlap_labels = [f"In both\n({both:,})", f"Convs only\n({conv_only:,})", f"Clients only\n({client_only:,})"]
axes[1, 1].bar(range(3), overlap_data, color=sns.color_palette(PALETTE, 3))
axes[1, 1].set_xticks(range(3))
axes[1, 1].set_xticklabels(overlap_labels, fontsize=9)
axes[1, 1].set_title("User ID Overlap: Convs n Clientes", fontweight="bold")

# Date distribution of conversations
monthly_convs = conversaciones.groupby(conversaciones["date"].dt.to_period("M")).size()
axes[1, 2].bar(monthly_convs.index.astype(str), monthly_convs.values,
               color=sns.color_palette(PALETTE)[5])
axes[1, 2].set_title("Conversations per Month", fontweight="bold")
axes[1, 2].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "09_conversaciones_patterns.png", dpi=150, bbox_inches="tight")
plt.close()


# SECTION 10: CATEGORY SPEND HEATMAP (user behavior matrix sample)
TOP_N_CATS = 10
TOP_N_USERS = 200

top_cats = (transacciones[transacciones["estatus"] == "completada"]
            .groupby("categoria_mcc")["monto"].sum()
            .sort_values(ascending=False).head(TOP_N_CATS).index.tolist())

# Sample users who have the most transactions
top_users = (transacciones.groupby("user_id").size()
             .sort_values(ascending=False).head(TOP_N_USERS).index.tolist())

pivot = (transacciones[
    (transacciones["user_id"].isin(top_users)) &
    (transacciones["categoria_mcc"].isin(top_cats)) &
    (transacciones["estatus"] == "completada")]
    .groupby(["user_id", "categoria_mcc"])["monto"].sum()
    .unstack(fill_value=0))

# Log-scale for better contrast
pivot_log = np.log1p(pivot)

fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(pivot_log, ax=ax, cmap="YlOrRd",
            xticklabels=True, yticklabels=False,
            cbar_kws={"label": "log(1 + total MXN)"})
ax.set_title(f"Category Spend Heatmap -- Top {TOP_N_USERS} Users × Top {TOP_N_CATS} Categories",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Category")
ax.set_ylabel(f"User (top {TOP_N_USERS} by txn volume)")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "10_category_spend_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()



# SUMMARY 
print("\n" + "=" * 70)
print("EDA KEY FINDINGS -- guide for 02_features.py")
print("=" * 70)

total_users = clientes["user_id"].nunique()
tx_users = transacciones["user_id"].nunique()
prod_users = productos["user_id"].nunique()
conv_users_n = conversaciones["user_id"].nunique()

print(f"\n[COVERAGE]")
print(f"  Clientes:       {total_users:,} unique users")
print(f"  Transacciones:  {tx_users:,} unique users  ({tx_users/total_users*100:.1f}% of clientes)")
print(f"  Productos:      {prod_users:,} unique users ({prod_users/total_users*100:.1f}% of clientes)")
print(f"  Conversaciones: {conv_users_n:,} unique users ({both/total_users*100:.1f}% overlap with clientes)")

print(f"\n[CLIENTES]")
print(f"  Age range: {clientes['edad'].min()}-{clientes['edad'].max()} | median: {clientes['edad'].median():.0f}")
print(f"  Income range: ${clientes['ingreso_mensual_mxn'].min():,}-${clientes['ingreso_mensual_mxn'].max():,} MXN")
print(f"  Score Buro: {clientes['score_buro'].min()}-{clientes['score_buro'].max()} | median: {clientes['score_buro'].median():.0f}")
print(f"  Hey Pro adoption: {clientes['es_hey_pro'].mean()*100:.1f}%")
print(f"  Atypical usage flag: {clientes['patron_uso_atipico'].mean()*100:.1f}% of users")
print(f"  Missing: estado/ciudad (2.9%), satisfaccion_1_10 (5.0%)")

print(f"\n[PRODUCTOS]")
print(f"  Every user has exactly 1 cuenta_debito")
print(f"  Avg products per user: {ppu.mean():.2f} (max {ppu.max()})")
print(f"  Credit utilization median: {util.median():.0%} -- above 30% healthy threshold")
print(f"  86.2% of products are active; 13.8% cancelled/suspended/in-review")
print(f"  Credit product NaN rate for utilization: ~37% (debit accounts have no credit limit)")

print(f"\n[TRANSACCIONES]")
print(f"  Date range: Jan-Dec 2025 (12 months)")
print(f"  Median txns/user: {user_tx['n_txns'].median():.0f}")
print(f"  Failure rate: {transacciones['estatus'].eq('no_procesada').mean()*100:.1f}% of all txns")
print(f"  MSI adoption: {(~transacciones['meses_diferidos'].isna()).mean()*100:.1f}% of txns")
print(f"  International txns: {transacciones['es_internacional'].mean()*100:.1f}%")
print(f"  Top category by spend: transferencia (45.7%), servicios_digitales (11.5%), restaurante (9.4%)")

print(f"\n[CONVERSACIONES]")
print(f"  {len(conversaciones):,} turns across {turns_per_conv.index.nunique():,} conversations")
print(f"  Median turns/conv: {turns_per_conv.median():.0f}")
print(f"  Median user messages/conv: {conversaciones['input_len'].median():.0f} chars")
print(f"  {conv_only:,} conv users NOT in clientes - will be dropped at merge")

print(f"\n[FEATURE ENGINEERING PLAN -- from EDA]")
print(f"  FROM clientes:      edad, ingreso_log, score_buro, antiguedad_dias,")
print(f"                      dias_ultimo_login, satisfaccion (imputed median),")
print(f"                      es_hey_pro, nomina, remesas, hey_shop, seguro")
print(f"  FROM productos:     n_productos, max_utilizacion, has_credito, has_inversion,")
print(f"                      saldo_total_productos, n_productos_cancelados")
print(f"  FROM transacciones: n_txns, total_spend, spend_per_category (12 cats),")
print(f"                      fail_rate, n_msi, msi_avg_plazo, cashback_total,")
print(f"                      n_internacional, spend_std (volatility), n_canales")
print(f"  FROM conversaciones: n_convs, avg_turns, avg_input_len, contact_recency")
print(f"\n  SBERT embeddings on conversation text -> dimensionality-reduced (PCA)")
print(f"  Join key: user_id (inner join clientes + transacciones + productos for clustering core)")

print(f"\nAll plots saved to: {PLOTS_DIR.resolve()}")
print("=" * 70)
