#%%
import os
from pathlib import Path

MPL_DIR = Path("data/.mplconfig")
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR.resolve()))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data as prep

#%%
# ===== simple settings (change here) =====
TARGET_COL = "Цена в долларах"
OUTPUT_DIR = Path("data/eda")
TOP_MISSING = 20
TOP_CORR = 15
MAX_SCATTER_POINTS = 5000
TOP_CATEGORY_VALUES = 10
# ========================================

#%%
train_features = prep.train_features.copy()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#%%
# 1) базовая информация
summary_lines = [
    f"Rows: {len(train_features)}",
    f"Columns: {train_features.shape[1]}",
    f"Target column: {TARGET_COL}",
    f"Target missing: {int(train_features[TARGET_COL].isna().sum()) if TARGET_COL in train_features.columns else 'N/A'}",
]
(OUTPUT_DIR / "eda_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

#%%
# 2) пропуски (таблица + график)
missing_stats = pd.DataFrame(
    {
        "missing_count": train_features.isna().sum(),
        "missing_pct": train_features.isna().mean() * 100,
    }
).sort_values("missing_pct", ascending=False)
missing_stats.to_csv(OUTPUT_DIR / "missing_stats.csv")

missing_top = missing_stats.head(TOP_MISSING).sort_values("missing_pct", ascending=True)
plt.figure(figsize=(12, 8))
plt.barh(missing_top.index.astype(str), missing_top["missing_pct"], color="#5B8FF9")
plt.xlabel("Missing, %")
plt.title(f"Top {TOP_MISSING} features by missing ratio")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "missing_top.png", dpi=140)
plt.close()

#%%
# 3) распределение целевой переменной (обычное + log1p)
if TARGET_COL in train_features.columns:
    target = pd.to_numeric(train_features[TARGET_COL], errors="coerce").dropna()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(target, bins=60, color="#5AD8A6", edgecolor="white")
    axes[0].set_title("Target distribution")
    axes[0].set_xlabel(TARGET_COL)

    axes[1].hist(np.log1p(target), bins=60, color="#F6BD16", edgecolor="white")
    axes[1].set_title("log1p(target) distribution")
    axes[1].set_xlabel(f"log1p({TARGET_COL})")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=140)
    plt.close()

#%%
# 4) числовая статистика
num_df = train_features.select_dtypes(include=[np.number])
num_df.describe().T.to_csv(OUTPUT_DIR / "numeric_describe.csv")

#%%
# 5) корреляции с target (только числовые)
if TARGET_COL in num_df.columns:
    corr_to_target = (
        num_df.corr(numeric_only=True)[TARGET_COL]
        .drop(labels=[TARGET_COL], errors="ignore")
        .dropna()
    )
    corr_to_target = corr_to_target.reindex(corr_to_target.abs().sort_values(ascending=False).head(TOP_CORR).index)
    corr_to_target.to_csv(OUTPUT_DIR / "target_correlations.csv", header=["corr"])

    plt.figure(figsize=(12, 6))
    colors = ["#5B8FF9" if value >= 0 else "#F4664A" for value in corr_to_target.values]
    plt.bar(corr_to_target.index.astype(str), corr_to_target.values, color=colors)
    plt.xticks(rotation=60, ha="right")
    plt.ylabel("Correlation with target")
    plt.title(f"Top {TOP_CORR} numeric correlations with {TARGET_COL}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_correlations.png", dpi=140)
    plt.close()

#%%
# 6) scatter: Возраст vs Цена
if {"Возраст", TARGET_COL}.issubset(train_features.columns):
    age_price = train_features[["Возраст", TARGET_COL]].dropna()
    if len(age_price) > MAX_SCATTER_POINTS:
        age_price = age_price.sample(MAX_SCATTER_POINTS, random_state=42)

    plt.figure(figsize=(8, 6))
    plt.scatter(age_price["Возраст"], age_price[TARGET_COL], s=10, alpha=0.25, color="#5B8FF9")
    plt.xlabel("Возраст")
    plt.ylabel(TARGET_COL)
    plt.title("Возраст vs Цена")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "age_vs_price.png", dpi=140)
    plt.close()

#%%
# 7) scatter: Пробег vs Цена
if {"Пробег", TARGET_COL}.issubset(train_features.columns):
    mileage_price = train_features[["Пробег", TARGET_COL]].dropna()
    if len(mileage_price) > MAX_SCATTER_POINTS:
        mileage_price = mileage_price.sample(MAX_SCATTER_POINTS, random_state=42)

    plt.figure(figsize=(8, 6))
    plt.scatter(mileage_price["Пробег"], mileage_price[TARGET_COL], s=10, alpha=0.25, color="#36CFC9")
    plt.xlabel("Пробег")
    plt.ylabel(TARGET_COL)
    plt.title("Пробег vs Цена")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mileage_vs_price.png", dpi=140)
    plt.close()

#%%
# 8) boxplot: цена по топ-категориям
if {"Категория", TARGET_COL}.issubset(train_features.columns):
    top_values = train_features["Категория"].value_counts().head(TOP_CATEGORY_VALUES).index
    cat_df = train_features[train_features["Категория"].isin(top_values)][["Категория", TARGET_COL]].dropna()

    if not cat_df.empty:
        plt.figure(figsize=(12, 6))
        cat_df.boxplot(column=TARGET_COL, by="Категория", rot=45)
        plt.suptitle("")
        plt.title("Цена по топ-категориям")
        plt.xlabel("Категория")
        plt.ylabel(TARGET_COL)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "category_boxplot.png", dpi=140)
        plt.close()

#%%
print(f"EDA saved to: {OUTPUT_DIR.resolve()}")
