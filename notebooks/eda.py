from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/raw")

print("=" * 70)
print("PROJECT 20 - M5 DEMAND EDA")
print("=" * 70)


# ============================================================
# 1. LOAD ITEM/STORE IDENTIFIERS
# ============================================================

print("\n[1] LOADING ITEM/STORE INFORMATION")
print("-" * 70)

identifier_columns = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id"
]

sales_ids = pd.read_csv(
    DATA_DIR / "sales_train_validation.csv",
    usecols=identifier_columns
)

print(f"Total item-store series: {len(sales_ids):,}")
print(f"Unique products: {sales_ids['item_id'].nunique():,}")
print(f"Unique stores: {sales_ids['store_id'].nunique():,}")
print(f"Unique categories: {sales_ids['cat_id'].nunique():,}")


# ============================================================
# 2. LOAD DAILY SALES
# ============================================================

print("\n[2] LOADING DAILY SALES")
print("-" * 70)

sales = pd.read_csv(
    DATA_DIR / "sales_train_validation.csv"
)

daily_columns = [
    col for col in sales.columns
    if col.startswith("d_")
]

print(f"Daily columns: {len(daily_columns):,}")


# ============================================================
# 3. BASIC DEMAND STATISTICS
# ============================================================

print("\n[3] CALCULATING DEMAND STATISTICS")
print("-" * 70)

sales["total_demand"] = sales[daily_columns].sum(axis=1)

sales["average_daily_demand"] = (
    sales[daily_columns].mean(axis=1)
)

sales["demand_std"] = (
    sales[daily_columns].std(axis=1)
)

sales["zero_demand_days"] = (
    (sales[daily_columns] == 0).sum(axis=1)
)

sales["zero_demand_ratio"] = (
    sales["zero_demand_days"] / len(daily_columns)
)

sales["nonzero_days"] = (
    len(daily_columns) - sales["zero_demand_days"]
)


# ============================================================
# 4. DEMAND CLASSIFICATION
# ============================================================

print("\n[4] CLASSIFYING DEMAND")
print("-" * 70)

# High-volume:
# top 10% by average daily demand

high_threshold = sales["average_daily_demand"].quantile(0.90)

# Medium-volume:
# middle 40% approximately

medium_low = sales["average_daily_demand"].quantile(0.30)
medium_high = sales["average_daily_demand"].quantile(0.70)

# Intermittent:
# at least 50% of days have zero demand

sales["demand_type"] = "medium"

sales.loc[
    sales["average_daily_demand"] >= high_threshold,
    "demand_type"
] = "high_volume"

sales.loc[
    sales["zero_demand_ratio"] >= 0.50,
    "demand_type"
] = "intermittent"


# ============================================================
# 5. SUMMARY
# ============================================================

print("\nDemand type distribution:")

print(
    sales["demand_type"]
    .value_counts()
    .to_string()
)


# ============================================================
# 6. HIGHEST-DEMAND PRODUCTS
# ============================================================

print("\n" + "=" * 70)
print("[5] TOP 20 HIGH-VOLUME ITEM-STORE SERIES")
print("-" * 70)

top_high = (
    sales[
        [
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "average_daily_demand",
            "total_demand",
            "zero_demand_ratio"
        ]
    ]
    .sort_values(
        "average_daily_demand",
        ascending=False
    )
    .head(20)
)

print(
    top_high.to_string(index=False)
)


# ============================================================
# 7. MEDIUM-DEMAND PRODUCTS
# ============================================================

print("\n" + "=" * 70)
print("[6] SAMPLE MEDIUM-VOLUME SERIES")
print("-" * 70)

medium = sales[
    sales["demand_type"] == "medium"
].copy()

medium_sample = medium.sample(
    min(20, len(medium)),
    random_state=42
)

print(
    medium_sample[
        [
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "average_daily_demand",
            "total_demand",
            "zero_demand_ratio"
        ]
    ].to_string(index=False)
)


# ============================================================
# 8. INTERMITTENT DEMAND
# ============================================================

print("\n" + "=" * 70)
print("[7] TOP INTERMITTENT-DEMAND SERIES")
print("-" * 70)

intermittent = (
    sales[
        sales["demand_type"] == "intermittent"
    ]
    .sort_values(
        "zero_demand_ratio",
        ascending=False
    )
    .head(20)
)

print(
    intermittent[
        [
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "average_daily_demand",
            "total_demand",
            "zero_demand_ratio"
        ]
    ].to_string(index=False)
)


# ============================================================
# 9. STORE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("[8] DEMAND BY STORE")
print("-" * 70)

store_summary = (
    sales.groupby("store_id")
    .agg(
        total_demand=("total_demand", "sum"),
        avg_daily_demand=("average_daily_demand", "mean"),
        series_count=("id", "count")
    )
    .sort_values(
        "total_demand",
        ascending=False
    )
)

print(
    store_summary.to_string()
)


# ============================================================
# 10. CATEGORY DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("[9] DEMAND BY CATEGORY")
print("-" * 70)

category_summary = (
    sales.groupby("cat_id")
    .agg(
        total_demand=("total_demand", "sum"),
        avg_daily_demand=("average_daily_demand", "mean"),
        series_count=("id", "count")
    )
    .sort_values(
        "total_demand",
        ascending=False
    )
)

print(
    category_summary.to_string()
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("EDA COMPLETE")
print("=" * 70)