from pathlib import Path
import pandas as pd
import numpy as np

DATA_FILE = Path("data/processed/rl_dataset.csv")

print("=" * 70)
print("PROJECT 20 - RL DATASET VALIDATION")
print("=" * 70)

# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1] LOADING PROCESSED DATA")
print("-" * 70)

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"])

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")


# ============================================================
# 2. REQUIRED COLUMNS
# ============================================================

print("\n[2] CHECKING REQUIRED COLUMNS")
print("-" * 70)

required_columns = [
    "date",
    "item_id",
    "store_id",
    "state_id",
    "series_id",
    "demand",
    "sell_price",
    "price_28d_avg",
    "promotion",
    "lag_1",
    "lag_7",
    "rolling_7d",
    "rolling_28d",
    "day_of_week",
    "is_weekend",
    "month_number",
    "has_event",
    "snap",
    "split",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    print("MISSING COLUMNS:")
    print(missing_columns)
else:
    print("All required columns present.")


# ============================================================
# 3. SERIES CHECK
# ============================================================

print("\n[3] SERIES CHECK")
print("-" * 70)

print(
    f"Unique series: {df['series_id'].nunique()}"
)

print("\nRows per series:")
print(
    df.groupby("series_id")
    .size()
    .describe()
    .to_string()
)


# ============================================================
# 4. DUPLICATE CHECK
# ============================================================

print("\n[4] DUPLICATE CHECK")
print("-" * 70)

duplicates = df.duplicated(
    subset=["series_id", "date"]
).sum()

print(f"Duplicate series-date rows: {duplicates}")


# ============================================================
# 5. DEMAND CHECK
# ============================================================

print("\n[5] DEMAND CHECK")
print("-" * 70)

print(f"Minimum demand: {df['demand'].min()}")
print(f"Maximum demand: {df['demand'].max()}")
print(f"Average demand: {df['demand'].mean():.4f}")

negative_demand = (
    df["demand"] < 0
).sum()

print(f"Negative demand values: {negative_demand}")


# ============================================================
# 6. PRICE CHECK
# ============================================================

print("\n[6] PRICE CHECK")
print("-" * 70)

missing_price = df["sell_price"].isna().sum()

print(
    f"Missing sell prices: {missing_price:,} "
    f"({missing_price / len(df) * 100:.2f}%)"
)

print(
    f"Minimum price: {df['sell_price'].min()}"
)

print(
    f"Maximum price: {df['sell_price'].max()}"
)


# ============================================================
# 7. FEATURE MISSING VALUES
# ============================================================

print("\n[7] FEATURE MISSING VALUES")
print("-" * 70)

feature_columns = [
    "lag_1",
    "lag_7",
    "rolling_7d",
    "rolling_28d",
    "price_28d_avg",
]

missing_features = df[feature_columns].isna().sum()

print(
    missing_features.to_string()
)


# ============================================================
# 8. SPLIT CHECK
# ============================================================

print("\n[8] TRAIN / VALIDATION / TEST SPLIT")
print("-" * 70)

print(
    df["split"]
    .value_counts()
    .to_string()
)

print("\nDate range by split:")

split_dates = (
    df.groupby("split")["date"]
    .agg(["min", "max"])
)

print(
    split_dates.to_string()
)


# ============================================================
# 9. CATEGORY DISTRIBUTION
# ============================================================

print("\n[9] CATEGORY DISTRIBUTION")
print("-" * 70)

print(
    df["cat_id"]
    .value_counts()
    .to_string()
)


# ============================================================
# 10. STORE DISTRIBUTION
# ============================================================

print("\n[10] STORE DISTRIBUTION")
print("-" * 70)

print(
    df["store_id"]
    .value_counts()
    .to_string()
)


# ============================================================
# 11. FINAL QUALITY SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DATASET QUALITY SUMMARY")
print("=" * 70)

checks = {
    "24 series": df["series_id"].nunique() == 24,
    "No duplicate series-date rows": duplicates == 0,
    "No negative demand": negative_demand == 0,
    "Required columns present": len(missing_columns) == 0,
    "Three splits present": set(df["split"]) == {
        "train",
        "validation",
        "test",
    },
}

for name, result in checks.items():
    status = "PASS" if result else "FAIL"
    print(f"{status}: {name}")


print("\n" + "=" * 70)
print("VALIDATION COMPLETE")
print("=" * 70)