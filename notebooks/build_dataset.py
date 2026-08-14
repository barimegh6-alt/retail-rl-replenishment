from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PROJECT 20 - BUILD RL-READY DATASET
# ============================================================

DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SALES_FILE = DATA_DIR / "sales_train_validation.csv"
CALENDAR_FILE = DATA_DIR / "calendar.csv"
PRICE_FILE = DATA_DIR / "sell_prices.csv"
SELECTED_FILE = DATA_DIR / "selected_series.csv"

OUTPUT_FILE = PROCESSED_DIR / "rl_dataset.csv"


print("=" * 70)
print("PROJECT 20 - BUILD RL-READY DATASET")
print("=" * 70)


# ============================================================
# 1. LOAD SELECTED SERIES
# ============================================================

print("\n[1] LOADING SELECTED SERIES")
print("-" * 70)

selected = pd.read_csv(SELECTED_FILE)

print(f"Selected series: {len(selected)}")

print("\nDemand profiles:")
print(
    selected["demand_profile"]
    .value_counts()
    .to_string()
)

selected_ids = set(
    selected["item_id"] + "_" + selected["store_id"]
)

print("\nSelected item-store IDs:")
for value in sorted(selected_ids):
    print(" ", value)


# ============================================================
# 2. LOAD CALENDAR
# ============================================================

print("\n" + "=" * 70)
print("[2] LOADING CALENDAR")
print("-" * 70)

calendar = pd.read_csv(CALENDAR_FILE)

print(f"Calendar rows: {len(calendar):,}")

calendar["date"] = pd.to_datetime(calendar["date"])

calendar_columns = [
    "d",
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]

calendar = calendar[calendar_columns].copy()

print("Calendar loaded.")


# ============================================================
# 3. PREPARE SALES COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("[3] READING SALES DATA")
print("-" * 70)

# Read only the header first.
sales_header = pd.read_csv(
    SALES_FILE,
    nrows=0
)

daily_columns = [
    column
    for column in sales_header.columns
    if column.startswith("d_")
]

identifier_columns = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
]

print(f"Daily columns: {len(daily_columns):,}")
print(f"Total sales columns: {len(sales_header.columns):,}")


# ============================================================
# 4. PROCESS SALES IN CHUNKS
# ============================================================

print("\nProcessing the 1.2 GB sales file in chunks...")
print("This may take a few minutes.")

use_columns = identifier_columns + daily_columns

chunks = []

chunk_number = 0
rows_found = 0

for chunk in pd.read_csv(
    SALES_FILE,
    usecols=use_columns,
    chunksize=1000
):

    chunk_number += 1

    # Create item-store identifier.
    chunk["series_id"] = (
        chunk["item_id"].astype(str)
        + "_"
        + chunk["store_id"].astype(str)
    )

    # Keep only our 24 selected series.
    chunk = chunk[
        chunk["series_id"].isin(selected_ids)
    ].copy()

    if len(chunk) == 0:
        continue

    rows_found += len(chunk)

    # Convert wide M5 format into long format.
    long_chunk = chunk.melt(
        id_vars=identifier_columns + ["series_id"],
        value_vars=daily_columns,
        var_name="d",
        value_name="demand",
    )

    chunks.append(long_chunk)

    print(
        f"Processed chunk {chunk_number} | "
        f"Selected series found: {len(chunk)}"
    )


# ============================================================
# 5. COMBINE SELECTED SERIES
# ============================================================

print("\n" + "=" * 70)
print("[4] COMBINING SELECTED SALES")
print("-" * 70)

sales_long = pd.concat(
    chunks,
    ignore_index=True
)

print(f"Rows before calendar merge: {len(sales_long):,}")

# Free the chunk list.
del chunks


# ============================================================
# 6. MERGE CALENDAR
# ============================================================

print("\n" + "=" * 70)
print("[5] MERGING CALENDAR DATA")
print("-" * 70)

sales_long = sales_long.merge(
    calendar,
    on="d",
    how="left"
)

print("Calendar merge complete.")


# ============================================================
# 7. ADD SNAP FEATURE
# ============================================================

print("\n" + "=" * 70)
print("[6] CREATING SNAP FEATURE")
print("-" * 70)


def get_snap(row):
    if row["state_id"] == "CA":
        return row["snap_CA"]

    if row["state_id"] == "TX":
        return row["snap_TX"]

    if row["state_id"] == "WI":
        return row["snap_WI"]

    return 0


sales_long["snap"] = sales_long.apply(
    get_snap,
    axis=1
)

print("SNAP feature created.")


# ============================================================
# 8. MERGE SELL PRICES
# ============================================================

print("\n" + "=" * 70)
print("[7] MERGING SELL PRICES")
print("-" * 70)

prices = pd.read_csv(
    PRICE_FILE
)

print(f"Price rows: {len(prices):,}")

sales_long = sales_long.merge(
    prices[
        [
            "store_id",
            "item_id",
            "wm_yr_wk",
            "sell_price",
        ]
    ],
    on=[
        "store_id",
        "item_id",
        "wm_yr_wk",
    ],
    how="left"
)

print("Price merge complete.")


# ============================================================
# 9. PRICE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("[8] CREATING PRICE FEATURES")
print("-" * 70)

sales_long = sales_long.sort_values(
    [
        "series_id",
        "date"
    ]
).reset_index(drop=True)

# Forward-fill prices within each series.
sales_long["sell_price"] = (
    sales_long
    .groupby("series_id")["sell_price"]
    .ffill()
)

# Rolling average price.
sales_long["price_28d_avg"] = (
    sales_long
    .groupby("series_id")["sell_price"]
    .transform(
        lambda x: x.rolling(
            28,
            min_periods=1
        ).mean()
    )
)

# Promotion indicator.
sales_long["promotion"] = (
    sales_long["sell_price"]
    < sales_long["price_28d_avg"] * 0.95
).astype(int)

print("Price features created.")


# ============================================================
# 10. DEMAND FEATURES
# ============================================================

print("\n" + "=" * 70)
print("[9] CREATING DEMAND FEATURES")
print("-" * 70)

grouped_demand = (
    sales_long
    .groupby("series_id")["demand"]
)

# Previous-day demand.
sales_long["lag_1"] = (
    grouped_demand
    .shift(1)
)

# Previous-week demand.
sales_long["lag_7"] = (
    grouped_demand
    .shift(7)
)

# 7-day rolling average.
sales_long["rolling_7d"] = (
    grouped_demand
    .transform(
        lambda x: x.shift(1).rolling(
            7,
            min_periods=1
        ).mean()
    )
)

# 28-day rolling average.
sales_long["rolling_28d"] = (
    grouped_demand
    .transform(
        lambda x: x.shift(1).rolling(
            28,
            min_periods=1
        ).mean()
    )
)

print("Demand features created.")


# ============================================================
# 11. TIME FEATURES
# ============================================================

print("\n" + "=" * 70)
print("[10] CREATING TIME FEATURES")
print("-" * 70)

sales_long["day_of_week"] = (
    sales_long["date"].dt.dayofweek
)

sales_long["is_weekend"] = (
    sales_long["day_of_week"] >= 5
).astype(int)

sales_long["month_number"] = (
    sales_long["date"].dt.month
)

print("Time features created.")


# ============================================================
# 12. EVENT FEATURE
# ============================================================

sales_long["has_event"] = (
    sales_long["event_name_1"].notna()
    | sales_long["event_name_2"].notna()
).astype(int)


# ============================================================
# 13. CLEAN DATA
# ============================================================

print("\n" + "=" * 70)
print("[11] CLEANING DATA")
print("-" * 70)

# The first few observations of each series do not have
# lag-7 / rolling history. We remove those rows from the
# modeling dataset.

before = len(sales_long)

sales_long = sales_long[
    sales_long["lag_7"].notna()
].copy()

print(
    f"Rows removed because of insufficient history: "
    f"{before - len(sales_long):,}"
)

# Missing prices are retained temporarily only if they
# cannot be recovered. Report them.

missing_prices = (
    sales_long["sell_price"].isna().sum()
)

print(
    f"Rows with missing price: {missing_prices:,}"
)


# ============================================================
# 14. SELECT FINAL COLUMNS
# ============================================================

final_columns = [
    "date",
    "d",
    "item_id",
    "dept_id",
    "cat_id",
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
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]


sales_long = sales_long[final_columns]


# ============================================================
# 15. CHRONOLOGICAL SPLIT
# ============================================================

print("\n" + "=" * 70)
print("[12] CREATING CHRONOLOGICAL SPLIT")
print("-" * 70)

unique_dates = sorted(
    sales_long["date"].unique()
)

n_dates = len(unique_dates)

train_end = int(n_dates * 0.70)
validation_end = int(n_dates * 0.85)

train_last_date = unique_dates[train_end - 1]
validation_last_date = unique_dates[validation_end - 1]

sales_long["split"] = "test"

sales_long.loc[
    sales_long["date"] <= train_last_date,
    "split"
] = "train"

sales_long.loc[
    (
        sales_long["date"] > train_last_date
    )
    & (
        sales_long["date"] <= validation_last_date
    ),
    "split"
] = "validation"

print(f"Train ends:      {train_last_date}")
print(f"Validation ends: {validation_last_date}")
print(f"Test ends:       {unique_dates[-1]}")

print("\nSplit counts:")
print(
    sales_long["split"]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# 16. SAVE
# ============================================================

print("\n" + "=" * 70)
print("[13] SAVING PROCESSED DATASET")
print("=" * 70)

sales_long.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nSaved to:")
print(OUTPUT_FILE)

print(f"\nFinal rows: {len(sales_long):,}")
print(f"Final columns: {len(sales_long.columns):,}")

print("\nSeries count:")
print(
    sales_long["series_id"].nunique()
)

print("\nDate range:")
print(
    sales_long["date"].min(),
    "to",
    sales_long["date"].max()
)

print("\n" + "=" * 70)
print("RL DATASET BUILD COMPLETE")
print("=" * 70)