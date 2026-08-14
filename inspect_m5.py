from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")

print("=" * 70)
print("PROJECT 20 - M5 DATASET INSPECTION")
print("=" * 70)

# ============================================================
# 1. CALENDAR
# ============================================================

print("\n[1] CALENDAR DATA")
print("-" * 70)

calendar = pd.read_csv(DATA_DIR / "calendar.csv")

print(f"Rows: {len(calendar):,}")
print(f"Columns: {len(calendar.columns)}")

print("\nColumns:")
print(calendar.columns.tolist())

print("\nFirst 5 rows:")
print(calendar.head().to_string(index=False))

print("\nMissing values:")
print(calendar.isnull().sum().to_string())


# ============================================================
# 2. SELL PRICES
# ============================================================

print("\n" + "=" * 70)
print("[2] SELL PRICE DATA")
print("-" * 70)

prices = pd.read_csv(DATA_DIR / "sell_prices.csv")

print(f"Rows: {len(prices):,}")
print(f"Columns: {len(prices.columns)}")

print("\nColumns:")
print(prices.columns.tolist())

print("\nFirst 5 rows:")
print(prices.head().to_string(index=False))

print("\nUnique stores:")
print(prices["store_id"].nunique())

print("\nUnique items:")
print(prices["item_id"].nunique())

print("\nUnique weeks:")
print(prices["wm_yr_wk"].nunique())


# ============================================================
# 3. SALES HEADER
# ============================================================

print("\n" + "=" * 70)
print("[3] SALES DATA STRUCTURE")
print("-" * 70)

sales_header = pd.read_csv(
    DATA_DIR / "sales_train_validation.csv",
    nrows=0
)

print(f"Total columns: {len(sales_header.columns):,}")

identifier_columns = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id"
]

print("\nIdentifier columns:")
print(identifier_columns)

print("\nFirst 10 column names:")
print(sales_header.columns[:10].tolist())

print("\nLast 10 column names:")
print(sales_header.columns[-10:].tolist())

daily_columns = [
    column
    for column in sales_header.columns
    if column.startswith("d_")
]

print(f"\nTotal daily sales columns: {len(daily_columns):,}")

print(f"First sales day: {daily_columns[0]}")
print(f"Last sales day: {daily_columns[-1]}")


# ============================================================
# 4. SAMPLE SALES RECORDS
# ============================================================

print("\n" + "=" * 70)
print("[4] SAMPLE SALES RECORDS")
print("-" * 70)

sales_sample = pd.read_csv(
    DATA_DIR / "sales_train_validation.csv",
    nrows=5
)

print("\nProduct/store information:")
print(
    sales_sample[identifier_columns].to_string(index=False)
)

print("\nFirst 10 days of sales:")
print(
    sales_sample[
        identifier_columns + daily_columns[:10]
    ].to_string(index=False)
)


# ============================================================
# 5. FULL DATASET IDENTIFIERS
# ============================================================

print("\n" + "=" * 70)
print("[5] FULL DATASET IDENTIFIERS")
print("-" * 70)

identifier_columns = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id"
]

print("Reading only identifier columns from the full sales file...")
print("This may take a little while because the source file is ~1.2 GB.")

sales_identifiers = pd.read_csv(
    DATA_DIR / "sales_train_validation.csv",
    usecols=identifier_columns
)

print(f"\nTotal item-store records: {len(sales_identifiers):,}")

print(
    f"Unique products/items: "
    f"{sales_identifiers['item_id'].nunique():,}"
)

print(
    f"Unique departments: "
    f"{sales_identifiers['dept_id'].nunique():,}"
)

print(
    f"Unique categories: "
    f"{sales_identifiers['cat_id'].nunique():,}"
)

print(
    f"Unique stores: "
    f"{sales_identifiers['store_id'].nunique():,}"
)

print(
    f"Unique states: "
    f"{sales_identifiers['state_id'].nunique():,}"
)

print("\nCategories:")
print(
    sales_identifiers["cat_id"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nStores:")
print(
    sales_identifiers["store_id"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nStates:")
print(
    sales_identifiers["state_id"]
    .value_counts()
    .sort_index()
    .to_string()
)