from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")

print("=" * 70)
print("PROJECT 20 - SELECT REPRESENTATIVE ITEM-STORE SERIES")
print("=" * 70)

# ------------------------------------------------------------
# Load identifiers + daily demand
# ------------------------------------------------------------

print("\nLoading sales data...")

sales = pd.read_csv(
    DATA_DIR / "sales_train_validation.csv"
)

daily_columns = [
    c for c in sales.columns
    if c.startswith("d_")
]

print(f"Total series: {len(sales):,}")
print(f"Total days: {len(daily_columns):,}")


# ------------------------------------------------------------
# Demand statistics
# ------------------------------------------------------------

sales["average_daily_demand"] = (
    sales[daily_columns].mean(axis=1)
)

sales["total_demand"] = (
    sales[daily_columns].sum(axis=1)
)

sales["zero_demand_ratio"] = (
    (sales[daily_columns] == 0).sum(axis=1)
    / len(daily_columns)
)


# ------------------------------------------------------------
# 1. HIGH-VOLUME CANDIDATES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("HIGH-VOLUME CANDIDATES")
print("=" * 70)

high = (
    sales
    .sort_values(
        "average_daily_demand",
        ascending=False
    )
    .copy()
)

# Select one strong series from different stores where possible.
high_selected = []

for store in sales["store_id"].unique():

    candidates = high[
        high["store_id"] == store
    ]

    if len(candidates) > 0:
        high_selected.append(
            candidates.iloc[0]
        )

high_selected = pd.DataFrame(high_selected)

# Keep the 8 strongest while maintaining store diversity.
high_selected = (
    high_selected
    .sort_values(
        "average_daily_demand",
        ascending=False
    )
    .head(8)
)

print(
    high_selected[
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


# ------------------------------------------------------------
# 2. MEDIUM-VOLUME CANDIDATES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("MEDIUM-VOLUME CANDIDATES")
print("=" * 70)

# Medium demand:
# enough activity to train on, but substantially below
# the highest-volume products.

medium = sales[
    (sales["average_daily_demand"] >= 1.0)
    & (sales["average_daily_demand"] <= 5.0)
    & (sales["zero_demand_ratio"] < 0.50)
].copy()

# Prefer different categories and stores.
medium_selected = (
    medium
    .sort_values(
        "average_daily_demand",
        ascending=False
    )
)

selected_medium = []

for category in ["FOODS", "HOUSEHOLD", "HOBBIES"]:

    category_candidates = medium_selected[
        medium_selected["cat_id"] == category
    ]

    # Pick several different stores from each category.
    stores_seen = set()

    for _, row in category_candidates.iterrows():

        if row["store_id"] not in stores_seen:

            selected_medium.append(row)
            stores_seen.add(row["store_id"])

        if len(selected_medium) >= 8:
            break

    if len(selected_medium) >= 8:
        break

medium_selected = pd.DataFrame(selected_medium).head(8)

print(
    medium_selected[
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


# ------------------------------------------------------------
# 3. MODERATELY INTERMITTENT CANDIDATES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("MODERATELY INTERMITTENT CANDIDATES")
print("=" * 70)

# We deliberately avoid extremely sparse products.
#
# Requirements:
#   50%–85% zero-demand days
#   At least 0.05 average units/day

intermittent = sales[
    (sales["zero_demand_ratio"] >= 0.50)
    & (sales["zero_demand_ratio"] <= 0.85)
    & (sales["average_daily_demand"] >= 0.05)
].copy()

# Prefer category/store diversity.
intermittent_selected = []

for category in ["FOODS", "HOUSEHOLD", "HOBBIES"]:

    category_candidates = (
        intermittent[
            intermittent["cat_id"] == category
        ]
        .sort_values(
            "average_daily_demand",
            ascending=False
        )
    )

    stores_seen = set()

    for _, row in category_candidates.iterrows():

        if row["store_id"] not in stores_seen:

            intermittent_selected.append(row)
            stores_seen.add(row["store_id"])

        if len(intermittent_selected) >= 8:
            break

    if len(intermittent_selected) >= 8:
        break

intermittent_selected = (
    pd.DataFrame(intermittent_selected)
    .head(8)
)

print(
    intermittent_selected[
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


# ------------------------------------------------------------
# 4. COMBINE FINAL SELECTION
# ------------------------------------------------------------

final_selection = pd.concat(
    [
        high_selected.assign(
            demand_profile="high_volume"
        ),
        medium_selected.assign(
            demand_profile="medium"
        ),
        intermittent_selected.assign(
            demand_profile="intermittent"
        )
    ],
    ignore_index=True
)

# Keep only the information we need.
final_selection = final_selection[
    [
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        "demand_profile",
        "average_daily_demand",
        "total_demand",
        "zero_demand_ratio"
    ]
]

print("\n" + "=" * 70)
print("FINAL PROJECT 20 CANDIDATES")
print("=" * 70)

print(
    final_selection.to_string(index=False)
)


# ------------------------------------------------------------
# 5. SAVE SELECTION
# ------------------------------------------------------------

output_path = DATA_DIR / "selected_series.csv"

final_selection.to_csv(
    output_path,
    index=False
)

print("\nSaved selection to:")
print(output_path)

print("\nNumber of selected series:")
print(len(final_selection))

print("\nProfiles:")
print(
    final_selection["demand_profile"]
    .value_counts()
    .to_string()
)

print("\n" + "=" * 70)
print("SELECTION COMPLETE")
print("=" * 70)