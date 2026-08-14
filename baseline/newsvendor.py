import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))


from environment.reward import calculate_reward


# ============================================================
# PROJECT 20 - NEWSVENDOR BASELINE
# ============================================================

print("=" * 70)
print("PROJECT 20 - NEWSVENDOR BASELINE")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rl_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "newsvendor"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "newsvendor_results.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading RL dataset...")

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"])

test_data = (
    df[df["split"] == "test"]
    .copy()
)

print(
    f"Test rows: {len(test_data):,}"
)

print(
    f"Test series: "
    f"{test_data['series_id'].nunique()}"
)


# ============================================================
# NEWSVENDOR PARAMETERS
# ============================================================

UNDERAGE_COST = 2.00
OVERAGE_COST = 0.50

critical_ratio = (
    UNDERAGE_COST
    / (
        UNDERAGE_COST
        + OVERAGE_COST
    )
)

print(
    f"\nCritical ratio: "
    f"{critical_ratio:.4f}"
)


# ============================================================
# EVALUATION
# ============================================================

results = []

series_ids = sorted(
    test_data["series_id"].unique()
)

print("\n" + "=" * 70)
print("EVALUATING NEWSVENDOR")
print("=" * 70)


for series_id in series_ids:

    print(
        f"\nEvaluating: {series_id}"
    )

    series_data = (
        test_data[
            test_data["series_id"] == series_id
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )

    demand_history = (
        series_data["demand"]
        .astype(float)
        .dropna()
        .values
    )

    if len(demand_history) == 0:
        continue

    # --------------------------------------------------------
    # Calculate Newsvendor order-up-to level
    # --------------------------------------------------------

    order_up_to = float(
        np.quantile(
            demand_history,
            critical_ratio
        )
    )

    order_up_to = max(
        order_up_to,
        0.0
    )

    # --------------------------------------------------------
    # Initial inventory
    # --------------------------------------------------------

    inventory = 20.0

    total_reward = 0.0
    total_demand = 0.0
    total_ordered = 0.0
    total_inventory = 0.0
    total_stockout_units = 0.0

    stockout_days = 0
    steps = 0

    # ========================================================
    # IMPORTANT:
    # Match PPO evaluation exactly.
    #
    # PPO stops when current_step reaches len(data)-1,
    # therefore it evaluates len(data)-1 rows.
    # ========================================================

    evaluation_rows = series_data.iloc[:-1]

    for _, row in evaluation_rows.iterrows():

        demand = float(
            row["demand"]
        )

        inventory_before = inventory

        # ----------------------------------------------------
        # Newsvendor order decision
        # ----------------------------------------------------

        order_quantity = max(
            order_up_to
            - inventory_before,
            0.0
        )

        order_quantity = int(
            round(order_quantity)
        )

        # ----------------------------------------------------
        # Immediate replenishment
        # ----------------------------------------------------

        available_inventory = (
            inventory_before
            + order_quantity
        )

        # ----------------------------------------------------
        # Fulfill demand
        # ----------------------------------------------------

        stockout_units = max(
            demand
            - available_inventory,
            0.0
        )

        inventory = max(
            available_inventory
            - demand,
            0.0
        )

        # ----------------------------------------------------
        # USE THE SAME REWARD FUNCTION AS PPO
        # ----------------------------------------------------

        reward = calculate_reward(
            demand=demand,
            inventory_before=inventory_before,
            inventory_after=inventory,
            order_quantity=order_quantity,
        )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        total_reward += float(
            reward
        )

        total_demand += demand

        total_ordered += (
            order_quantity
        )

        total_inventory += (
            inventory
        )

        total_stockout_units += (
            stockout_units
        )

        if stockout_units > 0:
            stockout_days += 1

        steps += 1

    # ========================================================
    # SERIES METRICS
    # ========================================================

    average_inventory = (
        total_inventory
        / max(steps, 1)
    )

    stockout_rate = (
        stockout_days
        / max(steps, 1)
    )

    average_ordered_per_day = (
        total_ordered
        / max(steps, 1)
    )

    # ========================================================
    # SAVE RESULT
    # ========================================================

    results.append(
        {
            "series_id": series_id,
            "policy": "Newsvendor",
            "critical_ratio": critical_ratio,
            "order_up_to": order_up_to,
            "total_reward": total_reward,
            "total_demand": total_demand,
            "total_ordered": total_ordered,
            "average_ordered_per_day":
                average_ordered_per_day,
            "stockout_days":
                stockout_days,
            "stockout_rate":
                stockout_rate,
            "total_stockout_units":
                total_stockout_units,
            "average_inventory":
                average_inventory,
            "steps":
                steps,
        }
    )


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("NEWSVENDOR RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("NEWSVENDOR SUMMARY")
print("=" * 70)

summary = pd.DataFrame(
    {
        "metric": [
            "Average reward",
            "Average stockout rate",
            "Average inventory",
            "Average total units ordered",
            "Average units ordered per day",
            "Average stockout units",
        ],
        "value": [
            results_df[
                "total_reward"
            ].mean(),

            results_df[
                "stockout_rate"
            ].mean(),

            results_df[
                "average_inventory"
            ].mean(),

            results_df[
                "total_ordered"
            ].mean(),

            results_df[
                "average_ordered_per_day"
            ].mean(),

            results_df[
                "total_stockout_units"
            ].mean(),
        ],
    }
)

print(
    summary.to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    "\nNewsvendor results saved to:"
)

print(
    OUTPUT_FILE
)

print("\n" + "=" * 70)
print("NEWSVENDOR BASELINE COMPLETE")
print("=" * 70)