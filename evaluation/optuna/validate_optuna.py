import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PROJECT 20 - OPTUNA TEST VALIDATION
# ============================================================

print("=" * 70)
print("PROJECT 20 - OPTUNA TEST VALIDATION")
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

PARAM_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "optuna"
    / "best_reward_parameters.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "optuna"
    / "optuna_test_validation.csv"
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
    .sort_values(["series_id", "date"])
)

print(f"Test rows: {len(test_data):,}")
print(
    f"Test series: "
    f"{test_data['series_id'].nunique()}"
)


# ============================================================
# LOAD OPTUNA PARAMETERS
# ============================================================

print("\nLoading optimized parameters...")

params = pd.read_csv(PARAM_FILE).iloc[0]

holding_cost = float(params["holding_cost"])
stockout_cost = float(params["stockout_cost"])
order_cost = float(params["order_cost"])
initial_inventory = int(params["initial_inventory"])
max_order_quantity = int(params["max_order_quantity"])

print("\nOptimized parameters:")

print(f"Holding cost:       {holding_cost:.6f}")
print(f"Stockout cost:      {stockout_cost:.6f}")
print(f"Order cost:         {order_cost:.6f}")
print(f"Initial inventory:  {initial_inventory}")
print(f"Max order quantity: {max_order_quantity}")


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_series(series_data):

    inventory = float(initial_inventory)

    total_cost = 0.0
    total_demand = 0.0
    total_ordered = 0.0
    total_stockout_units = 0.0
    total_inventory = 0.0

    stockout_days = 0
    steps = 0

    for _, row in series_data.iterrows():

        demand = float(row["demand"])

        recent_demand = float(
            row["rolling_7d"]
        )

        # ----------------------------------------------------
        # Demand-aware target inventory
        # ----------------------------------------------------

        target_inventory = max(
            recent_demand * 2.0,
            demand
        )

        # ----------------------------------------------------
        # Order decision
        # ----------------------------------------------------

        order_quantity = max(
            target_inventory - inventory,
            0.0
        )

        order_quantity = min(
            int(round(order_quantity)),
            max_order_quantity
        )

        # ----------------------------------------------------
        # Inventory before demand
        # ----------------------------------------------------

        available_inventory = (
            inventory
            + order_quantity
        )

        # ----------------------------------------------------
        # Stockout
        # ----------------------------------------------------

        stockout_units = max(
            demand - available_inventory,
            0.0
        )

        # ----------------------------------------------------
        # Inventory after demand
        # ----------------------------------------------------

        inventory = max(
            available_inventory - demand,
            0.0
        )

        # ----------------------------------------------------
        # Costs
        # ----------------------------------------------------

        holding = (
            holding_cost
            * inventory
        )

        stockout = (
            stockout_cost
            * stockout_units
        )

        ordering = (
            order_cost
            * order_quantity
        )

        step_cost = (
            holding
            + stockout
            + ordering
        )

        total_cost += step_cost

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        total_demand += demand
        total_ordered += order_quantity
        total_stockout_units += stockout_units
        total_inventory += inventory

        if stockout_units > 0:
            stockout_days += 1

        steps += 1

    # --------------------------------------------------------
    # Final metrics
    # --------------------------------------------------------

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

    # Negative cost is used as reward so that higher reward
    # means lower operational cost.

    total_reward = -total_cost

    return {
        "total_reward": total_reward,
        "total_demand": total_demand,
        "total_ordered": total_ordered,
        "average_ordered_per_day":
            average_ordered_per_day,
        "stockout_days": stockout_days,
        "stockout_rate": stockout_rate,
        "total_stockout_units":
            total_stockout_units,
        "average_inventory":
            average_inventory,
        "steps": steps,
    }


# ============================================================
# RUN TEST VALIDATION
# ============================================================

results = []

series_ids = sorted(
    test_data["series_id"].unique()
)

print("\n" + "=" * 70)
print("VALIDATING OPTUNA POLICY")
print("=" * 70)

for series_id in series_ids:

    print(
        f"Evaluating: {series_id}"
    )

    series_data = (
        test_data[
            test_data["series_id"] == series_id
        ]
        .copy()
        .sort_values("date")
    )

    metrics = evaluate_series(
        series_data
    )

    results.append(
        {
            "series_id": series_id,
            "policy": "Optuna_Tuned",
            **metrics,
        }
    )


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)


# ============================================================
# SUMMARY
# ============================================================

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


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("OPTUNA TEST RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print("\n" + "=" * 70)
print("OPTUNA TEST SUMMARY")
print("=" * 70)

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
    "\nOptuna validation saved to:"
)

print(
    OUTPUT_FILE
)

print("\n" + "=" * 70)
print("OPTUNA TEST VALIDATION COMPLETE")
print("=" * 70)