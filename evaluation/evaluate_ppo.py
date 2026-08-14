import sys
from pathlib import Path

import pandas as pd

from stable_baselines3 import PPO


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

from environment.inventory_env import InventoryEnv


# ============================================================
# PROJECT 20 - PPO V5 TEST EVALUATION
# ============================================================

print("=" * 70)
print("PROJECT 20 - PPO V5 TEST EVALUATION")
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

MODEL_FILE = (
    PROJECT_ROOT
    / "training"
    / "models"
    / "ppo_inventory_v5.zip"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "ppo_v5_results.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading RL dataset...")

df = pd.read_csv(
    DATA_FILE
)

df["date"] = pd.to_datetime(
    df["date"]
)


# ============================================================
# TEST DATA ONLY
# ============================================================

test_data = df[
    df["split"] == "test"
].copy()


print(
    f"\nTest rows: "
    f"{len(test_data):,}"
)

print(
    f"Test series: "
    f"{test_data['series_id'].nunique()}"
)


# ============================================================
# LOAD PPO V5 MODEL
# ============================================================

print("\nLoading PPO V5 model...")

model = PPO.load(
    MODEL_FILE
)

print(
    "PPO V5 model loaded successfully."
)


# ============================================================
# EVALUATE
# ============================================================

results = []

series_ids = sorted(
    test_data["series_id"].unique()
)


print("\n" + "=" * 70)
print("EVALUATING PPO V5")
print("=" * 70)


for series_id in series_ids:

    print(
        f"\nEvaluating: {series_id}"
    )

    # --------------------------------------------------------
    # Series data
    # --------------------------------------------------------

    series_data = test_data[
        test_data["series_id"] == series_id
    ].copy()


    # --------------------------------------------------------
    # Create environment
    # --------------------------------------------------------

    env = InventoryEnv(
        data=series_data
    )


    observation, info = env.reset(
        seed=42
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    total_reward = 0.0

    total_demand = 0.0

    total_ordered = 0.0

    stockout_days = 0

    total_inventory = 0.0

    total_stockout_units = 0.0

    steps = 0

    terminated = False


    # ========================================================
    # EPISODE
    # ========================================================

    while not terminated:

        # ----------------------------------------------------
        # PPO chooses demand-scaled action
        # ----------------------------------------------------

        action, _states = model.predict(
            observation,
            deterministic=True
        )

        action = int(action)


        # ----------------------------------------------------
        # Environment processes action
        # ----------------------------------------------------

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)


        # ----------------------------------------------------
        # Extract actual environment values
        # ----------------------------------------------------

        demand = float(
            info["demand"]
        )

        inventory_before = float(
            info["inventory_before"]
        )

        inventory_after = float(
            info["inventory"]
        )

        actual_order_quantity = int(
            info["order_quantity"]
        )

        demand_multiplier = float(
            info["demand_multiplier"]
        )

        recent_demand = float(
            info["recent_demand"]
        )


        # ----------------------------------------------------
        # Calculate actual available inventory
        # ----------------------------------------------------

        available_inventory = (
            inventory_before
            + actual_order_quantity
        )


        # ----------------------------------------------------
        # Calculate stockout units
        # ----------------------------------------------------

        stockout_units = max(
            demand
            - available_inventory,
            0.0
        )


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        total_reward += float(
            reward
        )

        total_demand += demand

        total_ordered += (
            actual_order_quantity
        )

        total_inventory += (
            inventory_after
        )

        total_stockout_units += (
            stockout_units
        )


        if stockout_units > 0:
            stockout_days += 1


        steps += 1


        if truncated:
            break


    # ========================================================
    # CALCULATE SERIES METRICS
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
    # STORE RESULTS
    # ========================================================

    results.append(
        {
            "series_id": series_id,

            "policy": "ppo_v5",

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
print("PPO V5 RESULTS")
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
print("PPO V5 SUMMARY")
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
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print(
    "\nPPO V5 results saved to:"
)


print(
    OUTPUT_FILE
)


print("\n" + "=" * 70)
print("PPO V5 EVALUATION COMPLETE")
print("=" * 70)
