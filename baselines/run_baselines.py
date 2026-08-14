import sys
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------
# Add project root to Python path
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

from environment.inventory_env import InventoryEnv


# ============================================================
# PROJECT 20 - BASELINE POLICIES
# ============================================================

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rl_dataset.csv"
)


print("=" * 70)
print("PROJECT 20 - BASELINE POLICY EVALUATION")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(
    df["date"]
)


# ============================================================
# USE TEST DATA ONLY
# ============================================================

test_data = df[
    df["split"] == "test"
].copy()

print(
    f"\nTest rows: {len(test_data):,}"
)

print(
    f"Test series: "
    f"{test_data['series_id'].nunique()}"
)


# ============================================================
# POLICY DEFINITIONS
# ============================================================

def no_order_policy(
    inventory,
    observation
):
    """
    Never place an order.
    """

    return 0


def fixed_order_policy(
    inventory,
    observation
):
    """
    Always order 5 units.
    """

    return 5


def s_S_policy(
    inventory,
    observation,
    reorder_point=10,
    order_up_to=30,
):
    """
    Classical (s,S) inventory policy.

    If inventory is below s,
    order enough to reach S.
    """

    if inventory < reorder_point:

        return max(
            0,
            order_up_to - inventory
        )

    return 0


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_policy(
    series_data,
    policy_name,
    policy_function,
):
    """
    Run one policy on one item-store series.
    """

    env = InventoryEnv(
        data=series_data
    )

    observation, info = env.reset(
        seed=42
    )

    total_reward = 0.0

    total_demand = 0.0
    total_ordered = 0.0

    stockout_days = 0

    total_holding_inventory = 0.0

    steps = 0

    terminated = False

    while not terminated:

        inventory = env.inventory

        # ----------------------------------------------------
        # Determine action
        # ----------------------------------------------------

        if policy_name == "s_S":

            action = policy_function(
                inventory,
                observation,
            )

        else:

            action = policy_function(
                inventory,
                observation,
            )

        # ----------------------------------------------------
        # Environment step
        # ----------------------------------------------------

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        demand = info["demand"]

        inventory_before = (
            info["inventory_before"]
        )

        inventory_after = (
            info["inventory"]
        )

        total_reward += reward

        total_demand += demand

        total_ordered += action

        total_holding_inventory += (
            inventory_after
        )

        if demand > inventory_before + action:

            stockout_days += 1

        steps += 1

        if truncated:
            break

    average_inventory = (
        total_holding_inventory
        / max(steps, 1)
    )

    return {
        "series_id": series_data["series_id"].iloc[0],
        "policy": policy_name,
        "total_reward": total_reward,
        "total_demand": total_demand,
        "total_ordered": total_ordered,
        "stockout_days": stockout_days,
        "stockout_rate": (
            stockout_days / max(steps, 1)
        ),
        "average_inventory": average_inventory,
        "steps": steps,
    }


# ============================================================
# RUN POLICIES
# ============================================================

print("\n" + "=" * 70)
print("RUNNING BASELINES")
print("=" * 70)


results = []


series_ids = sorted(
    test_data["series_id"]
    .unique()
)


for series_id in series_ids:

    print(
        f"\nEvaluating: {series_id}"
    )

    series_data = test_data[
        test_data["series_id"] == series_id
    ].copy()

    # --------------------------------------------------------
    # No Order
    # --------------------------------------------------------

    results.append(
        evaluate_policy(
            series_data,
            "no_order",
            no_order_policy,
        )
    )

    # --------------------------------------------------------
    # Fixed Order
    # --------------------------------------------------------

    results.append(
        evaluate_policy(
            series_data,
            "fixed_order",
            fixed_order_policy,
        )
    )

    # --------------------------------------------------------
    # (s,S)
    # --------------------------------------------------------

    results.append(
        evaluate_policy(
            series_data,
            "s_S",
            s_S_policy,
        )
    )


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(results)


print("\n" + "=" * 70)
print("BASELINE RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# POLICY SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("POLICY SUMMARY")
print("=" * 70)

summary = (
    results_df
    .groupby("policy")
    .agg(
        average_reward=(
            "total_reward",
            "mean"
        ),
        average_stockout_rate=(
            "stockout_rate",
            "mean"
        ),
        average_inventory=(
            "average_inventory",
            "mean"
        ),
        average_ordered=(
            "total_ordered",
            "mean"
        ),
    )
    .sort_values(
        "average_reward",
        ascending=False
    )
)

print(
    summary.to_string()
)


# ============================================================
# SAVE RESULTS
# ============================================================

output_file = (
    PROJECT_ROOT
    / "baselines"
    / "baseline_results.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

print("\nResults saved to:")
print(output_file)


print("\n" + "=" * 70)
print("BASELINE EVALUATION COMPLETE")
print("=" * 70)