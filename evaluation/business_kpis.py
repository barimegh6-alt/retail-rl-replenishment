"""
PROJECT 20 - BUSINESS KPI EVALUATION (FIXED)

This version reproduces the PPO action-to-order conversion used by
environment/inventory_env.py:

    action -> action * 0.2 -> rolling_7d -> rounded order quantity

It keeps the existing RL reward untouched and calculates business KPIs
separately from fulfilled demand and sell_price.

Policies:
    no_order, fixed_order, s_S, PPO_v3, PPO_v4, PPO_v5
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "rl_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "business_kpis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "business_kpi_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "business_kpi_summary.csv"

# These are the verified project settings.
# V3/V4 use the environment defaults; V5 uses the Optuna-informed costs.
MODEL_CONFIG = {
    "PPO_v3": {
        "file": PROJECT_ROOT / "training" / "models" / "ppo_inventory_v3.zip",
        "initial_inventory": 20.0,
        "max_order": 50,
        "holding_cost": 0.10,
        "stockout_cost": 2.00,
        "ordering_cost": 0.50,
    },
    "PPO_v4": {
        "file": PROJECT_ROOT / "training" / "models" / "ppo_inventory_v4.zip",
        "initial_inventory": 20.0,
        "max_order": 100,
        "holding_cost": 0.10,
        "stockout_cost": 2.00,
        "ordering_cost": 0.50,
    },
    "PPO_v5": {
        "file": PROJECT_ROOT / "training" / "models" / "ppo_inventory_v5.zip",
        "initial_inventory": 17.0,
        "max_order": 75,
        "holding_cost": 0.012891,
        "stockout_cost": 2.576299,
        "ordering_cost": 0.012388,
    },
}


def safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        value = float(value)
        return value if np.isfinite(value) else default
    except Exception:
        return default


def make_observation(row, inventory):
    # Matches InventoryEnv._get_observation().
    return np.array(
        [
            inventory,
            safe_float(row.get("lag_1")),
            safe_float(row.get("lag_7")),
            safe_float(row.get("rolling_7d")),
            safe_float(row.get("rolling_28d")),
            safe_float(row.get("sell_price")),
            safe_float(row.get("promotion")),
            safe_float(row.get("snap")),
            safe_float(row.get("day_of_week")),
        ],
        dtype=np.float32,
    )


def ppo_order_quantity(action, row, max_order):
    """
    Exact conversion from InventoryEnv.step():

        action = clip(action, 0, 10)
        recent_demand = rolling_7d
        multiplier = action * 0.2
        order = round(recent_demand * multiplier)
        order = min(order, max_order)
        order = max(order, 0)
    """
    action = int(np.clip(int(action), 0, 10))

    recent_demand = safe_float(row.get("rolling_7d"))
    demand = safe_float(row.get("demand"))

    if not np.isfinite(recent_demand):
        recent_demand = demand

    recent_demand = max(recent_demand, 0.0)

    demand_multiplier = action * 0.2

    order_quantity = int(
        round(recent_demand * demand_multiplier)
    )

    order_quantity = min(
        order_quantity,
        max_order,
    )

    return max(order_quantity, 0)


def evaluate_series(
    series_data,
    policy,
    initial_inventory,
    max_order,
    holding_cost,
    stockout_cost,
    ordering_cost,
    model=None,
):
    """
    Evaluate one series using the same order/inventory transition
    as InventoryEnv.

    The final row is included, matching the 285-row test evaluation
    convention used by the project's existing result files.
    """
    inventory = float(initial_inventory)

    total_demand = 0.0
    total_fulfilled = 0.0
    total_ordered = 0.0
    total_revenue = 0.0
    total_holding = 0.0
    total_ordering = 0.0
    total_stockout_cost = 0.0
    total_stockout_units = 0.0
    total_inventory = 0.0
    total_overstock = 0.0

    for _, row in series_data.iterrows():
        demand = max(0.0, safe_float(row.get("demand")))
        sell_price = max(0.0, safe_float(row.get("sell_price")))

        inventory_before = float(inventory)

        if policy == "no_order":
            order_quantity = 0

        elif policy == "fixed_order":
            order_quantity = 5

        elif policy == "s_S":
            order_quantity = (
                max(0, int(round(30 - inventory)))
                if inventory < 10
                else 0
            )

        elif policy.startswith("PPO"):
            observation = make_observation(
                row,
                inventory_before,
            )

            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            order_quantity = ppo_order_quantity(
                action,
                row,
                max_order,
            )

        else:
            raise ValueError(
                f"Unknown policy: {policy}"
            )

        # Exact environment transition:
        # order is received before today's demand.
        available_inventory = (
            inventory_before + order_quantity
        )

        fulfilled_demand = min(
            demand,
            available_inventory,
        )

        stockout_units = max(
            demand - available_inventory,
            0.0,
        )

        inventory_after = max(
            available_inventory - demand,
            0.0,
        )

        holding = (
            inventory_after * holding_cost
        )

        ordering = (
            order_quantity * ordering_cost
        )

        stockout = (
            stockout_units * stockout_cost
        )

        revenue = (
            fulfilled_demand * sell_price
        )

        inventory = inventory_after

        total_demand += demand
        total_fulfilled += fulfilled_demand
        total_ordered += order_quantity
        total_revenue += revenue
        total_holding += holding
        total_ordering += ordering
        total_stockout_cost += stockout
        total_stockout_units += stockout_units
        total_inventory += inventory_after

        # Explicitly labelled as an inventory-overhang proxy.
        total_overstock += inventory_after

    steps = len(series_data)

    total_operating_cost = (
        total_holding
        + total_ordering
        + total_stockout_cost
    )

    total_profit = (
        total_revenue
        - total_operating_cost
    )

    fill_rate = (
        total_fulfilled / total_demand
        if total_demand > 0
        else 1.0
    )

    stockout_rate = (
        total_stockout_units / total_demand
        if total_demand > 0
        else 0.0
    )

    return {
        "series_id": str(series_data["series_id"].iloc[0]),
        "policy": policy,
        "steps": steps,
        "total_demand": total_demand,
        "total_fulfilled": total_fulfilled,
        "fill_rate": fill_rate,
        "stockout_rate": stockout_rate,
        "total_stockout_units": total_stockout_units,
        "total_ordered": total_ordered,
        "average_ordered_per_day": (
            total_ordered / max(steps, 1)
        ),
        "average_inventory": (
            total_inventory / max(steps, 1)
        ),
        "total_revenue": total_revenue,
        "holding_cost": total_holding,
        "ordering_cost": total_ordering,
        "stockout_cost": total_stockout_cost,
        "total_operating_cost": total_operating_cost,
        "total_profit": total_profit,
        "overstock_inventory_units": total_overstock,
    }


def main():
    print("=" * 78)
    print("PROJECT 20 - BUSINESS KPI EVALUATION (FIXED)")
    print("=" * 78)

    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"])

    test_data = df[
        df["split"].astype(str).str.lower() == "test"
    ].copy()

    series_ids = sorted(
        test_data["series_id"].dropna().unique()
    )

    print(f"\nTest rows: {len(test_data):,}")
    print(f"Test series: {len(series_ids)}")

    models = {}

    for policy, config in MODEL_CONFIG.items():
        model_file = config["file"]

        if model_file.exists():
            print(
                f"Loading {policy} model..."
            )
            models[policy] = PPO.load(
                model_file
            )
            print(
                f"{policy} loaded successfully."
            )
        else:
            print(
                f"WARNING: {policy} model not found:"
                f" {model_file}"
            )

    results = []

    for series_id in series_ids:
        series_data = (
            test_data[
                test_data["series_id"] == series_id
            ]
            .sort_values("date")
            .reset_index(drop=True)
        )

        results.append(
            evaluate_series(
                series_data,
                "no_order",
                20.0,
                100,
                0.10,
                2.00,
                0.50,
            )
        )

        results.append(
            evaluate_series(
                series_data,
                "fixed_order",
                20.0,
                100,
                0.10,
                2.00,
                0.50,
            )
        )

        results.append(
            evaluate_series(
                series_data,
                "s_S",
                20.0,
                100,
                0.10,
                2.00,
                0.50,
            )
        )

        for policy, config in MODEL_CONFIG.items():
            if policy not in models:
                continue

            results.append(
                evaluate_series(
                    series_data,
                    policy,
                    config["initial_inventory"],
                    config["max_order"],
                    config["holding_cost"],
                    config["stockout_cost"],
                    config["ordering_cost"],
                    models[policy],
                )
            )

    results_df = pd.DataFrame(results)

    summary = (
        results_df
        .groupby("policy", as_index=False)
        .agg(
            total_profit=("total_profit", "mean"),
            total_revenue=("total_revenue", "mean"),
            total_operating_cost=(
                "total_operating_cost",
                "mean",
            ),
            fill_rate=("fill_rate", "mean"),
            stockout_rate=(
                "stockout_rate",
                "mean",
            ),
            total_stockout_units=(
                "total_stockout_units",
                "mean",
            ),
            holding_cost=(
                "holding_cost",
                "mean",
            ),
            ordering_cost=(
                "ordering_cost",
                "mean",
            ),
            stockout_cost=(
                "stockout_cost",
                "mean",
            ),
            average_inventory=(
                "average_inventory",
                "mean",
            ),
            total_ordered=(
                "total_ordered",
                "mean",
            ),
            average_ordered_per_day=(
                "average_ordered_per_day",
                "mean",
            ),
            overstock_inventory_units=(
                "overstock_inventory_units",
                "mean",
            ),
        )
    )

    baseline = summary[
        summary["policy"] == "s_S"
    ]

    if baseline.empty:
        raise RuntimeError(
            "(s,S) baseline is missing."
        )

    baseline_profit = float(
        baseline.iloc[0]["total_profit"]
    )

    summary[
        "profit_improvement_vs_s_S_percent"
    ] = np.where(
        baseline_profit != 0,
        (
            (
                summary["total_profit"]
                - baseline_profit
            )
            / abs(baseline_profit)
            * 100.0
        ),
        np.nan,
    )

    summary["profit_target_pass"] = (
        summary[
            "profit_improvement_vs_s_S_percent"
        ] >= 10.0
    )

    summary["fill_rate_target_pass"] = (
        summary["fill_rate"] >= 0.95
    )

    summary["official_objective_pass"] = (
        summary["profit_target_pass"]
        & summary["fill_rate_target_pass"]
    )

    # Sustainability is deliberately not invented here.
    # The official disposal carbon factor still needs to be supplied.
    summary["disposal_carbon_factor"] = 0.0
    summary["estimated_waste_co2e"] = 0.0

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    display_columns = [
        "policy",
        "total_profit",
        "fill_rate",
        "stockout_rate",
        "holding_cost",
        "ordering_cost",
        "stockout_cost",
        "average_inventory",
        "total_ordered",
        "average_ordered_per_day",
        "profit_improvement_vs_s_S_percent",
        "official_objective_pass",
    ]

    print("\n" + "=" * 78)
    print("BUSINESS KPI SUMMARY")
    print("=" * 78)
    print(
        summary[display_columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 78)
    print("OFFICIAL OBJECTIVE CHECK")
    print("=" * 78)

    for policy in [
        "PPO_v3",
        "PPO_v4",
        "PPO_v5",
    ]:
        row = summary[
            summary["policy"] == policy
        ]

        if row.empty:
            continue

        row = row.iloc[0]

        print(f"\n{policy}:")
        print(
            "  Profit improvement vs (s,S): "
            f"{row['profit_improvement_vs_s_S_percent']:.2f}%"
        )
        print(
            "  Fill rate: "
            f"{row['fill_rate']:.4f} "
            f"({row['fill_rate'] * 100:.2f}%)"
        )
        print(
            "  Profit target >= 10%: "
            f"{'PASS' if row['profit_target_pass'] else 'FAIL'}"
        )
        print(
            "  Fill-rate target >= 95%: "
            f"{'PASS' if row['fill_rate_target_pass'] else 'FAIL'}"
        )
        print(
            "  Official objective: "
            f"{'PASS' if row['official_objective_pass'] else 'FAIL'}"
        )

    print("\nSaved:")
    print(OUTPUT_FILE)
    print(SUMMARY_FILE)

    print(
        "\nNOTE: Business profit uses fulfilled demand * sell_price "
        "minus the environment's holding, ordering and stockout costs. "
        "The RL reward itself is not relabelled as profit."
    )

    print(
        "NOTE: CO2e remains zero until an official disposal-carbon "
        "factor is defined for the sustainability phase."
    )


if __name__ == "__main__":
    main()
