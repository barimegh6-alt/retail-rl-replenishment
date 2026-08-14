"""
PROJECT 20 - FOUR-SCENARIO EVALUATION

OBJ-2 requires comparison across >=4 demand scenarios:
    stable, seasonal, promotional spike, disruption.

The official specification names the scenario categories but does not
prescribe numerical perturbation factors. Therefore the stress factors
below are explicit, documented assumptions.

Scenarios:
    stable:
        Original held-out demand.

    seasonal:
        Demand receives a smooth weekly seasonal multiplier:
        1 + 0.35 * sin(2*pi*day_of_series/7).

    promotional_spike:
        Demand on promotion-flagged days is multiplied by 2.50.

    disruption:
        Demand is multiplied by 1.40 and received replenishment is
        capped at 50% of the requested order, representing a temporary
        supply disruption.

Policies:
    (s,S)
    Newsvendor
    PPO_v4
    PPO_v5

Outputs:
    evaluation/scenarios/scenario_results.csv
    evaluation/scenarios/scenario_summary.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "rl_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "scenarios"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = OUTPUT_DIR / "scenario_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "scenario_summary.csv"

MODEL_CONFIG = {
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

FEATURES = [
    "inventory",
    "lag_1",
    "lag_7",
    "rolling_7d",
    "rolling_28d",
    "sell_price",
    "promotion",
    "snap",
    "day_of_week",
]


def safe_float(x, default=0.0):
    try:
        x = float(x)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def make_scenario_data(series, scenario):
    """Create a scenario from the held-out series without changing dates."""
    s = series.copy().reset_index(drop=True)

    original = s["demand"].astype(float).fillna(0).clip(lower=0)

    if scenario == "stable":
        demand = original.copy()

    elif scenario == "seasonal":
        t = np.arange(len(s))
        multiplier = 1.0 + 0.35 * np.sin(
            2.0 * np.pi * t / 7.0
        )
        demand = original * multiplier

    elif scenario == "promotional_spike":
        promo = pd.to_numeric(
            s["promotion"], errors="coerce"
        ).fillna(0)
        demand = original * np.where(
            promo > 0,
            2.50,
            1.00,
        )

    elif scenario == "disruption":
        demand = original * 1.40

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    s["demand"] = demand.round().clip(lower=0)

    # Rebuild demand-history features from scenario demand so PPO
    # actually observes the scenario rather than the original history.
    s["lag_1"] = s["demand"].shift(1)
    s["lag_7"] = s["demand"].shift(7)
    s["rolling_7d"] = (
        s["demand"]
        .shift(1)
        .rolling(7, min_periods=1)
        .mean()
    )
    s["rolling_28d"] = (
        s["demand"]
        .shift(1)
        .rolling(28, min_periods=1)
        .mean()
    )

    # At the first row, use same-series information rather than NaN.
    for col in [
        "lag_1",
        "lag_7",
        "rolling_7d",
        "rolling_28d",
    ]:
        s[col] = s[col].fillna(
            s["demand"].expanding().mean()
        ).fillna(0)

    return s


def observation(row, inventory):
    return np.array(
        [
            inventory,
            safe_float(row["lag_1"]),
            safe_float(row["lag_7"]),
            safe_float(row["rolling_7d"]),
            safe_float(row["rolling_28d"]),
            safe_float(row["sell_price"]),
            safe_float(row["promotion"]),
            safe_float(row["snap"]),
            safe_float(row["day_of_week"]),
        ],
        dtype=np.float32,
    )


def newsvendor_order(row, inventory, max_order):
    """
    Scenario-local empirical newsvendor policy.

    Uses the recent 28-day demand distribution and the standard
    critical fractile Cu / (Cu + Co), where:
        Cu = stockout penalty
        Co = holding + ordering cost

    The policy orders enough to move inventory toward the empirical
    quantile target.
    """
    history = np.array(
        [
            safe_float(row["lag_1"]),
            safe_float(row["lag_7"]),
            safe_float(row["rolling_7d"]),
            safe_float(row["rolling_28d"]),
        ]
    )

    history = history[np.isfinite(history)]
    history = history[history >= 0]

    if len(history) == 0:
        target = 0.0
    else:
        critical_fractile = 2.0 / (2.0 + 0.50 + 0.10)
        target = float(
            np.quantile(
                history,
                critical_fractile,
            )
        )

    order = int(round(max(target - inventory, 0.0)))
    return int(np.clip(order, 0, max_order))


def evaluate_policy(
    data,
    policy,
    model=None,
    initial_inventory=20.0,
    max_order=100,
    holding_cost=0.10,
    stockout_cost=2.00,
    ordering_cost=0.50,
    supply_factor=1.0,
):
    inventory = float(initial_inventory)

    demand_total = 0.0
    fulfilled_total = 0.0
    ordered_total = 0.0
    revenue_total = 0.0
    holding_total = 0.0
    ordering_total = 0.0
    stockout_cost_total = 0.0
    stockout_units_total = 0.0
    inventory_total = 0.0

    for _, row in data.iterrows():
        demand = max(0.0, safe_float(row["demand"]))
        price = max(0.0, safe_float(row["sell_price"]))

        if policy == "s_S":
            requested = (
                max(0, int(round(30 - inventory)))
                if inventory < 10
                else 0
            )

        elif policy == "Newsvendor":
            requested = newsvendor_order(
                row,
                inventory,
                max_order,
            )

        elif policy.startswith("PPO"):
            action = int(
                model.predict(
                    observation(row, inventory),
                    deterministic=True,
                )[0]
            )
            action = int(np.clip(action, 0, 10))

            requested = int(
                round(
                    max(
                        safe_float(row["rolling_7d"]),
                        0.0,
                    )
                    * action
                    * 0.2
                )
            )
            requested = int(
                np.clip(
                    requested,
                    0,
                    max_order,
                )
            )

        else:
            raise ValueError(policy)

        received = int(
            np.floor(
                requested * supply_factor
            )
        )

        available = inventory + received

        fulfilled = min(
            demand,
            available,
        )

        stockout = max(
            demand - available,
            0.0,
        )

        inventory = max(
            available - demand,
            0.0,
        )

        holding = inventory * holding_cost
        ordering = requested * ordering_cost
        stockout_cost_value = (
            stockout * stockout_cost
        )

        revenue = fulfilled * price

        demand_total += demand
        fulfilled_total += fulfilled
        ordered_total += requested
        revenue_total += revenue
        holding_total += holding
        ordering_total += ordering
        stockout_cost_total += stockout_cost_value
        stockout_units_total += stockout
        inventory_total += inventory

    steps = len(data)

    operating_cost = (
        holding_total
        + ordering_total
        + stockout_cost_total
    )

    profit = revenue_total - operating_cost

    return {
        "scenario": None,
        "series_id": str(data["series_id"].iloc[0]),
        "policy": policy,
        "steps": steps,
        "total_demand": demand_total,
        "total_fulfilled": fulfilled_total,
        "fill_rate": (
            fulfilled_total / demand_total
            if demand_total
            else 1.0
        ),
        "stockout_rate": (
            stockout_units_total / demand_total
            if demand_total
            else 0.0
        ),
        "stockout_units": stockout_units_total,
        "total_ordered": ordered_total,
        "average_ordered_per_day": (
            ordered_total / max(steps, 1)
        ),
        "average_inventory": (
            inventory_total / max(steps, 1)
        ),
        "revenue": revenue_total,
        "holding_cost": holding_total,
        "ordering_cost": ordering_total,
        "stockout_cost": stockout_cost_total,
        "operating_cost": operating_cost,
        "profit": profit,
        "supply_factor": supply_factor,
    }


def bootstrap_ci(values, seed=42, n_boot=2000):
    """95% bootstrap CI for the mean."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)

    means = np.empty(n_boot)

    for i in range(n_boot):
        sample = rng.choice(
            values,
            size=len(values),
            replace=True,
        )
        means[i] = sample.mean()

    return (
        float(values.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def main():
    print("=" * 78)
    print("PROJECT 20 - FOUR-SCENARIO EVALUATION")
    print("=" * 78)

    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"])

    test = df[
        df["split"].astype(str).str.lower() == "test"
    ].copy()

    models = {}

    for policy, cfg in MODEL_CONFIG.items():
        if cfg["file"].exists():
            print(f"Loading {policy}...")
            models[policy] = PPO.load(cfg["file"])
            print(f"{policy} loaded successfully.")

    scenarios = [
        "stable",
        "seasonal",
        "promotional_spike",
        "disruption",
    ]

    all_results = []

    for scenario in scenarios:
        print(f"\n--- Scenario: {scenario} ---")

        for series_id in sorted(
            test["series_id"].dropna().unique()
        ):
            original = (
                test[
                    test["series_id"] == series_id
                ]
                .sort_values("date")
                .reset_index(drop=True)
            )

            scenario_data = make_scenario_data(
                original,
                scenario,
            )

            # Supply disruption is the only scenario that changes
            # receipt quantity.
            supply_factor = (
                0.50
                if scenario == "disruption"
                else 1.0
            )

            # (s,S)
            result = evaluate_policy(
                scenario_data,
                "s_S",
                initial_inventory=20,
                max_order=100,
                holding_cost=0.10,
                stockout_cost=2.00,
                ordering_cost=0.50,
                supply_factor=supply_factor,
            )
            result["scenario"] = scenario
            all_results.append(result)

            # Newsvendor
            result = evaluate_policy(
                scenario_data,
                "Newsvendor",
                initial_inventory=20,
                max_order=100,
                holding_cost=0.10,
                stockout_cost=2.00,
                ordering_cost=0.50,
                supply_factor=supply_factor,
            )
            result["scenario"] = scenario
            all_results.append(result)

            # PPO V4 / V5
            for policy, cfg in MODEL_CONFIG.items():
                if policy not in models:
                    continue

                result = evaluate_policy(
                    scenario_data,
                    policy,
                    model=models[policy],
                    initial_inventory=cfg["initial_inventory"],
                    max_order=cfg["max_order"],
                    holding_cost=cfg["holding_cost"],
                    stockout_cost=cfg["stockout_cost"],
                    ordering_cost=cfg["ordering_cost"],
                    supply_factor=supply_factor,
                )
                result["scenario"] = scenario
                all_results.append(result)

    results = pd.DataFrame(all_results)

    if results.empty:
        raise RuntimeError(
            "Scenario evaluation produced no results."
        )

    results.to_csv(
        RESULTS_FILE,
        index=False,
    )

    # Aggregate across series and attach bootstrap CIs.
    rows = []

    for (scenario, policy), group in results.groupby(
        ["scenario", "policy"]
    ):
        profit_mean, profit_low, profit_high = bootstrap_ci(
            group["profit"]
        )

        fill_mean, fill_low, fill_high = bootstrap_ci(
            group["fill_rate"]
        )

        stockout_mean, stockout_low, stockout_high = bootstrap_ci(
            group["stockout_rate"]
        )

        inventory_mean, inventory_low, inventory_high = bootstrap_ci(
            group["average_inventory"]
        )

        rows.append(
            {
                "scenario": scenario,
                "policy": policy,
                "profit_mean": profit_mean,
                "profit_ci_low": profit_low,
                "profit_ci_high": profit_high,
                "fill_rate_mean": fill_mean,
                "fill_rate_ci_low": fill_low,
                "fill_rate_ci_high": fill_high,
                "stockout_rate_mean": stockout_mean,
                "stockout_rate_ci_low": stockout_low,
                "stockout_rate_ci_high": stockout_high,
                "average_inventory_mean": inventory_mean,
                "average_inventory_ci_low": inventory_low,
                "average_inventory_ci_high": inventory_high,
                "stockout_units_mean": group[
                    "stockout_units"
                ].mean(),
                "total_ordered_mean": group[
                    "total_ordered"
                ].mean(),
                "average_ordered_per_day_mean": group[
                    "average_ordered_per_day"
                ].mean(),
                "revenue_mean": group[
                    "revenue"
                ].mean(),
                "holding_cost_mean": group[
                    "holding_cost"
                ].mean(),
                "ordering_cost_mean": group[
                    "ordering_cost"
                ].mean(),
                "stockout_cost_mean": group[
                    "stockout_cost"
                ].mean(),
                "operating_cost_mean": group[
                    "operating_cost"
                ].mean(),
                "series_count": len(group),
            }
        )

    summary = pd.DataFrame(rows)

    # Scenario-local comparison against (s,S).
    baseline = summary[
        summary["policy"] == "s_S"
    ][
        [
            "scenario",
            "profit_mean",
            "fill_rate_mean",
        ]
    ].rename(
        columns={
            "profit_mean": "baseline_profit",
            "fill_rate_mean": "baseline_fill_rate",
        }
    )

    summary = summary.merge(
        baseline,
        on="scenario",
        how="left",
    )

    summary["profit_improvement_vs_s_S_percent"] = np.where(
        summary["baseline_profit"] != 0,
        (
            (
                summary["profit_mean"]
                - summary["baseline_profit"]
            )
            / abs(summary["baseline_profit"])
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
        summary["fill_rate_mean"] >= 0.95
    )

    summary["official_objective_pass"] = (
        summary["profit_target_pass"]
        & summary["fill_rate_target_pass"]
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 78)
    print("FOUR-SCENARIO SUMMARY")
    print("=" * 78)

    display_cols = [
        "scenario",
        "policy",
        "profit_mean",
        "fill_rate_mean",
        "stockout_rate_mean",
        "average_inventory_mean",
        "average_ordered_per_day_mean",
        "profit_improvement_vs_s_S_percent",
        "official_objective_pass",
    ]

    print(
        summary[display_cols]
        .sort_values(
            ["scenario", "profit_mean"],
            ascending=[True, False],
        )
        .to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("SCENARIO DEFINITIONS")
    print("=" * 78)
    print("stable: original held-out demand")
    print("seasonal: weekly ±35% sinusoidal demand stress")
    print("promotional_spike: 2.5x demand on promotion-flagged days")
    print("disruption: 1.4x demand + 50% received-order supply cap")
    print(
        "\nThese numerical stress factors are explicit project assumptions; "
        "the official brief specifies the scenario categories but does not "
        "prescribe exact multipliers."
    )

    print("\nSaved:")
    print(RESULTS_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
