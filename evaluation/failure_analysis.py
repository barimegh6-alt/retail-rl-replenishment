"""
PROJECT 20 - FAILURE ANALYSIS

Uses the already-generated four-scenario results to document failure modes.

The analysis focuses on the disruption scenario and evaluates at least
20 series-level episodes (24 are available in the current test set).

Outputs:
    evaluation/failure_analysis/failure_analysis_results.csv
    evaluation/failure_analysis/failure_analysis_summary.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

INPUT = PROJECT_ROOT / "evaluation" / "scenarios" / "scenario_results.csv"
OUT = PROJECT_ROOT / "evaluation" / "failure_analysis"
OUT.mkdir(parents=True, exist_ok=True)

RESULTS = OUT / "failure_analysis_results.csv"
SUMMARY = OUT / "failure_analysis_summary.csv"

REQUIRED_EPISODES = 20
STOCKOUT_THRESHOLD = 0.10
HIGH_STOCKOUT_THRESHOLD = 0.25
HIGH_ORDER_THRESHOLD = 35.0
LOW_INVENTORY_THRESHOLD = 15.0


def main():
    print("=" * 78)
    print("PROJECT 20 - FAILURE ANALYSIS")
    print("=" * 78)

    df = pd.read_csv(INPUT)

    disruption = df[
        df["scenario"].astype(str).str.lower() == "disruption"
    ].copy()

    if disruption.empty:
        raise RuntimeError("No disruption results found.")

    rows = []

    for policy in sorted(disruption["policy"].unique()):
        g = disruption[
            disruption["policy"] == policy
        ].copy()

        # Each series is one held-out episode.
        for _, row in g.iterrows():
            stockout_rate = float(row["stockout_rate"])
            avg_inventory = float(row["average_inventory"])
            orders_day = float(row["average_ordered_per_day"])

            if stockout_rate >= HIGH_STOCKOUT_THRESHOLD:
                failure_mode = "severe_stockout"
            elif stockout_rate >= STOCKOUT_THRESHOLD:
                failure_mode = "stockout_cascade"
            elif avg_inventory >= 60:
                failure_mode = "over_ordering"
            elif avg_inventory <= LOW_INVENTORY_THRESHOLD:
                failure_mode = "low_inventory_buffer"
            else:
                failure_mode = "acceptable_under_stress"

            rows.append({
                "scenario": "disruption",
                "series_id": row["series_id"],
                "policy": policy,
                "fill_rate": row["fill_rate"],
                "stockout_rate": stockout_rate,
                "stockout_units": row["stockout_units"],
                "average_inventory": avg_inventory,
                "average_ordered_per_day": orders_day,
                "profit": row["profit"],
                "failure_mode": failure_mode,
                "stockout_failure": stockout_rate >= STOCKOUT_THRESHOLD,
                "severe_stockout": stockout_rate >= HIGH_STOCKOUT_THRESHOLD,
                "high_order_rate": orders_day >= HIGH_ORDER_THRESHOLD,
                "low_inventory_buffer": avg_inventory <= LOW_INVENTORY_THRESHOLD,
            })

    results = pd.DataFrame(rows)

    # Per-policy summary.
    summary_rows = []

    for policy, g in results.groupby("policy"):
        episodes = len(g)

        mean_fill = g["fill_rate"].mean()
        mean_stockout = g["stockout_rate"].mean()
        mean_inventory = g["average_inventory"].mean()
        mean_orders = g["average_ordered_per_day"].mean()
        mean_profit = g["profit"].mean()

        failure_count = int(g["stockout_failure"].sum())
        severe_count = int(g["severe_stockout"].sum())
        overorder_count = int(
            (g["failure_mode"] == "over_ordering").sum()
        )
        low_buffer_count = int(g["low_inventory_buffer"].sum())

        summary_rows.append({
            "policy": policy,
            "episodes_evaluated": episodes,
            "minimum_required_episodes": REQUIRED_EPISODES,
            "episode_count_pass": episodes >= REQUIRED_EPISODES,
            "mean_fill_rate": mean_fill,
            "mean_stockout_rate": mean_stockout,
            "stockout_failure_episodes": failure_count,
            "stockout_failure_rate": failure_count / episodes,
            "severe_stockout_episodes": severe_count,
            "over_ordering_episodes": overorder_count,
            "low_inventory_buffer_episodes": low_buffer_count,
            "mean_average_inventory": mean_inventory,
            "mean_orders_per_day": mean_orders,
            "mean_profit": mean_profit,
        })

    summary = pd.DataFrame(summary_rows)

    # Compare V4 and V5 directly.
    ppo = summary[
        summary["policy"].isin(["PPO_v4", "PPO_v5"])
    ].copy()

    if len(ppo) == 2:
        v4 = ppo[ppo["policy"] == "PPO_v4"].iloc[0]
        v5 = ppo[ppo["policy"] == "PPO_v5"].iloc[0]

        comparison = pd.DataFrame([{
            "comparison": "PPO_v4_vs_PPO_v5_under_disruption",
            "v4_fill_rate": v4["mean_fill_rate"],
            "v5_fill_rate": v5["mean_fill_rate"],
            "v4_stockout_rate": v4["mean_stockout_rate"],
            "v5_stockout_rate": v5["mean_stockout_rate"],
            "v4_average_inventory": v4["mean_average_inventory"],
            "v5_average_inventory": v5["mean_average_inventory"],
            "v4_orders_per_day": v4["mean_orders_per_day"],
            "v5_orders_per_day": v5["mean_orders_per_day"],
            "v4_profit": v4["mean_profit"],
            "v5_profit": v5["mean_profit"],
            "v4_fill_rate_advantage": (
                v4["mean_fill_rate"] - v5["mean_fill_rate"]
            ),
            "v4_inventory_difference": (
                v4["mean_average_inventory"]
                - v5["mean_average_inventory"]
            ),
            "v5_profit_advantage": (
                v5["mean_profit"] - v4["mean_profit"]
            ),
        }])
    else:
        comparison = pd.DataFrame()

    results.to_csv(RESULTS, index=False)

    summary_out = summary.copy()

    if not comparison.empty:
        for col in comparison.columns:
            if col != "comparison":
                summary_out[f"comparison_{col}"] = comparison.iloc[0][col]

    summary_out.to_csv(SUMMARY, index=False)

    print("\n" + "=" * 78)
    print("FAILURE ANALYSIS SUMMARY")
    print("=" * 78)
    print(
        summary[
            [
                "policy",
                "episodes_evaluated",
                "episode_count_pass",
                "mean_fill_rate",
                "mean_stockout_rate",
                "stockout_failure_episodes",
                "severe_stockout_episodes",
                "over_ordering_episodes",
                "low_inventory_buffer_episodes",
                "mean_average_inventory",
                "mean_orders_per_day",
                "mean_profit",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("FAILURE MODE COUNTS")
    print("=" * 78)

    mode_table = (
        results.groupby(
            ["policy", "failure_mode"]
        )
        .size()
        .reset_index(name="episodes")
    )

    print(mode_table.to_string(index=False))

    print("\n" + "=" * 78)
    print("WORST DISRUPTION EPISODES")
    print("=" * 78)

    worst = (
        results[
            results["policy"].isin(
                ["PPO_v4", "PPO_v5"]
            )
        ]
        .sort_values(
            ["policy", "fill_rate"],
            ascending=[True, True],
        )
        .groupby("policy")
        .head(5)
    )

    print(
        worst[
            [
                "policy",
                "series_id",
                "fill_rate",
                "stockout_rate",
                "stockout_units",
                "average_inventory",
                "average_ordered_per_day",
                "profit",
                "failure_mode",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("INTERPRETATION")
    print("=" * 78)

    print(
        "\nThe disruption scenario applies a 1.4x demand shock and "
        "limits received replenishment to 50% of the requested order."
    )
    print(
        "The current PPO observation does not contain an explicit "
        "supply-disruption indicator, so the policy cannot directly "
        "condition on the hidden supply-cap event."
    )
    print(
        "The failure is therefore treated as a stress-test limitation, "
        "not silently relabelled as a model success."
    )
    print(
        f"At least {REQUIRED_EPISODES} episodes were required; "
        f"the current test set provides "
        f"{results[results.policy == 'PPO_v4'].shape[0]} "
        "episodes per PPO policy."
    )

    print("\nSaved:")
    print(RESULTS)
    print(SUMMARY)


if __name__ == "__main__":
    main()
