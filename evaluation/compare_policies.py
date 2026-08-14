import sys
from pathlib import Path

import pandas as pd

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# PROJECT 20 - FINAL POLICY COMPARISON
# ============================================================

print("=" * 70)
print("PROJECT 20 - FINAL POLICY COMPARISON")
print("=" * 70)

# ============================================================
# PATHS
# ============================================================

BASELINE_FILE = (
    PROJECT_ROOT
    / "baselines"
    / "baseline_results.csv"
)

NEWSVENDOR_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "newsvendor"
    / "newsvendor_results.csv"
)

PPO_V3_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "ppo_v3_results.csv"
)

PPO_V4_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "ppo_v4_results.csv"
)

PPO_V5_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "ppo_v5_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "final"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "policy_comparison.csv"
)

IMPROVEMENT_FILE = (
    OUTPUT_DIR
    / "ppo_v4_v5_improvements.csv"
)

# ============================================================
# LOAD RESULTS
# ============================================================

print("\nLoading baseline results...")
baseline = pd.read_csv(BASELINE_FILE)
print(f"Baseline rows: {len(baseline)}")

print("\nLoading Newsvendor results...")
newsvendor = pd.read_csv(NEWSVENDOR_FILE)
print(f"Newsvendor rows: {len(newsvendor)}")

print("\nLoading PPO V3 results...")
ppo_v3 = pd.read_csv(PPO_V3_FILE)
print(f"PPO V3 rows: {len(ppo_v3)}")

print("\nLoading PPO V4 results...")
ppo_v4 = pd.read_csv(PPO_V4_FILE)
print(f"PPO V4 rows: {len(ppo_v4)}")

print("\nLoading PPO V5 results...")
ppo_v5 = pd.read_csv(PPO_V5_FILE)
print(f"PPO V5 rows: {len(ppo_v5)}")

# ============================================================
# HELPER
# ============================================================

def summarize_policy(df, policy_name):
    return {
        "policy": policy_name,
        "average_reward": df["total_reward"].mean(),
        "average_stockout_rate": df["stockout_rate"].mean(),
        "average_inventory": df["average_inventory"].mean(),
        "average_total_ordered": df["total_ordered"].mean(),
        "average_steps": df["steps"].mean(),
    }


# ============================================================
# SUMMARIES
# ============================================================

baseline_summary = (
    baseline
    .groupby("policy")
    .agg(
        average_reward=("total_reward", "mean"),
        average_stockout_rate=("stockout_rate", "mean"),
        average_inventory=("average_inventory", "mean"),
        average_total_ordered=("total_ordered", "mean"),
        average_steps=("steps", "mean"),
    )
    .reset_index()
)

newsvendor_summary = pd.DataFrame([
    summarize_policy(newsvendor, "Newsvendor")
])

ppo_v3_summary = pd.DataFrame([
    summarize_policy(ppo_v3, "PPO_v3")
])

ppo_v4_summary = pd.DataFrame([
    summarize_policy(ppo_v4, "PPO_v4")
])

ppo_v5_summary = pd.DataFrame([
    summarize_policy(ppo_v5, "PPO_v5")
])

# ============================================================
# COMBINE
# ============================================================

comparison = pd.concat(
    [
        baseline_summary,
        newsvendor_summary,
        ppo_v3_summary,
        ppo_v4_summary,
        ppo_v5_summary,
    ],
    ignore_index=True,
)

# ============================================================
# DERIVED METRICS
# ============================================================

comparison["stockout_rate_percent"] = (
    comparison["average_stockout_rate"] * 100
)

comparison["average_ordered_per_day"] = (
    comparison["average_total_ordered"]
    / comparison["average_steps"].clip(lower=1)
)

# ============================================================
# ROUND
# ============================================================

numeric_columns = [
    "average_reward",
    "average_stockout_rate",
    "average_inventory",
    "average_total_ordered",
    "average_steps",
    "stockout_rate_percent",
    "average_ordered_per_day",
]

comparison[numeric_columns] = comparison[numeric_columns].round(4)

# ============================================================
# PRINT FINAL COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("FINAL POLICY COMPARISON")
print("=" * 70)

print(
    comparison.to_string(index=False)
)

# ============================================================
# PPO V4 AND V5 ROWS
# ============================================================

ppo_v4_row = comparison[
    comparison["policy"] == "PPO_v4"
].iloc[0]

ppo_v5_row = comparison[
    comparison["policy"] == "PPO_v5"
].iloc[0]

# ============================================================
# V4 / V5 IMPROVEMENT ANALYSIS
# ============================================================

improvement_rows = []

for _, row in comparison.iterrows():

    policy = row["policy"]

    if policy in ["PPO_v4", "PPO_v5"]:
        continue

    # --------------------------------------------------------
    # V4 reward improvement
    # --------------------------------------------------------

    v4_reward_improvement = (
        (
            ppo_v4_row["average_reward"]
            - row["average_reward"]
        )
        / abs(row["average_reward"])
        * 100
    )

    # --------------------------------------------------------
    # V5 reward improvement
    # --------------------------------------------------------

    v5_reward_improvement = (
        (
            ppo_v5_row["average_reward"]
            - row["average_reward"]
        )
        / abs(row["average_reward"])
        * 100
    )

    # --------------------------------------------------------
    # V4 stockout reduction
    # --------------------------------------------------------

    if row["average_stockout_rate"] > 0:

        v4_stockout_reduction = (
            (
                row["average_stockout_rate"]
                - ppo_v4_row["average_stockout_rate"]
            )
            / row["average_stockout_rate"]
            * 100
        )

        v5_stockout_reduction = (
            (
                row["average_stockout_rate"]
                - ppo_v5_row["average_stockout_rate"]
            )
            / row["average_stockout_rate"]
            * 100
        )

    else:
        v4_stockout_reduction = 0.0
        v5_stockout_reduction = 0.0

    # --------------------------------------------------------
    # Inventory change
    # --------------------------------------------------------

    if row["average_inventory"] != 0:

        v4_inventory_change = (
            (
                ppo_v4_row["average_inventory"]
                - row["average_inventory"]
            )
            / row["average_inventory"]
            * 100
        )

        v5_inventory_change = (
            (
                ppo_v5_row["average_inventory"]
                - row["average_inventory"]
            )
            / row["average_inventory"]
            * 100
        )

    else:
        v4_inventory_change = 0.0
        v5_inventory_change = 0.0

    improvement_rows.append(
        {
            "comparison_policy": policy,

            "ppo_v4_reward_improvement_percent":
                v4_reward_improvement,

            "ppo_v5_reward_improvement_percent":
                v5_reward_improvement,

            "ppo_v4_stockout_reduction_percent":
                v4_stockout_reduction,

            "ppo_v5_stockout_reduction_percent":
                v5_stockout_reduction,

            "ppo_v4_inventory_change_percent":
                v4_inventory_change,

            "ppo_v5_inventory_change_percent":
                v5_inventory_change,
        }
    )

improvements = pd.DataFrame(
    improvement_rows
)

# ============================================================
# PPO V4 VS V5 DIRECT COMPARISON
# ============================================================

v4_vs_v5_reward_change = (
    (
        ppo_v5_row["average_reward"]
        - ppo_v4_row["average_reward"]
    )
    / abs(ppo_v4_row["average_reward"])
    * 100
)

v4_vs_v5_stockout_change = (
    (
        ppo_v5_row["average_stockout_rate"]
        - ppo_v4_row["average_stockout_rate"]
    )
    / ppo_v4_row["average_stockout_rate"]
    * 100
)

v4_vs_v5_inventory_change = (
    (
        ppo_v5_row["average_inventory"]
        - ppo_v4_row["average_inventory"]
    )
    / ppo_v4_row["average_inventory"]
    * 100
)

# ============================================================
# PRINT IMPROVEMENTS
# ============================================================

print("\n" + "=" * 70)
print("PPO V4 / V5 IMPROVEMENT ANALYSIS")
print("=" * 70)

print(
    improvements.round(2).to_string(index=False)
)

# ============================================================
# BEST POLICIES
# ============================================================

best_reward_policy = comparison.loc[
    comparison["average_reward"].idxmax(),
    "policy"
]

best_stockout_policy = comparison.loc[
    comparison["average_stockout_rate"].idxmin(),
    "policy"
]

lowest_inventory_policy = comparison.loc[
    comparison["average_inventory"].idxmin(),
    "policy"
]

# ============================================================
# SAVE
# ============================================================

comparison.to_csv(
    OUTPUT_FILE,
    index=False
)

improvements.to_csv(
    IMPROVEMENT_FILE,
    index=False
)

# ============================================================
# FINAL VERDICT
# ============================================================

print("\n" + "=" * 70)
print("FINAL VERDICT")
print("=" * 70)

print(
    f"\nBest average reward policy: "
    f"{best_reward_policy}"
)

print(
    f"Best stockout policy: "
    f"{best_stockout_policy}"
)

print(
    f"Lowest average inventory policy: "
    f"{lowest_inventory_policy}"
)

print("\nPPO V4:")
print(
    f"  Average reward: "
    f"{ppo_v4_row['average_reward']:.2f}"
)
print(
    f"  Stockout rate: "
    f"{ppo_v4_row['stockout_rate_percent']:.2f}%"
)
print(
    f"  Average inventory: "
    f"{ppo_v4_row['average_inventory']:.2f}"
)
print(
    f"  Average units/day: "
    f"{ppo_v4_row['average_ordered_per_day']:.2f}"
)

print("\nPPO V5:")
print(
    f"  Average reward: "
    f"{ppo_v5_row['average_reward']:.2f}"
)
print(
    f"  Stockout rate: "
    f"{ppo_v5_row['stockout_rate_percent']:.2f}%"
)
print(
    f"  Average inventory: "
    f"{ppo_v5_row['average_inventory']:.2f}"
)
print(
    f"  Average units/day: "
    f"{ppo_v5_row['average_ordered_per_day']:.2f}"
)

print("\nPPO V5 vs PPO V4:")
print(
    f"  Reward change: "
    f"{v4_vs_v5_reward_change:+.2f}%"
)
print(
    f"  Stockout-rate change: "
    f"{v4_vs_v5_stockout_change:+.2f}%"
)
print(
    f"  Inventory change: "
    f"{v4_vs_v5_inventory_change:+.2f}%"
)

print(
    "\nPPO V4 remains the stronger service-level policy, "
    "while PPO V5 provides a lower-inventory, higher-reward "
    "alternative under the Optuna-informed cost structure."
)

print("\nComparison saved to:")
print(OUTPUT_FILE)

print("\nImprovements saved to:")
print(IMPROVEMENT_FILE)

print("\n" + "=" * 70)
print("POLICY COMPARISON COMPLETE")
print("=" * 70)