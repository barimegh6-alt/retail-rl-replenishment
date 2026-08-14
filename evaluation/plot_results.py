import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


# ============================================================
# PROJECT 20 - FINAL RESULTS VISUALIZATION
# ============================================================

print("=" * 70)
print("PROJECT 20 - FINAL RESULTS VISUALIZATION")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "final_policy_comparison.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "plots"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading final policy comparison...")

df = pd.read_csv(
    INPUT_FILE
)


# ============================================================
# CLEAN POLICY NAMES
# ============================================================

policy_order = [
    "no_order",
    "fixed_order",
    "s_S",
    "PPO_v3",
    "PPO_v4",
]

df["policy"] = pd.Categorical(
    df["policy"],
    categories=policy_order,
    ordered=True
)

df = df.sort_values(
    "policy"
)


display_names = {
    "no_order": "No Order",
    "fixed_order": "Fixed Order",
    "s_S": "(s,S)",
    "PPO_v3": "PPO V3",
    "PPO_v4": "PPO V4",
}

labels = [
    display_names[p]
    for p in df["policy"]
]


# ============================================================
# HELPER FUNCTION
# ============================================================

def create_bar_chart(
    values,
    title,
    ylabel,
    filename
):

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        labels,
        values
    )

    plt.title(
        title,
        fontsize=16
    )

    plt.ylabel(
        ylabel,
        fontsize=12
    )

    plt.xticks(
        rotation=15
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )


# ============================================================
# 1. REWARD
# ============================================================

create_bar_chart(
    df["average_reward"],
    "Average Reward by Inventory Policy",
    "Average Reward",
    "01_average_reward.png"
)


# ============================================================
# 2. STOCKOUT RATE
# ============================================================

create_bar_chart(
    df["stockout_rate_percent"],
    "Stockout Rate by Inventory Policy",
    "Stockout Rate (%)",
    "02_stockout_rate.png"
)


# ============================================================
# 3. AVERAGE INVENTORY
# ============================================================

create_bar_chart(
    df["average_inventory"],
    "Average Inventory by Inventory Policy",
    "Average Inventory",
    "03_average_inventory.png"
)


# ============================================================
# 4. ORDERING RATE
# ============================================================

create_bar_chart(
    df["average_ordered_per_day"],
    "Average Units Ordered per Day",
    "Units Ordered per Day",
    "04_units_ordered_per_day.png"
)


# ============================================================
# FINAL TABLE
# ============================================================

final_table = df[
    [
        "policy",
        "average_reward",
        "stockout_rate_percent",
        "average_inventory",
        "average_ordered_per_day",
    ]
].copy()


final_table["policy"] = final_table[
    "policy"
].map(
    display_names
)


final_table = final_table.rename(
    columns={
        "policy": "Policy",
        "average_reward": "Average Reward",
        "stockout_rate_percent": "Stockout Rate (%)",
        "average_inventory": "Average Inventory",
        "average_ordered_per_day": "Units Ordered / Day",
    }
)


final_table = final_table.round(
    2
)


TABLE_FILE = (
    OUTPUT_DIR
    / "final_results_table.csv"
)


final_table.to_csv(
    TABLE_FILE,
    index=False
)


print(
    f"\nSaved: {TABLE_FILE}"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("VISUALIZATION COMPLETE")
print("=" * 70)

print(
    f"\nAll plots saved in:"
)

print(
    OUTPUT_DIR
)