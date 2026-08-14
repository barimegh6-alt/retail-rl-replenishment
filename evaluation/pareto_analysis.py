"""
PROJECT 20 - BUSINESS / SUSTAINABILITY PARETO ANALYSIS

Combines the completed business KPI and sustainability evaluations.

Primary trade-off:
    maximize fill rate
    maximize profit
    minimize overstock / estimated disposal CO2e

A policy is Pareto-dominated when another policy is at least as good on
all three objectives and strictly better on at least one.

The script also produces a practical shortlist based on the official
service target (>=95% fill rate) and profit-improvement target (>=10%
vs (s,S)).

Outputs:
    evaluation/pareto/pareto_policy_results.csv
    evaluation/pareto/pareto_frontier.csv
    evaluation/pareto/pareto_summary.csv
    evaluation/pareto/pareto_frontier.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BUSINESS_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "business_kpis"
    / "business_kpi_summary.csv"
)

SUSTAINABILITY_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "sustainability"
    / "sustainability_summary.csv"
)

OUT_DIR = PROJECT_ROOT / "evaluation" / "pareto"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = OUT_DIR / "pareto_policy_results.csv"
FRONTIER_FILE = OUT_DIR / "pareto_frontier.csv"
SUMMARY_FILE = OUT_DIR / "pareto_summary.csv"
PLOT_FILE = OUT_DIR / "pareto_frontier.png"


def pareto_efficient(df):
    """
    Multi-objective Pareto check.

    Objectives:
        profit: maximize
        fill_rate: maximize
        overstock: minimize
    """
    values = df[
        [
            "total_profit",
            "fill_rate",
            "overstock_inventory_units",
        ]
    ].to_numpy(dtype=float)

    efficient = []

    for i in range(len(values)):
        dominated = False

        for j in range(len(values)):
            if i == j:
                continue

            profit_better_or_equal = (
                values[j, 0] >= values[i, 0]
            )
            fill_better_or_equal = (
                values[j, 1] >= values[i, 1]
            )
            overstock_better_or_equal = (
                values[j, 2] <= values[i, 2]
            )

            strictly_better = (
                values[j, 0] > values[i, 0]
                or values[j, 1] > values[i, 1]
                or values[j, 2] < values[i, 2]
            )

            if (
                profit_better_or_equal
                and fill_better_or_equal
                and overstock_better_or_equal
                and strictly_better
            ):
                dominated = True
                break

        efficient.append(not dominated)

    return np.array(efficient, dtype=bool)


def main():
    print("=" * 78)
    print("PROJECT 20 - PARETO BUSINESS / SUSTAINABILITY ANALYSIS")
    print("=" * 78)

    if not BUSINESS_FILE.exists():
        raise FileNotFoundError(BUSINESS_FILE)

    if not SUSTAINABILITY_FILE.exists():
        raise FileNotFoundError(SUSTAINABILITY_FILE)

    business = pd.read_csv(BUSINESS_FILE)
    sustainability = pd.read_csv(SUSTAINABILITY_FILE)

    # Keep one canonical record per policy.
    sustainability_cols = [
        "policy",
        "overstock_inventory_units",
        "estimated_disposal_co2e_kg",
        "stockout_rate",
        "fill_rate",
        "average_inventory",
    ]

    sustainability = sustainability[
        sustainability_cols
    ].copy()

    # Business KPI file is the source of profit and official objective.
    business_cols = [
        "policy",
        "total_profit",
        "fill_rate",
        "stockout_rate",
        "average_inventory",
        "total_ordered",
        "profit_improvement_vs_s_S_percent",
        "official_objective_pass",
    ]

    business = business[business_cols].copy()

    # Avoid duplicate metric columns after merge.
    sustainability = sustainability.rename(
        columns={
            "fill_rate": "sustainability_fill_rate",
            "stockout_rate": "sustainability_stockout_rate",
            "average_inventory": "sustainability_average_inventory",
        }
    )

    merged = business.merge(
        sustainability,
        on="policy",
        how="inner",
    )

    # Use business KPI values as canonical fill/stockout/inventory.
    merged["fill_rate"] = merged[
        "fill_rate"
    ].astype(float)

    merged["stockout_rate"] = merged[
        "stockout_rate"
    ].astype(float)

    merged["total_profit"] = merged[
        "total_profit"
    ].astype(float)

    merged["overstock_inventory_units"] = merged[
        "overstock_inventory_units"
    ].astype(float)

    merged["estimated_disposal_co2e_kg"] = merged[
        "estimated_disposal_co2e_kg"
    ].astype(float)

    # Official objective.
    merged["service_target_pass"] = (
        merged["fill_rate"] >= 0.95
    )

    merged["profit_target_pass"] = (
        merged["profit_improvement_vs_s_S_percent"]
        >= 10.0
    )

    merged["official_objective_pass"] = (
        merged["service_target_pass"]
        & merged["profit_target_pass"]
    )

    merged["pareto_efficient"] = pareto_efficient(
        merged
    )

    # Sustainability factor is constant in the current evaluator, so
    # estimated CO2e and overstock have the same ranking.
    merged["co2e_is_proxy"] = True

    # Practical selection:
    # First prefer policies passing official objective.
    # Among those, identify the one with the lowest overstock.
    passing = merged[
        merged["official_objective_pass"]
    ].copy()

    if not passing.empty:
        practical_choice = passing.sort_values(
            [
                "overstock_inventory_units",
                "total_profit",
            ],
            ascending=[
                True,
                False,
            ],
        ).iloc[0]["policy"]
    else:
        practical_choice = None

    # Frontier data.
    frontier = merged[
        merged["pareto_efficient"]
    ].copy()

    merged.to_csv(
        RESULTS_FILE,
        index=False,
    )

    frontier.to_csv(
        FRONTIER_FILE,
        index=False,
    )

    # Create summary.
    summary_rows = []

    for _, row in merged.iterrows():
        summary_rows.append(
            {
                "policy": row["policy"],
                "profit": row["total_profit"],
                "fill_rate_percent": row["fill_rate"] * 100,
                "stockout_rate_percent": row["stockout_rate"] * 100,
                "average_inventory": row["average_inventory"],
                "overstock_proxy_units": row[
                    "overstock_inventory_units"
                ],
                "estimated_disposal_co2e_kg": row[
                    "estimated_disposal_co2e_kg"
                ],
                "profit_improvement_vs_s_S_percent": row[
                    "profit_improvement_vs_s_S_percent"
                ],
                "official_objective_pass": row[
                    "official_objective_pass"
                ],
                "pareto_efficient": row[
                    "pareto_efficient"
                ],
                "practical_shortlist": (
                    row["official_objective_pass"]
                ),
                "recommended_balanced_policy": (
                    row["policy"] == practical_choice
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    # Plot: fill rate vs overstock, with profit labels.
    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for _, row in merged.iterrows():
        marker = (
            "*"
            if row["pareto_efficient"]
            else "o"
        )

        ax.scatter(
            row["overstock_inventory_units"],
            row["fill_rate"] * 100,
            s=180 if row["pareto_efficient"] else 100,
            marker=marker,
        )

        ax.annotate(
            str(row["policy"]),
            (
                row["overstock_inventory_units"],
                row["fill_rate"] * 100,
            ),
            xytext=(7, 7),
            textcoords="offset points",
        )

    # Official fill target.
    ax.axhline(
        95,
        linestyle="--",
        linewidth=1,
        label="Official fill-rate target (95%)",
    )

    ax.set_xlabel(
        "Overstock inventory proxy (units)"
    )
    ax.set_ylabel(
        "Fill rate (%)"
    )
    ax.set_title(
        "Project 20: Business Service vs Sustainability Trade-off"
    )
    ax.grid(
        alpha=0.25
    )
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        PLOT_FILE,
        dpi=180,
    )
    plt.close(fig)

    print("\n" + "=" * 78)
    print("PARETO RESULTS")
    print("=" * 78)

    print(
        merged[
            [
                "policy",
                "total_profit",
                "fill_rate",
                "overstock_inventory_units",
                "estimated_disposal_co2e_kg",
                "profit_improvement_vs_s_S_percent",
                "official_objective_pass",
                "pareto_efficient",
            ]
        ]
        .sort_values(
            "total_profit",
            ascending=False,
        )
        .to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("PARETO-EFFICIENT POLICIES")
    print("=" * 78)

    print(
        frontier[
            [
                "policy",
                "total_profit",
                "fill_rate",
                "overstock_inventory_units",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("OFFICIAL-OBJECTIVE SHORTLIST")
    print("=" * 78)

    if passing.empty:
        print(
            "No policy simultaneously passes the current "
            "95% fill-rate and >=10% profit-improvement targets."
        )
    else:
        print(
            passing[
                [
                    "policy",
                    "total_profit",
                    "fill_rate",
                    "overstock_inventory_units",
                    "profit_improvement_vs_s_S_percent",
                ]
            ]
            .sort_values(
                "overstock_inventory_units"
            )
            .to_string(index=False)
        )

        print(
            f"\nBalanced recommendation under the current "
            f"criteria: {practical_choice}"
        )

    print("\nNOTE:")
    print(
        "Estimated disposal CO2e is a proxy based on the configured "
        "disposal-carbon factor; it is not a measured carbon footprint."
    )

    print("\nSaved:")
    print(RESULTS_FILE)
    print(FRONTIER_FILE)
    print(SUMMARY_FILE)
    print(PLOT_FILE)


if __name__ == "__main__":
    main()
