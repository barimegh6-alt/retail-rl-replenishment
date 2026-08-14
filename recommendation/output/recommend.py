import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))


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
    / "ppo_inventory_v4.zip"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "recommendation"
    / "outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# FEATURES USED BY PPO
# ============================================================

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


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("PROJECT 20 - AI REPLENISHMENT RECOMMENDATION ENGINE")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading RL dataset...")

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"])

print(
    f"Dataset rows: {len(df):,}"
)

print(
    f"Series: {df['series_id'].nunique()}"
)


# ============================================================
# LOAD PPO V4
# ============================================================

print("\nLoading PPO V4 model...")

model = PPO.load(MODEL_FILE)

print(
    "PPO V4 model loaded successfully."
)


# ============================================================
# AVAILABLE SERIES
# ============================================================

series_ids = sorted(
    df["series_id"]
    .dropna()
    .unique()
)

print(
    f"\nAvailable item-store series: "
    f"{len(series_ids)}"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_latest_series_data(series_id):
    """
    Return the chronological data for one item-store series.
    """

    series_data = (
        df[
            df["series_id"] == series_id
        ]
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )

    if series_data.empty:
        raise ValueError(
            f"Series not found: {series_id}"
        )

    return series_data


def reconstruct_inventory(series_data):
    """
    Reconstruct a simple inventory trajectory using the
    PPO policy.

    This is used to estimate the current inventory state
    when historical inventory is not explicitly stored in
    the RL dataset.
    """

    inventory = 20.0

    inventories = []

    for _, row in series_data.iterrows():

        inventories.append(
            inventory
        )

        sell_price = row["sell_price"]

        if pd.isna(sell_price):
            sell_price = 0.0

        observation = np.array(
            [
                inventory,
                row["lag_1"],
                row["lag_7"],
                row["rolling_7d"],
                row["rolling_28d"],
                sell_price,
                row["promotion"],
                row["snap"],
                row["day_of_week"],
            ],
            dtype=np.float32,
        )

        if not np.isfinite(
            observation
        ).all():

            action = 0

        else:

            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            action = int(action)

        demand = float(
            row["demand"]
        )

        inventory = max(
            inventory + action - demand,
            0.0,
        )

    return inventories


def calculate_risk(
    inventory,
    recent_demand,
    rolling_7d,
    recommended_order,
):
    """
    Estimate stockout risk using demand coverage.

    This is a business-risk indicator, not a second ML model.
    """

    available_inventory = (
        inventory
        + recommended_order
    )

    demand_reference = max(
        recent_demand,
        rolling_7d,
        1.0,
    )

    coverage = (
        available_inventory
        / demand_reference
    )

    if coverage < 0.50:
        risk = "CRITICAL"

    elif coverage < 1.00:
        risk = "HIGH"

    elif coverage < 1.50:
        risk = "MEDIUM"

    else:
        risk = "LOW"

    return risk, coverage


def generate_recommendation(
    series_id
):
    """
    Generate a complete PPO replenishment recommendation
    for the latest observation of an item-store series.
    """

    series_data = get_latest_series_data(
        series_id
    )

    # --------------------------------------------------------
    # Reconstruct inventory trajectory.
    # --------------------------------------------------------

    inventories = reconstruct_inventory(
        series_data
    )

    series_data[
        "reconstructed_inventory"
    ] = inventories

    # --------------------------------------------------------
    # Latest state.
    # --------------------------------------------------------

    row = series_data.iloc[-1]

    inventory = float(
        row[
            "reconstructed_inventory"
        ]
    )

    lag_1 = float(
        row["lag_1"]
    )

    lag_7 = float(
        row["lag_7"]
    )

    rolling_7d = float(
        row["rolling_7d"]
    )

    rolling_28d = float(
        row["rolling_28d"]
    )

    sell_price = row[
        "sell_price"
    ]

    if pd.isna(sell_price):
        sell_price = 0.0

    promotion = float(
        row["promotion"]
    )

    snap = float(
        row["snap"]
    )

    day_of_week = float(
        row["day_of_week"]
    )

    # --------------------------------------------------------
    # Build PPO observation.
    # --------------------------------------------------------

    observation = np.array(
        [
            inventory,
            lag_1,
            lag_7,
            rolling_7d,
            rolling_28d,
            float(sell_price),
            promotion,
            snap,
            day_of_week,
        ],
        dtype=np.float32,
    )

    if not np.isfinite(
        observation
    ).all():

        raise ValueError(
            "Latest observation contains "
            "invalid numeric values."
        )

    # --------------------------------------------------------
    # PPO recommendation.
    # --------------------------------------------------------

    action, _ = model.predict(
        observation,
        deterministic=True,
    )

    recommended_order = int(
        action
    )

    # --------------------------------------------------------
    # Demand indicators.
    # --------------------------------------------------------

    recent_demand = lag_1

    demand_7d = lag_7

    demand_rolling_7d = rolling_7d

    demand_rolling_28d = rolling_28d

    # --------------------------------------------------------
    # Risk.
    # --------------------------------------------------------

    risk, coverage = calculate_risk(
        inventory=inventory,
        recent_demand=recent_demand,
        rolling_7d=demand_rolling_7d,
        recommended_order=recommended_order,
    )

    # --------------------------------------------------------
    # Demand trend.
    # --------------------------------------------------------

    if demand_rolling_7d > (
        demand_rolling_28d * 1.10
    ):

        demand_trend = "INCREASING"

    elif demand_rolling_7d < (
        demand_rolling_28d * 0.90
    ):

        demand_trend = "DECREASING"

    else:

        demand_trend = "STABLE"

    # --------------------------------------------------------
    # Recommendation explanation.
    # --------------------------------------------------------

    explanation = []

    if inventory < demand_rolling_7d:

        explanation.append(
            "Current inventory is below "
            "recent weekly demand."
        )

    if demand_rolling_7d > (
        demand_rolling_28d * 1.10
    ):

        explanation.append(
            "Recent demand is trending "
            "above the longer-term demand level."
        )

    if lag_1 > demand_rolling_28d:

        explanation.append(
            "The latest demand observation "
            "is above the long-term average."
        )

    if recommended_order == 0:

        explanation.append(
            "PPO currently recommends "
            "no additional order."
        )

    else:

        explanation.append(
            f"PPO recommends ordering "
            f"{recommended_order} units."
        )

    if not explanation:

        explanation.append(
            "PPO recommendation is based on "
            "the current demand and inventory state."
        )

    # --------------------------------------------------------
    # Result.
    # --------------------------------------------------------

    result = {
        "series_id": series_id,
        "date": row["date"],
        "inventory": inventory,
        "lag_1": lag_1,
        "lag_7": lag_7,
        "rolling_7d": rolling_7d,
        "rolling_28d": rolling_28d,
        "sell_price": float(sell_price),
        "promotion": promotion,
        "snap": snap,
        "day_of_week": day_of_week,
        "recommended_order": recommended_order,
        "stockout_risk": risk,
        "inventory_coverage": coverage,
        "demand_trend": demand_trend,
        "explanation": " ".join(
            explanation
        ),
    }

    return result


# ============================================================
# DEMO RECOMMENDATION
# ============================================================

# Use the first available series for the initial test.

demo_series = series_ids[0]

print(
    f"\nGenerating demo recommendation for:"
)

print(
    demo_series
)

recommendation = generate_recommendation(
    demo_series
)


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 70)
print("AI REPLENISHMENT RECOMMENDATION")
print("=" * 70)

print(
    f"\nSeries: "
    f"{recommendation['series_id']}"
)

print(
    f"Date: "
    f"{recommendation['date'].date()}"
)

print(
    f"\nCurrent inventory: "
    f"{recommendation['inventory']:.2f}"
)

print(
    f"Latest demand: "
    f"{recommendation['lag_1']:.2f}"
)

print(
    f"7-day demand signal: "
    f"{recommendation['lag_7']:.2f}"
)

print(
    f"7-day rolling demand: "
    f"{recommendation['rolling_7d']:.2f}"
)

print(
    f"28-day rolling demand: "
    f"{recommendation['rolling_28d']:.2f}"
)

print(
    f"\nDemand trend: "
    f"{recommendation['demand_trend']}"
)

print(
    f"Stockout risk: "
    f"{recommendation['stockout_risk']}"
)

print(
    f"Inventory coverage: "
    f"{recommendation['inventory_coverage']:.2f}x"
)

print(
    "\n" + "-" * 70
)

print(
    f"AI RECOMMENDED ORDER: "
    f"{recommendation['recommended_order']} units"
)

print(
    "-" * 70
)

print(
    "\nWhy?"
)

print(
    recommendation["explanation"]
)


# ============================================================
# SAVE DEMO RECOMMENDATION
# ============================================================

OUTPUT_FILE = (
    OUTPUT_DIR
    / "demo_recommendation.csv"
)

pd.DataFrame(
    [recommendation]
).to_csv(
    OUTPUT_FILE,
    index=False,
)

print(
    "\nRecommendation saved to:"
)

print(
    OUTPUT_FILE
)

print("\n" + "=" * 70)
print("RECOMMENDATION ENGINE COMPLETE")
print("=" * 70)