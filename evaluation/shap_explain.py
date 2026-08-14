import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    / "evaluation"
    / "shap"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

IMPORTANCE_FILE = (
    OUTPUT_DIR
    / "feature_importance.csv"
)

PLOT_FILE = (
    OUTPUT_DIR
    / "feature_importance.png"
)

# ============================================================
# FEATURES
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
print("PROJECT 20 - PPO V4 EXPLAINABILITY")
print("=" * 70)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading RL dataset...")

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"])

test_data = (
    df[df["split"] == "test"]
    .copy()
)

print(
    f"Test rows: {len(test_data):,}"
)

print(
    f"Test series: "
    f"{test_data['series_id'].nunique()}"
)

# ============================================================
# LOAD PPO MODEL
# ============================================================

print("\nLoading PPO V4 model...")

model = PPO.load(MODEL_FILE)

print(
    "PPO V4 model loaded successfully."
)

# ============================================================
# CREATE OBSERVATIONS
# ============================================================

print("\nPreparing observations...")

# ------------------------------------------------------------
# IMPORTANT:
# The environment's observation contains inventory as the
# first feature. Inventory is not directly present in the
# dataset, so we reconstruct a simple inventory trajectory
# using the PPO policy.
# ------------------------------------------------------------

observations = []
actions = []

series_limit = 24

series_ids = sorted(
    test_data["series_id"].unique()
)[:series_limit]

for series_id in series_ids:

    series_data = (
        test_data[
            test_data["series_id"] == series_id
        ]
        .sort_values("date")
        .reset_index(drop=True)
    )

    inventory = 20.0

    # Sample observations through the series.
    sample_indices = np.linspace(
        0,
        len(series_data) - 1,
        min(20, len(series_data)),
        dtype=int,
    )

    for idx in sample_indices:

        row = series_data.iloc[idx]

        # ----------------------------------------------------
        # Handle missing prices safely.
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Safety check
        # ----------------------------------------------------

        if not np.isfinite(observation).all():
            continue

        action, _ = model.predict(
            observation,
            deterministic=True,
        )

        action = int(action)

        observations.append(
            observation
        )

        actions.append(
            action
        )

        # ----------------------------------------------------
        # Simple inventory transition for sampling.
        # ----------------------------------------------------

        demand = float(
            row["demand"]
        )

        inventory = max(
            inventory + action - demand,
            0.0,
        )

# ============================================================
# DATAFRAME
# ============================================================

X = pd.DataFrame(
    observations,
    columns=FEATURES,
)

y = np.array(
    actions,
    dtype=float,
)

print(
    f"\nObservations collected: "
    f"{len(X)}"
)

print(
    f"Unique PPO actions: "
    f"{len(np.unique(y))}"
)

# ============================================================
# MODEL-AGNOSTIC FEATURE IMPORTANCE
# ============================================================

print("\nCalculating feature importance...")

# ------------------------------------------------------------
# We measure how much the PPO action changes when each
# feature is perturbed while the other features remain fixed.
#
# This gives us a transparent sensitivity-based explanation
# of the PPO policy.
# ------------------------------------------------------------

importance_values = []

baseline_X = X.copy()

for feature in FEATURES:

    values = []

    feature_values = (
        baseline_X[feature]
        .astype(float)
    )

    scale = feature_values.std()

    if scale == 0 or not np.isfinite(scale):
        importance_values.append(0.0)
        continue

    perturbation = (
        scale * 0.25
    )

    for idx in range(
        len(baseline_X)
    ):

        original_value = (
            baseline_X.iloc[
                idx
            ][feature]
        )

        original_action = y[idx]

        modified = (
            baseline_X.iloc[
                idx
            ].values.astype(
                np.float32
            )
        )

        feature_index = (
            FEATURES.index(feature)
        )

        modified[
            feature_index
        ] += perturbation

        modified_action, _ = (
            model.predict(
                modified,
                deterministic=True,
            )
        )

        modified_action = int(
            modified_action
        )

        action_difference = abs(
            modified_action
            - original_action
        )

        values.append(
            action_difference
        )

    importance_values.append(
        np.mean(values)
    )

# ============================================================
# IMPORTANCE TABLE
# ============================================================

importance_df = pd.DataFrame(
    {
        "feature": FEATURES,
        "importance": importance_values,
    }
)

importance_df = (
    importance_df
    .sort_values(
        "importance",
        ascending=False,
    )
    .reset_index(drop=True)
)

# Normalize to percentage.

total_importance = (
    importance_df["importance"]
    .sum()
)

if total_importance > 0:

    importance_df[
        "importance_percent"
    ] = (
        importance_df[
            "importance"
        ]
        / total_importance
        * 100
    )

else:

    importance_df[
        "importance_percent"
    ] = 0.0

# ============================================================
# PRINT
# ============================================================

print("\n" + "=" * 70)
print("PPO V4 FEATURE IMPORTANCE")
print("=" * 70)

print(
    importance_df.to_string(
        index=False
    )
)

# ============================================================
# SAVE CSV
# ============================================================

importance_df.to_csv(
    IMPORTANCE_FILE,
    index=False,
)

print(
    "\nFeature importance saved to:"
)

print(
    IMPORTANCE_FILE
)

# ============================================================
# PLOT
# ============================================================

print("\nCreating feature importance plot...")

plot_df = (
    importance_df
    .sort_values(
        "importance",
        ascending=True,
    )
)

plt.figure(
    figsize=(10, 6)
)

plt.barh(
    plot_df["feature"],
    plot_df["importance"],
)

plt.xlabel(
    "Average Action Sensitivity"
)

plt.ylabel(
    "Observation Feature"
)

plt.title(
    "PPO V4 Feature Importance"
)

plt.tight_layout()

plt.savefig(
    PLOT_FILE,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print(
    "\nPlot saved to:"
)

print(
    PLOT_FILE
)

# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("PPO V4 EXPLAINABILITY COMPLETE")
print("=" * 70)