"""
PROJECT 20 - OFFICIAL SHAP VALIDATION

Validates the explainability requirement using model-agnostic SHAP
(KernelExplainer) on PPO V4.

Requirement checked:
- >=100 state vectors
- demand-forecast features dominate inventory features in >=70%
  of sampled states

Demand-forecast group:
    lag_1, lag_7, rolling_7d, rolling_28d

Inventory group:
    inventory

Outputs:
    evaluation/shap/official_shap_values.csv
    evaluation/shap/official_shap_validation.csv
    evaluation/shap/official_shap_summary.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "rl_dataset.csv"
MODEL_FILE = PROJECT_ROOT / "training" / "models" / "ppo_inventory_v4.zip"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "shap"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALUES_FILE = OUTPUT_DIR / "official_shap_values.csv"
VALIDATION_FILE = OUTPUT_DIR / "official_shap_validation.csv"
PLOT_FILE = OUTPUT_DIR / "official_shap_summary.png"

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

DEMAND_FEATURES = [
    "lag_1",
    "lag_7",
    "rolling_7d",
    "rolling_28d",
]

MIN_STATES = 100
TARGET_PERCENT = 70.0
MAX_STATES = 120


def clean_value(value):
    try:
        value = float(value)
        if np.isfinite(value):
            return value
    except Exception:
        pass
    return 0.0


def build_observation(row, inventory):
    return np.array(
        [
            inventory,
            clean_value(row["lag_1"]),
            clean_value(row["lag_7"]),
            clean_value(row["rolling_7d"]),
            clean_value(row["rolling_28d"]),
            clean_value(row["sell_price"]),
            clean_value(row["promotion"]),
            clean_value(row["snap"]),
            clean_value(row["day_of_week"]),
        ],
        dtype=np.float32,
    )


def main():
    print("=" * 78)
    print("PROJECT 20 - OFFICIAL SHAP VALIDATION")
    print("=" * 78)

    try:
        import shap  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "SHAP is not installed. Run: pip install shap"
        )

    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"])

    test_data = df[
        df["split"].astype(str).str.lower() == "test"
    ].copy()

    model = PPO.load(MODEL_FILE)

    # Reconstruct the same simple inventory trajectory used by the
    # existing project SHAP script.
    observations = []
    metadata = []

    series_ids = sorted(
        test_data["series_id"].dropna().unique()
    )

    for series_id in series_ids:
        series_data = (
            test_data[
                test_data["series_id"] == series_id
            ]
            .sort_values("date")
            .reset_index(drop=True)
        )

        inventory = 20.0

        sample_indices = np.linspace(
            0,
            len(series_data) - 1,
            min(20, len(series_data)),
            dtype=int,
        )

        for idx in sample_indices:
            row = series_data.iloc[idx]

            observation = build_observation(
                row,
                inventory,
            )

            if not np.isfinite(observation).all():
                continue

            observations.append(observation)
            metadata.append(
                {
                    "series_id": series_id,
                    "date": row["date"],
                }
            )

            demand = max(
                clean_value(row["demand"]),
                0.0,
            )

            # Same simple trajectory update as the existing
            # project explainability script.
            action = int(
                model.predict(
                    observation,
                    deterministic=True,
                )[0]
            )

            order_quantity = int(
                round(
                    max(
                        clean_value(row["rolling_7d"]),
                        0.0,
                    )
                    * (action * 0.2)
                )
            )

            inventory = max(
                inventory + order_quantity - demand,
                0.0,
            )

    X = np.asarray(
        observations,
        dtype=np.float32,
    )

    if len(X) < MIN_STATES:
        raise RuntimeError(
            f"Only {len(X)} valid states were collected; "
            f"need at least {MIN_STATES}."
        )

    # Keep a deterministic >=100-state sample.
    if len(X) > MAX_STATES:
        indices = np.linspace(
            0,
            len(X) - 1,
            MAX_STATES,
            dtype=int,
        )
        X = X[indices]
        metadata = [
            metadata[i]
            for i in indices
        ]

    print(f"\nValid SHAP states: {len(X)}")

    def predict_action(batch):
        batch = np.asarray(batch)

        predictions = []

        for observation in batch:
            action = int(
                model.predict(
                    observation.astype(np.float32),
                    deterministic=True,
                )[0]
            )
            predictions.append(float(action))

        return np.asarray(predictions)

    # Small deterministic background set.
    background_count = min(30, len(X))
    background_indices = np.linspace(
        0,
        len(X) - 1,
        background_count,
        dtype=int,
    )

    background = X[background_indices]

    print(
        f"SHAP background states: {len(background)}"
    )
    print(
        "Calculating Kernel SHAP values..."
    )

    explainer = shap.KernelExplainer(
        predict_action,
        background,
    )

    shap_values = explainer.shap_values(
        X,
        nsamples=100,
        silent=True,
    )

    # SHAP versions may return either ndarray or list.
    if isinstance(shap_values, list):
        values = np.asarray(shap_values[0])
    else:
        values = np.asarray(shap_values)

    values = np.squeeze(values)

    if values.ndim != 2:
        raise RuntimeError(
            f"Unexpected SHAP shape: {values.shape}"
        )

    if values.shape[1] != len(FEATURES):
        raise RuntimeError(
            f"Expected {len(FEATURES)} features, "
            f"got {values.shape[1]}"
        )

    abs_values = np.abs(values)

    # Per-state group comparison.
    feature_index = {
        feature: FEATURES.index(feature)
        for feature in FEATURES
    }

    demand_indices = [
        feature_index[f]
        for f in DEMAND_FEATURES
    ]

    inventory_index = feature_index["inventory"]

    demand_importance = (
        abs_values[:, demand_indices].sum(axis=1)
    )

    inventory_importance = (
        abs_values[:, inventory_index]
    )

    demand_dominates = (
        demand_importance
        > inventory_importance
    )

    # If both are exactly zero, that state has no evidence of
    # dominance and is therefore not counted as a pass.
    valid_comparison = (
        (demand_importance + inventory_importance)
        > 0
    )

    dominance_percent = (
        demand_dominates.mean() * 100.0
    )

    valid_dominance_percent = (
        demand_dominates[valid_comparison].mean() * 100.0
        if valid_comparison.any()
        else 0.0
    )

    rows = []

    for i in range(len(X)):
        row = {
            "state_index": i,
            "series_id": metadata[i]["series_id"],
            "date": metadata[i]["date"],
            "demand_group_importance": demand_importance[i],
            "inventory_importance": inventory_importance[i],
            "demand_dominates_inventory": bool(
                demand_dominates[i]
            ),
            "comparison_nonzero": bool(
                valid_comparison[i]
            ),
        }

        for j, feature in enumerate(FEATURES):
            row[f"shap_{feature}"] = values[i, j]

        rows.append(row)

    values_df = pd.DataFrame(rows)

    # Aggregate mean absolute SHAP importance.
    mean_abs = abs_values.mean(axis=0)

    summary_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "mean_abs_shap": mean_abs,
        }
    )

    summary_df["importance_percent"] = (
        summary_df["mean_abs_shap"]
        / summary_df["mean_abs_shap"].sum()
        * 100.0
    )

    values_df.to_csv(
        VALUES_FILE,
        index=False,
    )

    validation = pd.DataFrame(
        [
            {
                "states_evaluated": len(X),
                "states_with_nonzero_group_comparison": int(
                    valid_comparison.sum()
                ),
                "states_demand_features_dominate": int(
                    demand_dominates.sum()
                ),
                "demand_dominance_percent_all_states":
                    dominance_percent,
                "demand_dominance_percent_nonzero_states":
                    valid_dominance_percent,
                "required_states": MIN_STATES,
                "required_dominance_percent": TARGET_PERCENT,
                "state_count_pass": len(X) >= MIN_STATES,
                "dominance_pass": (
                    dominance_percent >= TARGET_PERCENT
                ),
                "official_shap_requirement_pass": (
                    len(X) >= MIN_STATES
                    and dominance_percent >= TARGET_PERCENT
                ),
            }
        ]
    )

    validation.to_csv(
        VALIDATION_FILE,
        index=False,
    )

    plt.figure(figsize=(10, 6))

    ordered = summary_df.sort_values(
        "mean_abs_shap",
        ascending=True,
    )

    plt.barh(
        ordered["feature"],
        ordered["mean_abs_shap"],
    )

    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("Feature")
    plt.title("PPO V4 SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(
        PLOT_FILE,
        dpi=180,
    )
    plt.close()

    print("\n" + "=" * 78)
    print("SHAP FEATURE IMPORTANCE")
    print("=" * 78)
    print(
        summary_df.sort_values(
            "mean_abs_shap",
            ascending=False,
        ).to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("OFFICIAL SHAP REQUIREMENT")
    print("=" * 78)

    print(
        f"States evaluated: {len(X)}"
    )
    print(
        "Demand features dominating inventory: "
        f"{int(demand_dominates.sum())}/{len(X)} "
        f"({dominance_percent:.2f}%)"
    )
    print(
        f"Required: >= {MIN_STATES} states"
    )
    print(
        f"Required dominance: >= {TARGET_PERCENT:.0f}%"
    )
    print(
        "Result: "
        + (
            "PASS"
            if (
                len(X) >= MIN_STATES
                and dominance_percent >= TARGET_PERCENT
            )
            else "FAIL"
        )
    )

    print("\nSaved:")
    print(VALUES_FILE)
    print(VALIDATION_FILE)
    print(PLOT_FILE)


if __name__ == "__main__":
    main()
