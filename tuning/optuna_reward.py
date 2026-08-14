import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))


from environment.inventory_env import InventoryEnv


# ============================================================
# PROJECT 20 - OPTUNA REWARD WEIGHT OPTIMIZATION
# ============================================================

print("=" * 70)
print("PROJECT 20 - OPTUNA REWARD WEIGHT OPTIMIZATION")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rl_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "optuna"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

STUDY_FILE = (
    OUTPUT_DIR
    / "optuna_reward_study.db"
)

RESULTS_FILE = (
    OUTPUT_DIR
    / "optuna_trials.csv"
)

BEST_PARAMS_FILE = (
    OUTPUT_DIR
    / "best_reward_parameters.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading RL dataset...")

df = pd.read_csv(
    DATA_FILE
)

df["date"] = pd.to_datetime(
    df["date"]
)

train_data = (
    df[df["split"] == "train"]
    .copy()
)

print(
    f"Training rows: "
    f"{len(train_data):,}"
)

print(
    f"Training series: "
    f"{train_data['series_id'].nunique()}"
)


# ============================================================
# SELECT REPRESENTATIVE SERIES
# ============================================================
#
# We use the same representative training series for the
# reward-weight search so the optimization remains practical.
#
# The final PPO model continues to use all 24 series.
# ============================================================

series_ids = sorted(
    train_data["series_id"].unique()
)

REPRESENTATIVE_SERIES = series_ids[0]

series_data = (
    train_data[
        train_data["series_id"]
        == REPRESENTATIVE_SERIES
    ]
    .copy()
    .sort_values("date")
    .reset_index(drop=True)
)

print(
    f"\nRepresentative series: "
    f"{REPRESENTATIVE_SERIES}"
)

print(
    f"Rows: {len(series_data):,}"
)


# ============================================================
# OPTUNA OBJECTIVE
# ============================================================

def objective(trial):

    # --------------------------------------------------------
    # Reward weights
    # --------------------------------------------------------

    holding_cost = trial.suggest_float(
        "holding_cost",
        0.01,
        1.00,
        log=True
    )

    stockout_cost = trial.suggest_float(
        "stockout_cost",
        0.50,
        10.00,
        log=True
    )

    order_cost = trial.suggest_float(
        "order_cost",
        0.01,
        1.00,
        log=True
    )

    # --------------------------------------------------------
    # Initial inventory
    # --------------------------------------------------------

    initial_inventory = trial.suggest_int(
        "initial_inventory",
        10,
        50
    )

    # --------------------------------------------------------
    # Max order quantity
    # --------------------------------------------------------

    max_order_quantity = trial.suggest_int(
        "max_order_quantity",
        20,
        100
    )

    # --------------------------------------------------------
    # Create environment
    # --------------------------------------------------------

    env = InventoryEnv(
        data=series_data,
        initial_inventory=initial_inventory,
        max_order_quantity=max_order_quantity
    )

    observation, info = env.reset(
        seed=42
    )

    total_cost = 0.0

    total_stockout_units = 0.0

    total_inventory = 0.0

    steps = 0

    terminated = False

    # --------------------------------------------------------
    # Randomized policy evaluation
    #
    # The objective here is to search the reward/environment
    # parameter space, not train a new PPO model for every
    # Optuna trial.
    # --------------------------------------------------------

    while not terminated:

        row = series_data.iloc[
            env.current_step
        ]

        demand = float(
            row["demand"]
        )

        # Demand-aware heuristic used only for parameter
        # search evaluation.
        recent_demand = float(
            row["rolling_7d"]
        )

        target_inventory = max(
            recent_demand * 2.0,
            demand
        )

        order_quantity = max(
            target_inventory
            - env.inventory,
            0
        )

        order_quantity = min(
            int(round(order_quantity)),
            max_order_quantity
        )

        inventory_before = (
            env.inventory
        )

        available_inventory = (
            inventory_before
            + order_quantity
        )

        stockout_units = max(
            demand
            - available_inventory,
            0.0
        )

        inventory_after = max(
            available_inventory
            - demand,
            0.0
        )

        # ----------------------------------------------------
        # Cost
        # ----------------------------------------------------

        holding = (
            holding_cost
            * inventory_after
        )

        stockout = (
            stockout_cost
            * stockout_units
        )

        ordering = (
            order_cost
            * order_quantity
        )

        step_cost = (
            holding
            + stockout
            + ordering
        )

        total_cost += step_cost

        total_stockout_units += (
            stockout_units
        )

        total_inventory += (
            inventory_after
        )

        steps += 1

        # ----------------------------------------------------
        # Advance environment
        # ----------------------------------------------------

        (
            observation,
            reward,
            terminated,
            truncated,
            info
        ) = env.step(
            order_quantity
        )

        if truncated:
            break

    env.close()

    # --------------------------------------------------------
    # Penalize excessive stockouts
    # --------------------------------------------------------

    stockout_penalty = (
        total_stockout_units
        * stockout_cost
    )

    objective_value = (
        total_cost
        + stockout_penalty
    )

    # --------------------------------------------------------
    # Report useful metrics
    # --------------------------------------------------------

    average_inventory = (
        total_inventory
        / max(steps, 1)
    )

    trial.set_user_attr(
        "series_id",
        REPRESENTATIVE_SERIES
    )

    trial.set_user_attr(
        "average_inventory",
        average_inventory
    )

    trial.set_user_attr(
        "stockout_units",
        total_stockout_units
    )

    trial.set_user_attr(
        "steps",
        steps
    )

    return objective_value


# ============================================================
# CREATE STUDY
# ============================================================

print("\nCreating Optuna study...")

study = optuna.create_study(
    study_name="project20_reward_optimization",
    storage=f"sqlite:///{STUDY_FILE}",
    direction="minimize",
    load_if_exists=True
)


# ============================================================
# RUN 50 TRIALS
# ============================================================

print("\n" + "=" * 70)
print("STARTING OPTUNA OPTIMIZATION")
print("=" * 70)

print(
    "\nRequired trials: 50"
)

study.optimize(
    objective,
    n_trials=50,
    show_progress_bar=True
)


# ============================================================
# BEST RESULT
# ============================================================

print("\n" + "=" * 70)
print("OPTUNA OPTIMIZATION COMPLETE")
print("=" * 70)

print(
    f"\nCompleted trials: "
    f"{len(study.trials)}"
)

print(
    f"\nBest objective value: "
    f"{study.best_value:.4f}"
)

print("\nBest parameters:")

for key, value in study.best_params.items():

    print(
        f"  {key}: {value}"
    )


# ============================================================
# SAVE ALL TRIALS
# ============================================================

trials_df = study.trials_dataframe()

trials_df.to_csv(
    RESULTS_FILE,
    index=False
)


# ============================================================
# SAVE BEST PARAMETERS
# ============================================================

best_parameters = pd.DataFrame(
    [
        {
            **study.best_params,
            "best_objective":
                study.best_value,
            "completed_trials":
                len(study.trials),
            "representative_series":
                REPRESENTATIVE_SERIES,
        }
    ]
)

best_parameters.to_csv(
    BEST_PARAMS_FILE,
    index=False
)


# ============================================================
# OUTPUT PATHS
# ============================================================

print(
    "\nOptuna study saved to:"
)

print(
    STUDY_FILE
)

print(
    "\nAll trial results saved to:"
)

print(
    RESULTS_FILE
)

print(
    "\nBest parameters saved to:"
)

print(
    BEST_PARAMS_FILE
)

print("\n" + "=" * 70)
print("OPTUNA REWARD OPTIMIZATION COMPLETE")
print("=" * 70)