import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

# ------------------------------------------------------------
# Add project root to Python path
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

from environment.inventory_env import InventoryEnv


# ============================================================
# PROJECT 20 - PPO ENVIRONMENT TEST
# ============================================================

print("=" * 70)
print("PROJECT 20 - PPO ENVIRONMENT TEST")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rl_dataset.csv"
)


if DATA_FILE.exists():

    print("\nUsing real RL dataset.")

    df = pd.read_csv(
        DATA_FILE
    )

    df["date"] = pd.to_datetime(
        df["date"]
    )

    train_data = df[
        df["split"] == "train"
    ].copy()

else:

    print(
        "\nReal RL dataset not found."
    )

    print(
        "Creating a small synthetic CI dataset."
    )

    # --------------------------------------------------------
    # Synthetic dataset for CI.
    #
    # This keeps GitHub Actions independent from the
    # large local M5-derived dataset.
    # --------------------------------------------------------

    rng = np.random.default_rng(
        42
    )

    dates = pd.date_range(
        start="2016-01-01",
        periods=120,
        freq="D",
    )

    demand = (
        5
        + 2
        * np.sin(
            np.arange(120)
            / 7.0
        )
        + rng.integers(
            0,
            3,
            size=120,
        )
    )

    demand = np.maximum(
        demand,
        1,
    ).astype(float)

    train_data = pd.DataFrame(
        {
            "date": dates,
            "demand": demand,
            "lag_1": np.roll(
                demand,
                1,
            ),
            "lag_7": np.roll(
                demand,
                7,
            ),
            "rolling_7d": pd.Series(
                demand
            ).rolling(
                7,
                min_periods=1,
            ).mean(),
            "rolling_28d": pd.Series(
                demand
            ).rolling(
                28,
                min_periods=1,
            ).mean(),
            "sell_price": np.full(
                120,
                2.50,
            ),
            "promotion": (
                np.arange(120)
                % 14
                == 0
            ).astype(float),
            "snap": np.zeros(
                120,
                dtype=float,
            ),
            "day_of_week": (
                dates.dayofweek
            ).astype(float),
        }
    )

    # Avoid artificial wrap-around values
    # from np.roll for the first seven rows.
    train_data.loc[
        :6,
        "lag_7"
    ] = train_data.loc[
        :6,
        "demand"
    ].mean()

    train_data.loc[
        0,
        "lag_1"
    ] = train_data[
        "demand"
    ].mean()

    train_data["series_id"] = (
        "CI_SYNTHETIC_001"
    )


print(
    f"\nTraining rows: "
    f"{len(train_data):,}"
)

print(
    f"Training series: "
    f"{train_data['series_id'].nunique()}"
    if "series_id" in train_data.columns
    else "Training series: 1"
)


# ============================================================
# SELECT ONE SERIES
# ============================================================

if "series_id" in train_data.columns:

    series_id = sorted(
        train_data[
            "series_id"
        ].unique()
    )[0]

    series_data = train_data[
        train_data["series_id"]
        == series_id
    ].copy()

else:

    series_id = (
        "CI_SYNTHETIC_001"
    )

    series_data = train_data.copy()


print(
    f"\nTesting series: "
    f"{series_id}"
)

print(
    f"Rows in series: "
    f"{len(series_data):,}"
)


# ============================================================
# CREATE ENVIRONMENT
# ============================================================

env = InventoryEnv(
    data=series_data
)

print(
    "\nEnvironment created."
)


# ============================================================
# GYMNASIUM CHECK
# ============================================================

print(
    "\nRunning Gymnasium "
    "environment checker..."
)

check_env(
    env,
    warn=True,
)

print(
    "Environment checker PASSED."
)


# ============================================================
# CREATE PPO MODEL
# ============================================================

print(
    "\nCreating PPO model..."
)

model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=0,
    seed=42,
)

print(
    "PPO model created successfully."
)


# ============================================================
# SMALL TEST TRAINING
# ============================================================

print(
    "\n"
    + "=" * 70
)

print(
    "RUNNING SMALL PPO TRAINING TEST"
)

print(
    "=" * 70
)

model.learn(
    total_timesteps=1000
)


# ============================================================
# TEST MODEL PREDICTIONS
# ============================================================

print(
    "\n"
    + "=" * 70
)

print(
    "TESTING PPO PREDICTIONS"
)

print(
    "=" * 70
)

observation, info = env.reset(
    seed=42
)

for step in range(10):

    action, _states = (
        model.predict(
            observation,
            deterministic=True,
        )
    )

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = env.step(
        action
    )

    print(
        f"Step {step + 1}: "
        f"Action={int(action)}, "
        f"Demand={info['demand']}, "
        f"Inventory={info['inventory']}, "
        f"Reward={reward:.2f}"
    )

    if (
        terminated
        or truncated
    ):
        break


print(
    "\n"
    + "=" * 70
)

print(
    "PPO TEST COMPLETE"
)

print(
    "=" * 70
)
