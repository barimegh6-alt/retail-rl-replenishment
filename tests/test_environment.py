import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from environment.inventory_env import InventoryEnv


# ============================================================
# PROJECT 20 - INVENTORY ENVIRONMENT TEST
# ============================================================

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rl_dataset.csv"
)


# ============================================================
# LOAD REAL OR SYNTHETIC DATA
# ============================================================

if DATA_FILE.exists():

    df = pd.read_csv(DATA_FILE)

    df["date"] = pd.to_datetime(
        df["date"]
    )

    series_id = df[
        "series_id"
    ].iloc[0]

    series_data = df[
        df["series_id"] == series_id
    ].copy()

else:

    # --------------------------------------------------------
    # Small deterministic dataset for CI.
    # The real M5-derived dataset remains excluded from Git.
    # --------------------------------------------------------

    dates = pd.date_range(
        start="2016-01-01",
        periods=60,
        freq="D",
    )

    demand = np.array(
        [
            5 + (i % 5)
            for i in range(60)
        ],
        dtype=float,
    )

    series_data = pd.DataFrame(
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
                60,
                2.50,
                dtype=float,
            ),
            "promotion": np.zeros(
                60,
                dtype=float,
            ),
            "snap": np.zeros(
                60,
                dtype=float,
            ),
            "day_of_week": (
                dates.dayofweek
            ).astype(float),
            "series_id": (
                "CI_SYNTHETIC_001"
            ),
            "split": (
                "train"
            ),
        }
    )

    series_data.loc[
        0,
        "lag_1"
    ] = demand.mean()

    series_data.loc[
        :6,
        "lag_7"
    ] = demand.mean()


# ============================================================
# CREATE ENVIRONMENT
# ============================================================

env = InventoryEnv(
    data=series_data
)


# ============================================================
# TEST 1 - ENVIRONMENT CREATION
# ============================================================

def test_environment_creation():

    assert env is not None

    assert env.action_space.n == 11

    assert env.observation_space.shape == (
        9,
    )


# ============================================================
# TEST 2 - RESET
# ============================================================

def test_environment_reset():

    observation, info = env.reset(
        seed=42
    )

    assert observation.shape == (
        9,
    )

    assert observation.dtype == (
        np.float32
    )

    assert "inventory" in info

    assert info[
        "inventory"
    ] == 20


# ============================================================
# TEST 3 - STEP
# ============================================================

def test_environment_step():

    env.reset(
        seed=42
    )

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = env.step(
        5
    )

    assert observation.shape == (
        9,
    )

    assert isinstance(
        reward,
        float,
    )

    assert isinstance(
        terminated,
        bool,
    )

    assert isinstance(
        truncated,
        bool,
    )

    assert "demand" in info

    assert "order_quantity" in info

    assert "inventory" in info


# ============================================================
# TEST 4 - ORDER QUANTITY
# ============================================================

def test_order_quantity_non_negative():

    env.reset(
        seed=42
    )

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = env.step(
        10
    )

    assert (
        info[
            "order_quantity"
        ]
        >= 0
    )

    assert (
        info[
            "order_quantity"
        ]
        <= env.max_order_quantity
    )


# ============================================================
# TEST 5 - TERMINATION
# ============================================================

def test_environment_terminates_or_steps():

    env.reset(
        seed=42
    )

    terminated = False
    truncated = False

    for _ in range(
        len(series_data) + 5
    ):

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(
            5
        )

        if terminated or truncated:
            break

    assert (
        terminated
        or truncated
    )
