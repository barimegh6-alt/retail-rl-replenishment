import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from environment.inventory_env import InventoryEnv


DATA_FILE = PROJECT_ROOT / "data" / "processed" / "rl_dataset.csv"


def get_test_environment():
    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"])

    series_id = df["series_id"].iloc[0]
    series_data = df[df["series_id"] == series_id].copy()

    return InventoryEnv(data=series_data)


def test_environment_creation():
    env = get_test_environment()

    assert env.action_space is not None
    assert env.observation_space is not None


def test_environment_reset():
    env = get_test_environment()

    observation, info = env.reset(seed=42)

    assert observation is not None
    assert info is not None
    assert len(observation) == 9


def test_environment_step():
    env = get_test_environment()

    observation, info = env.reset(seed=42)

    observation, reward, terminated, truncated, info = env.step(5)

    assert observation is not None
    assert isinstance(reward, (int, float))
    assert "demand" in info
    assert "order_quantity" in info
    assert "inventory" in info


def test_order_quantity_non_negative():
    env = get_test_environment()

    env.reset(seed=42)

    _, _, _, _, info = env.step(5)

    assert info["order_quantity"] >= 0


def test_environment_terminates_or_steps():
    env = get_test_environment()

    env.reset(seed=42)

    for _ in range(10):
        _, _, terminated, truncated, _ = env.step(5)

        if terminated or truncated:
            break

    assert True
