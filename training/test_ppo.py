import sys
from pathlib import Path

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

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(
    df["date"]
)


# ============================================================
# TRAINING DATA ONLY
# ============================================================

train_data = df[
    df["split"] == "train"
].copy()

print(
    f"\nTraining rows: {len(train_data):,}"
)

print(
    f"Training series: "
    f"{train_data['series_id'].nunique()}"
)


# ============================================================
# SELECT ONE SERIES
# ============================================================

series_id = sorted(
    train_data["series_id"].unique()
)[0]

series_data = train_data[
    train_data["series_id"] == series_id
].copy()

print(
    f"\nTesting series: {series_id}"
)

print(
    f"Rows in series: {len(series_data):,}"
)


# ============================================================
# CREATE ENVIRONMENT
# ============================================================

env = InventoryEnv(
    data=series_data
)

print("\nEnvironment created.")


# ============================================================
# GYMNASIUM CHECK
# ============================================================

print("\nRunning Gymnasium environment checker...")

check_env(
    env,
    warn=True
)

print("Environment checker PASSED.")


# ============================================================
# CREATE PPO MODEL
# ============================================================

print("\nCreating PPO model...")

model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1,
    seed=42,
)


print("PPO model created successfully.")


# ============================================================
# SMALL TEST TRAINING
# ============================================================

print("\n" + "=" * 70)
print("RUNNING SMALL PPO TRAINING TEST")
print("=" * 70)

model.learn(
    total_timesteps=1000
)


# ============================================================
# SAVE TEST MODEL
# ============================================================

model_path = (
    PROJECT_ROOT
    / "training"
    / "ppo_test_model"
)

model.save(
    model_path
)

print("\nTest model saved to:")

print(
    f"{model_path}.zip"
)


# ============================================================
# TEST MODEL PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("TESTING PPO PREDICTIONS")
print("=" * 70)

observation, info = env.reset(
    seed=42
)

for step in range(10):

    action, _states = model.predict(
        observation,
        deterministic=True
    )

    (
        observation,
        reward,
        terminated,
        truncated,
        info,
    ) = env.step(action)

    print(
        f"Step {step + 1}: "
        f"Action={int(action)}, "
        f"Demand={info['demand']}, "
        f"Inventory={info['inventory']}, "
        f"Reward={reward:.2f}"
    )

    if terminated or truncated:
        break


print("\n" + "=" * 70)
print("PPO TEST COMPLETE")
print("=" * 70)