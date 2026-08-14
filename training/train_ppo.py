import sys
from pathlib import Path

import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from environment.inventory_env import InventoryEnv

# ============================================================
# PROJECT 20 - PPO V5 TRAINING
# ============================================================

print("=" * 70)
print("PROJECT 20 - PPO V5 OPTUNA-INFORMED TRAINING")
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

MODEL_DIR = (
    PROJECT_ROOT
    / "training"
    / "models"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "training"
    / "checkpoints"
)

OPTUNA_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "optuna"
    / "best_reward_parameters.csv"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading RL dataset...")

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"])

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
# LOAD OPTUNA PARAMETERS
# ============================================================

print("\nLoading Optuna parameters...")

optuna_params = pd.read_csv(
    OPTUNA_FILE
).iloc[0]

holding_cost = float(
    optuna_params["holding_cost"]
)

stockout_cost = float(
    optuna_params["stockout_cost"]
)

order_cost = float(
    optuna_params["order_cost"]
)

initial_inventory = int(
    optuna_params["initial_inventory"]
)

max_order_quantity = int(
    optuna_params["max_order_quantity"]
)

print("\nOptimized parameters:")

print(
    f"Holding cost:       {holding_cost:.6f}"
)

print(
    f"Stockout cost:      {stockout_cost:.6f}"
)

print(
    f"Order cost:         {order_cost:.6f}"
)

print(
    f"Initial inventory:  {initial_inventory}"
)

print(
    f"Max order quantity: {max_order_quantity}"
)

# ============================================================
# SERIES
# ============================================================

series_ids = sorted(
    train_data["series_id"].unique()
)

print("\nSeries being used:")

for series_id in series_ids:
    print(
        f"  {series_id}"
    )

# ============================================================
# CREATE ENVIRONMENTS
# ============================================================

print(
    "\nPreparing training environments..."
)

env_fns = []

for series_id in series_ids:

    series_data = train_data[
        train_data["series_id"] == series_id
    ].copy()

    def make_env(
        series_data=series_data
    ):
        return InventoryEnv(
            data=series_data,
            initial_inventory=initial_inventory,
            max_order_quantity=max_order_quantity,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
            ordering_cost=order_cost,
        )

    env_fns.append(
        make_env
    )

print(
    f"\nPrepared {len(env_fns)} "
    f"environment factories."
)

# ============================================================
# VECTORIZE
# ============================================================

print(
    "\nCreating vectorized environment..."
)

training_env = DummyVecEnv(
    env_fns
)

print(
    f"Vectorized environments: "
    f"{training_env.num_envs}"
)

# ============================================================
# CHECKPOINT
# ============================================================

checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path=str(CHECKPOINT_DIR),
    name_prefix="ppo_inventory_v5",
)

# ============================================================
# CREATE PPO V5 MODEL
# ============================================================

print(
    "\nCreating PPO v5 model..."
)

model = PPO(
    policy="MlpPolicy",

    env=training_env,

    learning_rate=3e-4,

    n_steps=512,

    batch_size=64,

    n_epochs=10,

    gamma=0.99,

    gae_lambda=0.95,

    clip_range=0.2,

    ent_coef=0.01,

    verbose=1,

    seed=42,
)

print(
    "PPO v5 model created."
)

# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)

print(
    "STARTING PPO V5 TRAINING"
)

print("=" * 70)

print(
    "\nThe agent is training across "
    f"{len(series_ids)} series simultaneously."
)

print(
    "\nTraining timesteps: 50,000"
)

model.learn(
    total_timesteps=50000,
    callback=checkpoint_callback,
)

# ============================================================
# SAVE MODEL
# ============================================================

model_path = (
    MODEL_DIR
    / "ppo_inventory_v5"
)

model.save(
    model_path
)

# ============================================================
# CLOSE
# ============================================================

training_env.close()

# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)

print(
    "PPO V5 TRAINING COMPLETE"
)

print("=" * 70)

print("\nModel saved to:")

print(
    f"{model_path}.zip"
)

print(
    "\nTraining environments used:"
)

print(
    len(series_ids)
)

print("\nOptuna parameters used:")

print(
    f"Holding cost: {holding_cost:.6f}"
)

print(
    f"Stockout cost: {stockout_cost:.6f}"
)

print(
    f"Order cost: {order_cost:.6f}"
)

print(
    f"Initial inventory: {initial_inventory}"
)

print(
    f"Max order quantity: {max_order_quantity}"
)