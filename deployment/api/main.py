"""
PROJECT 20 - FastAPI inference service

Production/default policy: PPO V5
Comparison policy: PPO V4

Run locally from project root:
    uvicorn deployment.api.main:app --reload --host 0.0.0.0 --port 8000

Endpoints:
    GET  /
    GET  /health
    GET  /models
    POST /predict
"""

import sys
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from stable_baselines3 import PPO


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_CONFIG = {
    "PPO_v4": {
        "file": PROJECT_ROOT / "training" / "models" / "ppo_inventory_v4.zip",
        "max_order_quantity": 100,
        "action_step": 0.2,
    },
    "PPO_v5": {
        "file": PROJECT_ROOT / "training" / "models" / "ppo_inventory_v5.zip",
        "max_order_quantity": 75,
        "action_step": 0.2,
    },
}

DEFAULT_POLICY = "PPO_v5"

FEATURE_ORDER = [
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
# REQUEST / RESPONSE SCHEMAS
# ============================================================

class PredictionRequest(BaseModel):
    inventory: float = Field(ge=0)
    lag_1: float = Field(ge=0)
    lag_7: float = Field(ge=0)
    rolling_7d: float = Field(ge=0)
    rolling_28d: float = Field(ge=0)
    sell_price: float = Field(ge=0)
    promotion: float = Field(ge=0)
    snap: float = Field(ge=0)
    day_of_week: float = Field(ge=0, le=6)

    policy: Literal["PPO_v4", "PPO_v5"] = DEFAULT_POLICY


class PredictionResponse(BaseModel):
    policy: str
    action_index: int
    demand_multiplier: float
    recommended_order_quantity: int
    recent_demand_reference: float
    max_order_quantity: int
    feature_order: list[str]


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="Project 20 - AI Retail Replenishment API",
    description=(
        "Inference API for PPO-based retail inventory replenishment. "
        "PPO V5 is the default balanced production candidate; "
        "PPO V4 remains available as a high-service comparison policy."
    ),
    version="1.0.0",
)


# ============================================================
# LOAD MODELS ON STARTUP
# ============================================================

MODELS = {}
MODEL_ERRORS = {}

for name, config in MODEL_CONFIG.items():
    model_file = config["file"]

    try:
        if not model_file.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_file}"
            )

        MODELS[name] = PPO.load(model_file)

    except Exception as exc:
        MODEL_ERRORS[name] = str(exc)


# ============================================================
# HELPERS
# ============================================================

def build_observation(payload: PredictionRequest) -> np.ndarray:
    observation = np.array(
        [
            payload.inventory,
            payload.lag_1,
            payload.lag_7,
            payload.rolling_7d,
            payload.rolling_28d,
            payload.sell_price,
            payload.promotion,
            payload.snap,
            payload.day_of_week,
        ],
        dtype=np.float32,
    )

    if not np.isfinite(observation).all():
        raise HTTPException(
            status_code=422,
            detail="All observation values must be finite.",
        )

    return observation


def predict_order(
    payload: PredictionRequest,
) -> PredictionResponse:
    policy = payload.policy

    if policy not in MODELS:
        error = MODEL_ERRORS.get(
            policy,
            "Model is unavailable.",
        )

        raise HTTPException(
            status_code=503,
            detail={
                "message": f"{policy} is unavailable.",
                "error": error,
            },
        )

    model = MODELS[policy]
    config = MODEL_CONFIG[policy]

    observation = build_observation(payload)

    action, _ = model.predict(
        observation,
        deterministic=True,
    )

    action_index = int(np.asarray(action).item())
    action_index = int(
        np.clip(
            action_index,
            0,
            10,
        )
    )

    demand_multiplier = (
        action_index
        * config["action_step"]
    )

    recent_demand = max(
        float(payload.rolling_7d),
        0.0,
    )

    order_quantity = int(
        round(
            recent_demand
            * demand_multiplier
        )
    )

    order_quantity = int(
        np.clip(
            order_quantity,
            0,
            config["max_order_quantity"],
        )
    )

    return PredictionResponse(
        policy=policy,
        action_index=action_index,
        demand_multiplier=float(demand_multiplier),
        recommended_order_quantity=order_quantity,
        recent_demand_reference=recent_demand,
        max_order_quantity=int(
            config["max_order_quantity"]
        ),
        feature_order=FEATURE_ORDER,
    )


# ============================================================
# ROUTES
# ============================================================

@app.get("/")
def root():
    return {
        "project": "Project 20 - AI Retail Replenishment",
        "service": "PPO inventory replenishment inference API",
        "default_policy": DEFAULT_POLICY,
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health():
    expected = set(MODEL_CONFIG)
    loaded = set(MODELS)

    return {
        "status": (
            "healthy"
            if DEFAULT_POLICY in loaded
            else "degraded"
        ),
        "default_policy": DEFAULT_POLICY,
        "loaded_models": sorted(loaded),
        "missing_models": sorted(
            expected - loaded
        ),
        "model_errors": MODEL_ERRORS,
    }


@app.get("/models")
def models():
    result = {}

    for name, config in MODEL_CONFIG.items():
        result[name] = {
            "loaded": name in MODELS,
            "model_file": str(
                config["file"].relative_to(
                    PROJECT_ROOT
                )
            ),
            "max_order_quantity": config[
                "max_order_quantity"
            ],
            "action_mapping": (
                "action index 0..10 -> "
                "0.0x..2.0x rolling_7d demand"
            ),
            "default": name == DEFAULT_POLICY,
        }

    return result


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(payload: PredictionRequest):
    return predict_order(payload)
