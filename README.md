# Project 20 — AI Retail Replenishment

## Reinforcement Learning for Intelligent Retail Inventory Replenishment

Project 20 is an AI-powered retail inventory replenishment system that uses **Reinforcement Learning (PPO)** to determine how much inventory should be ordered under changing demand conditions.

The project compares traditional inventory policies, statistical baselines, and multiple PPO policies, while evaluating:

- Profitability
- Fill rate / service level
- Stockouts
- Inventory levels
- Ordering behaviour
- Sustainability proxies
- Scenario robustness
- Failure modes
- Business/sustainability trade-offs

The final evaluation identifies **PPO V5 as the balanced production candidate**, while **PPO V4 remains the high-service alternative**.

---

## 1. Project Objective

Retailers must continuously decide how much inventory to replenish.

Ordering too little can cause:

- Stockouts
- Lost sales
- Poor customer service
- Revenue loss

Ordering too much can cause:

- Excess inventory
- Higher holding costs
- Higher ordering costs
- Potential product disposal
- Increased environmental impact

The objective of Project 20 is therefore to develop a replenishment policy that balances:

> **Profitability + Service Level + Inventory Efficiency + Sustainability**

The project formulates inventory replenishment as a **Markov Decision Process (MDP)** and trains a PPO agent to select replenishment actions based on the current inventory and demand-related state.

---

# 2. Solution Overview

The system follows this pipeline:

```text
Retail Demand Data
        │
        ▼
Data Preparation
        │
        ▼
Feature Engineering
        │
        ▼
Inventory RL Environment
        │
        ▼
PPO Training
        │
        ├──────────────┐
        ▼              ▼
   PPO V4          PPO V5
        │              │
        └──────┬───────┘
               ▼
       Policy Evaluation
               │
       ┌───────┼────────┐
       ▼       ▼        ▼
   Business  Scenario  Sustainability
    KPIs     Testing     Analysis
       │       │        │
       └───────┼────────┘
               ▼
        Pareto Analysis
               │
               ▼
       PPO V5 Recommendation
               │
               ▼
        FastAPI Inference
               │
               ▼
            Docker
```

---

# 3. Dataset

The project uses retail demand data derived from the **M5 retail forecasting dataset structure**.

The local dataset contains:

```text
data/
├── raw/
│   ├── calendar.csv
│   ├── sales_train_validation.csv
│   ├── sell_prices.csv
│   └── selected_series.csv
│
└── processed/
    └── rl_dataset.csv
```

The raw and processed datasets are intentionally **excluded from Git** because the source files are large.

The repository therefore contains the code and trained models required for the project, while the large datasets remain local.

---

# 4. Feature Engineering

The RL environment uses the following nine observations:

| Feature | Description |
|---|---|
| `inventory` | Current inventory level |
| `lag_1` | Previous-day demand |
| `lag_7` | Demand from seven days earlier |
| `rolling_7d` | Recent 7-day demand reference |
| `rolling_28d` | Recent 28-day demand reference |
| `sell_price` | Current selling price |
| `promotion` | Promotion indicator |
| `snap` | SNAP-related indicator |
| `day_of_week` | Day-of-week feature |

The observation vector is:

```text
[
    inventory,
    lag_1,
    lag_7,
    rolling_7d,
    rolling_28d,
    sell_price,
    promotion,
    snap,
    day_of_week
]
```

---

# 5. Reinforcement Learning Environment

The project implements a custom Gymnasium environment:

```text
environment/inventory_env.py
```

The environment models a single item-store replenishment problem.

## Action Space

The PPO agent uses a discrete action space with **11 actions**.

The actions represent demand-scaled replenishment:

| Action | Demand Multiplier |
|---:|---:|
| 0 | 0.0x |
| 1 | 0.2x |
| 2 | 0.4x |
| 3 | 0.6x |
| 4 | 0.8x |
| 5 | 1.0x |
| 6 | 1.2x |
| 7 | 1.4x |
| 8 | 1.6x |
| 9 | 1.8x |
| 10 | 2.0x |

The multiplier is applied to the recent demand reference to determine the actual order quantity.

The environment also applies a maximum order quantity constraint.

---

# 6. Reward Function

The reward function incorporates the economic consequences of inventory decisions.

The environment accounts for:

- Revenue
- Holding costs
- Ordering costs
- Stockout costs

This allows PPO to learn that simply maximizing inventory availability is not necessarily optimal.

The reward implementation is located at:

```text
environment/reward.py
```

---

# 7. Baseline Policies

The RL policies are evaluated against non-RL approaches.

The project includes:

### No Order

Never replenishes inventory.

This provides a lower-bound reference for service performance.

### Fixed Order

Uses a fixed replenishment strategy.

### (s,S) Policy

A classical inventory control policy that replenishes when inventory falls below a threshold.

### Newsvendor

A statistical inventory baseline based on demand and cost considerations.

These baselines provide comparison points for evaluating whether PPO produces meaningful business improvements.

---

# 8. PPO Policy Development

Multiple PPO versions were developed during the project:

```text
training/models/
├── ppo_inventory_v1.zip
├── ppo_inventory_v2.zip
├── ppo_inventory_v3.zip
├── ppo_inventory_v4.zip
└── ppo_inventory_v5.zip
```

The later PPO versions were evaluated more extensively for the final business objective.

The main production candidates are:

- PPO V4
- PPO V5

---

# 9. Final Policy Comparison

The final policy evaluation produced the following results:

| Policy | Profit | Fill Rate | Overstock Units | Profit Improvement vs (s,S) |
|---|---:|---:|---:|---:|
| PPO V5 | **10,874.69** | 95.55% | 13,196.42 | **706.90%** |
| PPO V4 | 7,526.93 | **98.13%** | 20,756.67 | 520.07% |
| PPO V3 | 3,333.89 | 90.46% | 11,545.63 | 286.06% |
| (s,S) | -1,791.84 | 76.24% | 2,949.38 | 0.00% |
| Fixed Order | -14,143.46 | 48.50% | 29,937.92 | -689.33% |
| No Order | -15,918.09 | 0.88% | 257.58 | -788.37% |

### Key result

**PPO V5 is the recommended balanced policy under the project's current criteria.**

PPO V4 achieves the highest fill rate, but does so with substantially higher average inventory.

PPO V5 provides a stronger profitability/inventory balance.

---

# 10. Why PPO V5?

PPO V5 was selected as the balanced production candidate because it combines:

- High profitability
- High service level
- Strong improvement over the `(s,S)` baseline
- Lower inventory than PPO V4
- Pareto efficiency
- Successful performance against the project's official objective

### PPO V5

```text
Profit              10,874.69
Fill Rate              95.55%
Overstock Units     13,196.42
Improvement vs s,S    706.90%
Official Objective       PASS
Pareto Efficient          YES
```

### PPO V4

```text
Profit               7,526.93
Fill Rate               98.13%
Overstock Units      20,756.67
Improvement vs s,S    520.07%
Official Objective       PASS
Pareto Efficient          YES
```

Therefore:

> **PPO V5 is the balanced production recommendation, while PPO V4 is retained as a high-service alternative.**

---

# 11. Sustainability Evaluation

The project includes a sustainability evaluation:

```text
evaluation/sustainability.py
```

The analysis uses ending inventory overhang as an inventory-waste proxy.

The configured calculation is:

```text
Estimated Disposal CO2e
=
Overstock Inventory Units
×
Disposal Carbon Factor
```

The current evaluation uses:

```text
Disposal Carbon Factor = 1.0 kg CO2e / overstock unit
```

### Important limitation

This factor is an **explicit project assumption** and is not a measured carbon footprint from the dataset.

Therefore, the sustainability results should be interpreted as a **comparative proxy**, not as a verified real-world emissions measurement.

This distinction is intentionally preserved in the evaluation.

---

# 12. Four-Scenario Stress Testing

The project evaluates policies under four demand/supply scenarios:

### Stable

Original held-out demand.

### Seasonal

Applies a weekly ±35% sinusoidal demand stress.

### Promotional Spike

Applies 2.5× demand on promotion-flagged days.

### Disruption

Applies:

```text
1.4× demand
+
50% received-order supply cap
```

These stress multipliers are explicit project assumptions. The official brief specifies the scenario categories but does not prescribe these exact numerical multipliers.

---

# 13. Scenario Results

PPO V5 performed strongly in:

- Stable
- Seasonal
- Promotional spike

For example:

| Scenario | PPO V5 Profit | Fill Rate | Official Objective |
|---|---:|---:|---|
| Stable | 10,852.91 | 95.49% | PASS |
| Seasonal | 10,703.80 | 95.40% | PASS |
| Promotional Spike | 10,840.93 | 95.16% | PASS |
| Disruption | -6,721.00 | 56.30% | FAIL |

PPO V4 also passes the official objective in the first three scenarios.

---

# 14. Disruption Scenario Limitation

The disruption scenario intentionally introduces a hidden supply constraint.

The current PPO observation does **not contain an explicit supply-disruption indicator**.

Therefore, the policy cannot directly condition its decision on the hidden 50% supply cap.

Under disruption:

```text
PPO V4 Fill Rate ≈ 61.54%
PPO V5 Fill Rate ≈ 56.30%
```

The failure analysis identified severe stockouts across the evaluated disruption episodes.

This is treated as a **stress-test limitation**, rather than being incorrectly presented as a model success.

### Future improvement

A future production version could include:

- Supply availability
- Supplier lead-time state
- Backorder state
- Disruption indicators
- Delivery reliability
- Supplier capacity

in the RL observation.

This would allow the policy to explicitly adapt to supply-side disruptions.

---

# 15. Failure Analysis

The project includes dedicated failure analysis:

```text
evaluation/failure_analysis.py
```

The disruption evaluation identified:

- Severe stockouts
- Low inventory buffers
- Stockout cascades
- Large losses in extreme demand/supply combinations

The analysis evaluated 24 episodes per policy in the disruption scenario.

This provides a more realistic assessment than evaluating the model only under normal demand.

---

# 16. Pareto Analysis

The project evaluates the trade-off between:

```text
Profitability
        vs
Inventory / Sustainability Proxy
```

The Pareto analysis identifies policies for which no other policy simultaneously provides better profit and lower inventory.

Pareto-efficient policies included:

```text
PPO V3
PPO V4
PPO V5
(s,S)
No Order
```

The final official-objective shortlist was:

```text
PPO V5
PPO V4
```

The resulting balanced recommendation is:

> **PPO V5**

The Pareto frontier visualization is generated at:

```text
evaluation/pareto/pareto_frontier.png
```

---

# 17. Explainability

The project includes SHAP-based analysis:

```text
evaluation/shap_explain.py
evaluation/shap_official_validation.py
```

These analyses are intended to help understand how state features contribute to policy behaviour.

Important inventory-related state variables include:

- Current inventory
- Recent demand
- Weekly demand
- Rolling demand
- Price
- Promotion
- SNAP
- Day of week

---

# 18. Business KPI Evaluation

The evaluation framework calculates business metrics including:

- Profit
- Revenue
- Holding cost
- Ordering cost
- Stockout cost
- Fill rate
- Stockout rate
- Average inventory
- Total ordered quantity
- Average order quantity

The evaluation scripts are located under:

```text
evaluation/
```

---

# 19. API Deployment

The trained PPO models are exposed through a FastAPI inference service.

API source:

```text
deployment/api/main.py
deployment/api/schemas.py
```

The API provides:

```text
GET  /health
POST /predict
```

---

# 20. Health Endpoint

Example:

```http
GET /health
```

Example response:

```json
{
  "status": "healthy",
  "default_policy": "PPO_v5",
  "loaded_models": [
    "PPO_v4",
    "PPO_v5"
  ],
  "missing_models": [],
  "model_errors": {}
}
```

---

# 21. Prediction Endpoint

Example request:

```http
POST /predict
```

Request:

```json
{
  "inventory": 0,
  "lag_1": 5,
  "lag_7": 4,
  "rolling_7d": 3.2857,
  "rolling_28d": 3.6429,
  "sell_price": 0,
  "promotion": 0,
  "snap": 0,
  "day_of_week": 0,
  "policy": "PPO_v5"
}
```

Example result:

```text
Policy: PPO_v5
Action Index: 7
Demand Multiplier: 1.4x
Recommended Order Quantity: 5
Recent Demand Reference: 3.2857
Maximum Order Quantity: 75
```

The API returns the selected policy action together with the resulting replenishment recommendation.

---

# 22. Running the API Locally

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the API:

```powershell
uvicorn deployment.api.main:app --reload --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

# 23. Docker Deployment

The project includes a Docker deployment:

```text
deployment/Dockerfile
```

Build the image:

```powershell
docker build -f .\deployment\Dockerfile -t project20-replenishment-api .
```

Run the container:

```powershell
docker run -d `
  --name project20-api `
  -p 8000:8000 `
  project20-replenishment-api
```

Check the container:

```powershell
docker ps
```

Check logs:

```powershell
docker logs project20-api
```

The API is then available at:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

---

# 24. Testing

The project contains automated tests under:

```text
tests/
environment/tests/
```

The local test suite currently passes:

```text
9 passed
```

Tests cover areas including:

- Environment creation
- Environment reset
- Environment stepping
- Reward behaviour
- Ordering constraints
- Environment termination
- PPO/environment integration

The PPO CI test also validates that the environment can be checked using the Gymnasium environment checker and that a small PPO training run can execute successfully.

---

# 25. Continuous Integration

GitHub Actions is configured through:

```text
.github/workflows/ci.yml
```

The CI pipeline performs:

1. Repository checkout
2. Python 3.11 setup
3. Dependency installation
4. API import validation
5. Automated test execution

The CI environment is intentionally independent of the large local retail dataset for its basic environment/integration tests.

Current GitHub Actions status:

```text
Project 20 CI
SUCCESS
```

---

# 26. Repository Structure

```text
retail-rl-replenishment/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── baseline/
│
├── baselines/
│   ├── newsvendor.py
│   ├── run_baselines.py
│   ├── s_S_policy.py
│   └── baseline_results.csv
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── README.md
│
├── deployment/
│   ├── Dockerfile
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   └── monitoring/
│
├── environment/
│   ├── inventory_env.py
│   ├── reward.py
│   └── tests/
│
├── evaluation/
│   ├── business_kpis.py
│   ├── compare_policies.py
│   ├── failure_analysis.py
│   ├── pareto_analysis.py
│   ├── scenario_evaluation.py
│   ├── shap_explain.py
│   ├── sustainability.py
│   └── final/
│
├── notebooks/
│   ├── build_dataset.py
│   ├── eda.py
│   ├── select_series.py
│   └── validate_dataset.py
│
├── recommendation/
│
├── tests/
│   ├── test_environment.py
│   └── test_integration.py
│
├── training/
│   ├── configs/
│   ├── checkpoints/
│   ├── models/
│   │   ├── ppo_inventory_v1.zip
│   │   ├── ppo_inventory_v2.zip
│   │   ├── ppo_inventory_v3.zip
│   │   ├── ppo_inventory_v4.zip
│   │   └── ppo_inventory_v5.zip
│   ├── train_ppo.py
│   ├── test_ppo.py
│   └── tune_optuna.py
│
├── tuning/
│
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

# 27. Technology Stack

### Machine Learning / Reinforcement Learning

- Python
- PyTorch
- Stable-Baselines3
- PPO
- Gymnasium
- NumPy
- Pandas

### API

- FastAPI
- Uvicorn
- Pydantic

### Deployment

- Docker
- Docker Desktop

### Evaluation

- Pandas
- Matplotlib
- SHAP
- Bootstrap confidence intervals
- Scenario stress testing
- Pareto analysis

### Development / CI

- Git
- GitHub
- GitHub Actions
- Pytest

### Dashboard

- Streamlit

---

# 28. Requirements

The main runtime dependencies are defined in:

```text
requirements.txt
```

Core packages include:

```text
fastapi
uvicorn
numpy
pandas
gymnasium
stable-baselines3
torch
```

---

# 29. Reproducibility

The project uses deterministic seeds in key training and evaluation workflows where applicable.

The repository stores the trained PPO model artifacts:

```text
training/models/
```

Large raw and processed datasets are excluded from Git through `.gitignore`.

This keeps the repository lightweight while preserving the trained policies and implementation.

---

# 30. Limitations

Several limitations should be considered when interpreting the results.

### Dataset availability

The large M5-derived datasets are not included in the Git repository.

### Sustainability measurement

The disposal CO2e calculation is a proxy based on an explicit carbon-factor assumption. It is not a measured lifecycle carbon footprint.

### Supply disruption observability

The current PPO state does not explicitly include a supply-disruption indicator. This limits performance under hidden supply constraints.

### Scenario assumptions

The stress-test multipliers are project assumptions and are not claimed to represent universal real-world demand shocks.

### Single-item/store environment

The core RL environment models a single item-store replenishment process rather than a complete multi-echelon retail supply chain.

---

# 31. Future Improvements

Potential production extensions include:

- Multi-item joint replenishment
- Multi-store optimization
- Supplier lead-time modelling
- Explicit supply disruption state
- Backorder modelling
- Lost-sales modelling
- Service-level constraints
- Real measured carbon factors
- Product-level waste estimation
- Offline RL
- More advanced demand forecasting
- Hierarchical replenishment policies
- Cloud deployment
- Model monitoring and drift detection
- Automated model retraining
- A/B testing of replenishment policies

---

# 32. Final Recommendation

Based on the current evaluation framework:

## Recommended balanced policy: PPO V5

PPO V5 provides the strongest overall balance between:

```text
Profitability
+
Service Level
+
Inventory Efficiency
+
Robustness
+
Sustainability Proxy
```

PPO V4 remains a useful alternative when maximizing service level is prioritized over inventory efficiency.

The final selection is therefore:

```text
                 PROJECT 20
                      │
          ┌───────────┴───────────┐
          │                       │
       PPO V5                   PPO V4
          │                       │
   Balanced Candidate       High-Service
          │                   Alternative
          │
      DEFAULT
     PRODUCTION
      POLICY
```

---

# 33. Project Status

```text
Data Pipeline              ✅
Feature Engineering        ✅
RL Environment             ✅
Baseline Policies          ✅
PPO Training               ✅
PPO V4                     ✅
PPO V5                     ✅
Business Evaluation        ✅
Sustainability Analysis    ✅
Scenario Stress Testing    ✅
Failure Analysis           ✅
Pareto Analysis            ✅
SHAP Analysis              ✅
FastAPI Deployment         ✅
Docker Deployment          ✅
Automated Testing          ✅
GitHub Actions CI          ✅
GitHub Repository          ✅
```

---

## Project 20

**AI Retail Replenishment using Reinforcement Learning**

**Final balanced production candidate: PPO V5**