import numpy as np
import pandas as pd
import gymnasium as gym

from gymnasium import spaces

from environment.reward import calculate_reward


class InventoryEnv(gym.Env):
    """
    Single item-store inventory replenishment environment.

    PPO V4 uses demand-scaled actions with a higher
    maximum order quantity than PPO V3.

    Action:
        0  -> 0.0x recent demand
        1  -> 0.2x recent demand
        2  -> 0.4x recent demand
        ...
        10 -> 2.0x recent demand

    The action is converted into an actual order quantity
    using the recent 7-day demand of the current series.
    """

    metadata = {
        "render_modes": ["human"]
    }

    def __init__(
    self,
    data,
    initial_inventory=20,
    max_order_quantity=100,
    lead_time=1,
    holding_cost=0.10,
    stockout_cost=2.00,
    ordering_cost=0.50,
):

        super().__init__()

        # ====================================================
        # DATA
        # ====================================================

        self.data = (
            data
            .sort_values("date")
            .reset_index(drop=True)
        )

        self.initial_inventory = initial_inventory

        # V4:
        # Increased from 50 units to 100 units.
        self.max_order_quantity = (
            max_order_quantity
        )

        self.lead_time = lead_time

        # Optuna-configurable reward costs
        self.holding_cost = float(holding_cost)
        self.stockout_cost = float(stockout_cost)
        self.ordering_cost = float(ordering_cost)

        # ====================================================
        # ACTION SPACE
        # ====================================================
        #
        # PPO chooses a demand multiplier:
        #
        # 0  = 0.0x recent demand
        # 1  = 0.2x recent demand
        # 2  = 0.4x recent demand
        # ...
        # 10 = 2.0x recent demand
        #
        # ====================================================

        self.action_space = spaces.Discrete(11)

        # ====================================================
        # OBSERVATION SPACE
        # ====================================================
        #
        # 0 = inventory
        # 1 = lag_1
        # 2 = lag_7
        # 3 = rolling_7d
        # 4 = rolling_28d
        # 5 = sell_price
        # 6 = promotion
        # 7 = snap
        # 8 = day_of_week
        #
        # ====================================================

        self.observation_space = spaces.Box(
            low=0,
            high=np.inf,
            shape=(9,),
            dtype=np.float32,
        )

        # ====================================================
        # STATE
        # ====================================================

        self.current_step = 0

        self.inventory = (
            initial_inventory
        )

    # ========================================================
    # RESET
    # ========================================================

    def reset(
        self,
        seed=None,
        options=None,
    ):

        super().reset(
            seed=seed
        )

        self.current_step = 0

        self.inventory = (
            self.initial_inventory
        )

        observation = (
            self._get_observation()
        )

        info = {
            "inventory": self.inventory
        }

        return observation, info

    # ========================================================
    # OBSERVATION
    # ========================================================

    def _get_observation(self):

        row = self.data.iloc[
            self.current_step
        ]

        # ----------------------------------------------------
        # Extract features
        # ----------------------------------------------------

        inventory = float(
            self.inventory
        )

        lag_1 = float(
            row["lag_1"]
        )

        lag_7 = float(
            row["lag_7"]
        )

        rolling_7d = float(
            row["rolling_7d"]
        )

        rolling_28d = float(
            row["rolling_28d"]
        )

        sell_price = float(
            row["sell_price"]
        )

        promotion = float(
            row["promotion"]
        )

        snap = float(
            row["snap"]
        )

        day_of_week = float(
            row["day_of_week"]
        )

        # ----------------------------------------------------
        # Safety check
        # ----------------------------------------------------

        values = np.array(
            [
                inventory,
                lag_1,
                lag_7,
                rolling_7d,
                rolling_28d,
                sell_price,
                promotion,
                snap,
                day_of_week,
            ],
            dtype=np.float32,
        )

        values = np.nan_to_num(
            values,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        return values

    # ========================================================
    # STEP
    # ========================================================

    def step(self, action):

        # ----------------------------------------------------
        # Convert PPO action
        # ----------------------------------------------------

        action = int(action)

        action = int(
            np.clip(
                action,
                0,
                10,
            )
        )

        # ----------------------------------------------------
        # Current data row
        # ----------------------------------------------------

        row = self.data.iloc[
            self.current_step
        ]

        demand = float(
            row["demand"]
        )

        # ----------------------------------------------------
        # Inventory before ordering
        # ----------------------------------------------------

        inventory_before = float(
            self.inventory
        )

        # ====================================================
        # DEMAND-SCALED ACTION
        # ====================================================
        #
        # Recent 7-day demand is used as the scale.
        #
        # action 0  -> 0.0x
        # action 1  -> 0.2x
        # ...
        # action 10 -> 2.0x
        #
        # ====================================================

        recent_demand = float(
            row["rolling_7d"]
        )

        if not np.isfinite(
            recent_demand
        ):
            recent_demand = demand

        recent_demand = max(
            recent_demand,
            0.0
        )

        # ----------------------------------------------------
        # Demand multiplier
        # ----------------------------------------------------

        demand_multiplier = (
            action * 0.2
        )

        # ----------------------------------------------------
        # Convert multiplier into actual units
        # ----------------------------------------------------

        order_quantity = int(
            round(
                recent_demand
                * demand_multiplier
            )
        )

        # ====================================================
        # V4 ORDER CAP
        # ====================================================
        #
        # V3:
        #     maximum 50 units
        #
        # V4:
        #     maximum 100 units
        #
        # This allows high-volume series such as the
        # FOODS_3_586 TX series to order more than 50
        # units when necessary.
        #
        # ====================================================

        order_quantity = min(
            order_quantity,
            self.max_order_quantity,
        )

        order_quantity = max(
            order_quantity,
            0,
        )

        # ====================================================
        # RECEIVE ORDER
        # ====================================================

        self.inventory += (
            order_quantity
        )

        # ====================================================
        # FULFILL DEMAND
        # ====================================================

        inventory_after = (
            self.inventory - demand
        )

        self.inventory = max(
            inventory_after,
            0.0,
        )

        # ====================================================
        # REWARD
        # ====================================================

        reward = calculate_reward(
            demand=demand,
            inventory_before=inventory_before,
            inventory_after=self.inventory,
            order_quantity=order_quantity,
            holding_cost=self.holding_cost,
            stockout_cost=self.stockout_cost,
            ordering_cost=self.ordering_cost,
        )

        # ====================================================
        # MOVE TO NEXT DAY
        # ====================================================

        self.current_step += 1

        terminated = (
            self.current_step
            >= len(self.data) - 1
        )

        truncated = False

        # ====================================================
        # NEXT OBSERVATION
        # ====================================================

        if not terminated:

            observation = (
                self._get_observation()
            )

        else:

            observation = np.zeros(
                self.observation_space.shape,
                dtype=np.float32,
            )

        # ====================================================
        # INFO
        # ====================================================

        info = {
            "date": row["date"],

            "demand": demand,

            "action": action,

            "demand_multiplier":
                demand_multiplier,

            "recent_demand":
                recent_demand,

            "order_quantity":
                order_quantity,

            "inventory":
                self.inventory,

            "inventory_before":
                inventory_before,
        }

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    # ========================================================
    # RENDER
    # ========================================================

    def render(self):

        print(
            f"Step: {self.current_step} | "
            f"Inventory: {self.inventory}"
        )