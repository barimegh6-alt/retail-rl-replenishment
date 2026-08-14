def calculate_reward(
    demand,
    inventory_before,
    inventory_after,
    order_quantity,
    holding_cost=0.10,
    stockout_cost=2.00,
    ordering_cost=0.50,
):
    """
    Calculate inventory-management reward.

    The environment assumes the order is received before
    today's demand is fulfilled.

    Parameters
    ----------
    demand : float
        Actual demand for the current day.

    inventory_before : float
        Inventory available before placing today's order.

    inventory_after : float
        Inventory remaining after fulfilling demand.

    order_quantity : int
        Quantity ordered by the agent.

    holding_cost : float
        Cost per unit of ending inventory.

    stockout_cost : float
        Penalty per unit of unmet demand.

    ordering_cost : float
        Cost per unit ordered.

    Returns
    -------
    float
        Negative total inventory-management cost.
    """

    # --------------------------------------------------------
    # Inventory available to satisfy demand
    # --------------------------------------------------------

    available_inventory = (
        inventory_before
        + order_quantity
    )

    # --------------------------------------------------------
    # Unfulfilled demand
    # --------------------------------------------------------

    stockout_units = max(
        demand - available_inventory,
        0.0
    )

    # --------------------------------------------------------
    # Ending inventory
    # --------------------------------------------------------

    ending_inventory = max(
        inventory_after,
        0.0
    )

    # --------------------------------------------------------
    # Holding cost
    # --------------------------------------------------------

    holding = (
        ending_inventory
        * holding_cost
    )

    # --------------------------------------------------------
    # Stockout penalty
    # --------------------------------------------------------

    stockout = (
        stockout_units
        * stockout_cost
    )

    # --------------------------------------------------------
    # Ordering cost
    # --------------------------------------------------------

    ordering = (
        order_quantity
        * ordering_cost
    )

    # --------------------------------------------------------
    # Total cost
    # --------------------------------------------------------

    total_cost = (
        holding
        + stockout
        + ordering
    )

    # --------------------------------------------------------
    # RL reward
    # --------------------------------------------------------

    reward = -total_cost

    return reward