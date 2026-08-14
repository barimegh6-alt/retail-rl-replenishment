import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from environment.reward import calculate_reward


def test_reward_when_order_covers_demand():
    reward = calculate_reward(
        demand=25,
        inventory_before=10,
        inventory_after=5,
        order_quantity=20,
    )

    # Holding = 5 * 0.10 = 0.50
    # Ordering = 20 * 0.50 = 10
    # No stockout
    # Total cost = 10.50
    assert reward == -10.50


def test_reward_with_stockout():
    reward = calculate_reward(
        demand=30,
        inventory_before=10,
        inventory_after=0,
        order_quantity=5,
    )

    # Available = 15
    # Stockout = 15
    # Stockout cost = 15 * 2 = 30
    # Ordering cost = 5 * 0.50 = 2.50
    assert reward == -32.50


def test_reward_when_existing_inventory_covers_demand():
    reward = calculate_reward(
        demand=10,
        inventory_before=20,
        inventory_after=10,
        order_quantity=0,
    )

    # Holding = 10 * 0.10 = 1
    assert reward == -1.0


def test_reward_with_excessive_order():
    reward = calculate_reward(
        demand=5,
        inventory_before=20,
        inventory_after=115,
        order_quantity=100,
    )

    # Holding = 115 * 0.10 = 11.5
    # Ordering = 100 * 0.50 = 50
    assert reward == -61.5
