"""Sanity checks on the GameConfig dataclass."""
from environment.config import GameConfig


def test_default_config_is_valid():
    cfg = GameConfig()
    assert cfg.n_agents > 1
    assert cfg.grid_height > 0 and cfg.grid_width > 0
    assert cfg.start_energy > 0
    assert cfg.survival_tax < 0, "survival tax must be a cost"
    assert cfg.move_cost < 0
    assert cfg.attack_cost < 0
    assert cfg.attack_damage < 0
    assert cfg.eat_reward > 0
    assert cfg.kill_bonus > 0
    assert cfg.energy_floor == 0
    assert cfg.frame_stack >= 1
    assert cfg.vision_size >= 1 and cfg.vision_size % 2 == 1, "vision must be odd to centre"


def test_config_is_mutable_for_arbiter():
    """Phase 4 mutates GameConfig at runtime — verify the dataclass is not frozen."""
    cfg = GameConfig()
    cfg.survival_tax = -3
    cfg.food_spawn_rate = 0.1
    assert cfg.survival_tax == -3
    assert cfg.food_spawn_rate == 0.1
