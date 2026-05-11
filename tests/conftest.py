"""Shared pytest fixtures for Gu-Arena tests."""
from __future__ import annotations

import pytest

from environment.arena import Arena
from environment.config import GameConfig


@pytest.fixture
def small_config() -> GameConfig:
    """A tiny, deterministic config — fast to step, easy to reason about.

    Walls and food are disabled so individual mechanics can be exercised
    without interference; tests that need food or walls flip those flags
    locally.
    """
    return GameConfig(
        grid_height=8,
        grid_width=8,
        n_agents=3,
        wall_density=0.0,
        food_spawn_rate=0.0,
        seed=42,
    )


@pytest.fixture
def small_arena(small_config: GameConfig) -> Arena:
    return Arena(small_config)
