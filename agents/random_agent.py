"""Uniform-random baseline agent — exercises the Arena without any learning."""
from __future__ import annotations

from typing import Any

import numpy as np

from agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Picks a uniformly random action every step.

    Used in Phase 1 to validate that the environment loop, energy economy,
    food spawning, and elimination logic all behave correctly without any
    learned policy contaminating the test.
    """

    def __init__(self, agent_id: int, n_actions: int = 7, seed: int | None = None) -> None:
        super().__init__(agent_id)
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def observe(self, observation: np.ndarray | None) -> None:
        return None

    def act(self, observation: np.ndarray | None) -> int:
        return int(self.rng.integers(0, self.n_actions))

    def learn(self, batch: Any | None = None) -> float | None:
        return None
