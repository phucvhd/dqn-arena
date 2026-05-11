"""Abstract base class shared by every agent that plugs into the Arena."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseAgent(ABC):
    """Interface contract every concrete agent must satisfy.

    The Arena owns the world (grid, food, positions). An agent owns only its
    brain: a policy and, optionally, learning machinery (replay buffer,
    optimiser). Keeping the split clean lets us swap a RandomAgent for a
    DQNAgent (Phase 3) without touching :class:`environment.arena.Arena`.
    """

    def __init__(self, agent_id: int) -> None:
        self.agent_id = agent_id

    @abstractmethod
    def observe(self, observation: np.ndarray | None) -> None:
        """Receive the latest observation from the Arena.

        May mutate internal state (e.g., advance a frame-stack buffer) but
        must not return an action. Implementations may treat ``None`` as a
        no-op (e.g., the agent is dead).
        """

    @abstractmethod
    def act(self, observation: np.ndarray | None) -> int:
        """Pick an action id in ``[0, N_ACTIONS)``.

        The observation is passed again here so stateless policies (RandomAgent)
        do not need to consult :meth:`observe`. Stateful policies should rely
        on whatever was cached in :meth:`observe`.
        """

    @abstractmethod
    def learn(self, batch: Any | None = None) -> float | None:
        """Perform one parameter update. Return loss if applicable.

        Phase 1 / RandomAgent: no-op, returns ``None``.
        Phase 3 / DQNAgent: backprop over a replay-buffer minibatch.
        """
