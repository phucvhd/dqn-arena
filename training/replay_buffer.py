"""Experience replay buffer for off-policy DQN training.

A DQN cannot learn from the latest transition alone — it would chase a moving
target and overfit to whatever is happening *right now*. The replay buffer
breaks that correlation: every learning step pulls a random minibatch out of
the last :attr:`capacity` transitions, turning a stream into an on-the-fly
training dataset.

Storage layout is a set of preallocated numpy arrays (one per field) plus a
ring-cursor — O(1) insertion, O(batch) sampling, no per-item allocation. The
state arrays are sized to ``observation_dim`` so an entire 50k-transition
buffer for a 309-dim observation costs roughly 60 MB — cheap.

The buffer is environment-agnostic: it stores numpy arrays and only converts
to torch tensors on :meth:`sample`, so it can be shared between CPU and CUDA
training without touching the storage path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TransitionBatch:
    """A minibatch of transitions, already on the target torch device.

    Shapes (``B`` = batch size, ``D`` = observation dim):

    * ``states``       — float32, ``(B, D)``
    * ``actions``      — int64,   ``(B,)``  (suitable for ``torch.gather``)
    * ``rewards``      — float32, ``(B,)``
    * ``next_states``  — float32, ``(B, D)``
    * ``dones``        — float32, ``(B,)``  (1.0 if terminal, 0.0 otherwise)
    """

    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    dones: torch.Tensor


class ReplayBuffer:
    """Fixed-size circular replay buffer backed by preallocated numpy arrays.

    Once the buffer fills, new transitions overwrite the oldest. Sampling is
    uniform without replacement within the currently filled slice.
    """

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        device: torch.device | str = "cpu",
        seed: int | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        if observation_dim <= 0:
            raise ValueError(f"observation_dim must be > 0, got {observation_dim}")

        self.capacity = int(capacity)
        self.observation_dim = int(observation_dim)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        self._states = np.zeros((self.capacity, self.observation_dim), dtype=np.float32)
        self._actions = np.zeros(self.capacity, dtype=np.int64)
        self._rewards = np.zeros(self.capacity, dtype=np.float32)
        self._next_states = np.zeros((self.capacity, self.observation_dim), dtype=np.float32)
        self._dones = np.zeros(self.capacity, dtype=np.float32)

        self._cursor: int = 0
        self._size: int = 0

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Append one transition. Oldest entry is overwritten once full."""
        if state.shape != (self.observation_dim,):
            raise ValueError(
                f"state shape {state.shape} does not match observation_dim "
                f"{self.observation_dim}"
            )
        if next_state.shape != (self.observation_dim,):
            raise ValueError(
                f"next_state shape {next_state.shape} does not match "
                f"observation_dim {self.observation_dim}"
            )

        i = self._cursor
        self._states[i] = state
        self._actions[i] = int(action)
        self._rewards[i] = float(reward)
        self._next_states[i] = next_state
        self._dones[i] = 1.0 if done else 0.0

        self._cursor = (self._cursor + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> TransitionBatch:
        """Draw ``batch_size`` transitions uniformly at random, as torch tensors.

        Raises ``ValueError`` if the buffer holds fewer than ``batch_size``
        transitions — callers should gate this on :meth:`__len__` (the
        trainer's ``min_buffer`` warmup).
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if batch_size > self._size:
            raise ValueError(
                f"requested batch_size={batch_size} but buffer holds {self._size}"
            )

        idx = self.rng.choice(self._size, size=batch_size, replace=False)
        return TransitionBatch(
            states=torch.from_numpy(self._states[idx]).to(self.device),
            actions=torch.from_numpy(self._actions[idx]).to(self.device),
            rewards=torch.from_numpy(self._rewards[idx]).to(self.device),
            next_states=torch.from_numpy(self._next_states[idx]).to(self.device),
            dones=torch.from_numpy(self._dones[idx]).to(self.device),
        )
