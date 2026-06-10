"""Deep Q-Network agent (Phase 3).

In ML terms: a DQN is a regressor that predicts the expected discounted
return :math:`Q(s, a)` for every action ``a`` reachable from state ``s``.
Training is plain supervised regression on the Bellman target

.. math:: y = r + \\gamma\\, \\max_{a'} Q_{target}(s', a')\\, (1 - done)

with two stabilising tricks that traditional ML does not need but RL does:

1. **Replay buffer** (see :mod:`training.replay_buffer`) — break the temporal
   correlation between consecutive transitions so SGD does not chase a
   non-stationary target.
2. **Target network** — a frozen copy of the policy network used to compute
   ``y``. Without it the regression target moves every gradient step, which
   diverges like training a model on labels it just produced.

Each DQN-Arena agent owns an independent DQN — no parameter sharing, no
centralised critic. That mirrors the adversarial setting: an agent only sees
its own observation and gets no privileged access to others' policies.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from agents.base_agent import BaseAgent
from training.replay_buffer import TransitionBatch


N_ACTIONS_DEFAULT = 7


def _select_device() -> torch.device:
    """Auto-detect CUDA, fall back to CPU.

    The master prompt explicitly pins this contract; MPS is intentionally
    not auto-selected to keep behaviour identical across teammates' machines.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork(nn.Module):
    """MLP Q-function: ``observation -> Q-value per action``.

    Architecture matches the master prompt: ``Linear(obs, 128) + ReLU ->
    Linear(128, 128) + ReLU -> Linear(128, n_actions)``. Plain MLP because
    the observation is already a flattened (frame-stack + global vector); a
    CNN would be wasted on a 5x5 local view.
    """

    def __init__(self, observation_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent(BaseAgent):
    """Epsilon-greedy DQN agent backed by an MLP Q-network."""

    def __init__(
        self,
        agent_id: int,
        observation_dim: int,
        n_actions: int = N_ACTIONS_DEFAULT,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        device: torch.device | str | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(agent_id)

        self.observation_dim = int(observation_dim)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.device = torch.device(device) if device is not None else _select_device()

        # Two networks with identical architecture and synced weights. The
        # target net never trains directly; it is hard-copied from policy_net
        # every ``target_update_interval`` steps (managed by the Trainer).
        self.policy_net = QNetwork(self.observation_dim, self.n_actions).to(self.device)
        self.target_net = QNetwork(self.observation_dim, self.n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()

        # Action exploration RNG is independent of torch so eval scripts can
        # seed it without touching torch's global state.
        self.rng = np.random.default_rng(seed)

    # --------------------------------------------------------------- BaseAgent
    def observe(self, observation: np.ndarray | None) -> None:
        """No-op: DQNAgent is memoryless beyond what the buffer stores.

        Frame stacking and observation construction happen inside
        :class:`environment.arena.Arena`; the trainer just hands transitions
        to :meth:`learn`.
        """
        return None

    def act(self, observation: np.ndarray | None) -> int:
        """Epsilon-greedy action selection.

        ``observation=None`` means the agent is dead this step; we still
        return a valid action id so callers can pass it untouched into a
        do-nothing branch — the Arena ignores actions for dead agents.
        """
        if observation is None:
            return 0
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            state = torch.from_numpy(np.asarray(observation, dtype=np.float32)).to(self.device)
            q_values = self.policy_net(state.unsqueeze(0))
            return int(q_values.argmax(dim=1).item())

    def learn(self, batch: Any | None = None) -> float | None:
        """Run one gradient step on a TransitionBatch. Returns the loss value.

        The trainer is responsible for gating on ``len(buffer) >= min_buffer``
        and passing in a sampled batch. Passing ``None`` is a no-op (matches
        :class:`BaseAgent`'s contract).
        """
        if batch is None:
            return None
        if not isinstance(batch, TransitionBatch):
            raise TypeError(
                f"DQNAgent.learn expects TransitionBatch, got {type(batch).__name__}"
            )

        # Current Q(s, a): gather along the action axis -> (B,).
        q_current = self.policy_net(batch.states).gather(
            1, batch.actions.unsqueeze(1)
        ).squeeze(1)

        # Target y = r + gamma * max_a' Q_target(s', a') * (1 - done).
        with torch.no_grad():
            q_next_max = self.target_net(batch.next_states).max(dim=1).values
            q_target = batch.rewards + self.gamma * q_next_max * (1.0 - batch.dones)

        loss = self.loss_fn(q_current, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().item())

    # ------------------------------------------------------------- helpers
    def update_target(self) -> None:
        """Hard-copy policy weights into the target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self, factor: float) -> None:
        """Multiplicative decay clipped at ``epsilon_min``.

        The Trainer calls this once per round (a.k.a. "ván" / episode) so the
        schedule is independent of round length.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * float(factor))

    def save(self, path: str | Path) -> None:
        """Persist policy/target weights, optimizer state, and epsilon."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_id": self.agent_id,
                "observation_dim": self.observation_dim,
                "n_actions": self.n_actions,
                "policy_state": self.policy_net.state_dict(),
                "target_state": self.target_net.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        """Restore a checkpoint produced by :meth:`save`."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=True)
        if ckpt["observation_dim"] != self.observation_dim:
            raise ValueError(
                f"checkpoint observation_dim={ckpt['observation_dim']} does not "
                f"match agent observation_dim={self.observation_dim}"
            )
        if ckpt["n_actions"] != self.n_actions:
            raise ValueError(
                f"checkpoint n_actions={ckpt['n_actions']} does not match "
                f"agent n_actions={self.n_actions}"
            )
        self.policy_net.load_state_dict(ckpt["policy_state"])
        self.target_net.load_state_dict(ckpt["target_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.epsilon = float(ckpt["epsilon"])
