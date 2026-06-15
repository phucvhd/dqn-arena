"""Independent-DQN training loop for DQN-Arena (Phase 3).

One :class:`Trainer` drives an :class:`environment.arena.Arena` through many
**rounds** (a.k.a. "ván" — never call them episodes; that vocabulary clash
with traditional RL writeups is intentional in this project).

Each agent owns:

* its own :class:`agents.dqn_agent.DQNAgent` (independent parameters, no
  centralised critic, no sharing),
* its own :class:`training.replay_buffer.ReplayBuffer` (so an agent's death
  early on does not poison another agent's training distribution),
* its own epsilon schedule (decayed once per round).

The trainer is environment-shape-agnostic: observation dimensionality is read
from the Arena's config via :func:`environment.arena.observation_size`, so the
Arbiter expanding the global vector in Phase 4 will not require a rewrite
here.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from agents.dqn_agent import DQNAgent
from environment.arena import Arena, observation_size
from training.replay_buffer import ReplayBuffer
from visualization.logger import StepLogger


@dataclass
class TrainingConfig:
    """All knobs for the DQN training loop.

    Keep these separate from :class:`environment.config.GameConfig`: the
    Arbiter (Phase 4) is allowed to mutate game parameters at runtime, but
    must never touch training hyperparameters.
    """

    learning_rate: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 50_000
    min_buffer: int = 1_000
    target_update_interval: int = 500          # arena steps, not learning steps
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995               # multiplicative, per round
    checkpoint_interval: int = 0               # 0 = disabled
    checkpoint_dir: Path = field(default_factory=lambda: Path("checkpoints"))
    metrics_path: Path | None = None           # optional per-round CSV
    step_log_dir: Path | None = None           # if set, write StepLogger CSVs here, one per round
    step_log_mode: str = "full"                # "full" = every round; "quick" = first + last only
    seed: int | None = None

    def __post_init__(self) -> None:
        # Sampling a minibatch needs at least batch_size transitions, so the
        # warmup gate must be >= batch_size. Catching this at construction
        # time turns a confusing "ValueError on sample" mid-training into an
        # immediate, actionable error.
        #
        # Note: ``buffer_capacity < min_buffer`` is intentionally allowed —
        # setting ``min_buffer`` larger than the capacity is a legitimate
        # "disable learning entirely" idiom used in tests.
        if self.min_buffer < self.batch_size:
            raise ValueError(
                f"min_buffer ({self.min_buffer}) must be >= batch_size "
                f"({self.batch_size})"
            )


@dataclass
class RoundResult:
    """Summary of a single round, suitable for metric logging."""

    round_index: int
    steps: int
    returns: dict[int, float]
    survived_steps: dict[int, int]
    survivors: list[int]
    winner: int                                # -1 if no single survivor
    mean_loss: float                           # NaN if no learning step fired
    epsilon: float


class Trainer:
    """Orchestrate training across many rounds with independent DQN agents."""

    def __init__(
        self,
        arena: Arena,
        agents: dict[int, DQNAgent],
        config: TrainingConfig,
    ) -> None:
        if set(agents.keys()) != set(range(arena.config.n_agents)):
            raise ValueError(
                f"agents keys {sorted(agents.keys())} do not cover the arena's "
                f"n_agents={arena.config.n_agents} ({list(range(arena.config.n_agents))})"
            )

        self.arena = arena
        self.agents = agents
        self.config = config
        self.obs_dim = observation_size(arena.config)

        self.buffers: dict[int, ReplayBuffer] = {
            aid: ReplayBuffer(
                capacity=config.buffer_capacity,
                observation_dim=self.obs_dim,
                device=agent.device,
                seed=(config.seed + aid) if config.seed is not None else None,
            )
            for aid, agent in agents.items()
        }

        self.global_step: int = 0
        self._metrics_writer: csv.DictWriter[str] | None = None
        self._metrics_fh = None
        if config.metrics_path is not None:
            self._open_metrics(config.metrics_path)

    # --------------------------------------------------------------- training
    def train(self, n_rounds: int) -> list[RoundResult]:
        """Run ``n_rounds`` rounds end-to-end, returning per-round summaries."""
        if n_rounds <= 0:
            raise ValueError(f"n_rounds must be > 0, got {n_rounds}")

        results: list[RoundResult] = []
        try:
            for round_idx in range(1, n_rounds + 1):
                result = self.run_round(round_idx, total_rounds=n_rounds)
                results.append(result)
                self._log_metrics(result)
                if self._should_checkpoint(round_idx, n_rounds):
                    self.checkpoint(round_idx)
                print(f"Round {round_idx} finished")
        finally:
            self._close_metrics()
        return results

    def run_round(self, round_index: int, total_rounds: int = 0) -> RoundResult:
        """Run a single round and update each agent's parameters in-place.

        ``total_rounds`` is passed by :meth:`train` so the quick-log mode can
        identify the last round.  Default 0 means "unknown" — always log.
        """
        cfg = self.config
        n_agents = self.arena.config.n_agents

        observations = self.arena.reset()
        returns: dict[int, float] = {aid: 0.0 for aid in self.agents}
        survived_steps: dict[int, int] = {aid: 0 for aid in self.agents}
        losses: list[float] = []
        zero_state = np.zeros(self.obs_dim, dtype=np.float32)

        step_logger = (
            self._open_step_log(round_index)
            if self._should_log_round(round_index, total_rounds)
            else None
        )
        try:
            while not self.arena.is_done():
                # Snapshot observations the agents acted on — these are the s_t we
                # store in the buffer; next_obs after step() becomes s_{t+1}.
                prev_obs = observations

                actions: dict[int, int] = {}
                for aid, agent in self.agents.items():
                    if not self.arena.alive[aid]:
                        continue
                    obs_t = prev_obs.get(aid)
                    if obs_t is None:
                        continue
                    agent.observe(obs_t)
                    actions[aid] = agent.act(obs_t)

                observations, rewards, dones, info = self.arena.step(actions)
                self.global_step += 1

                if step_logger is not None:
                    step_logger.log_step(self.arena, actions, info)

                for aid, action in actions.items():
                    reward = float(rewards.get(aid, 0.0))
                    done = bool(dones.get(aid, False))
                    next_state = observations.get(aid)
                    if next_state is None:
                        # Agent died this step — buffer needs a same-shape next_state.
                        next_state = zero_state

                    state_t = prev_obs[aid]
                    self.buffers[aid].push(state_t, action, reward, next_state, done)
                    returns[aid] += reward
                    if not done:
                        survived_steps[aid] += 1

                    # Learn only if this agent's buffer has enough samples.
                    buf = self.buffers[aid]
                    if len(buf) >= cfg.min_buffer:
                        batch = buf.sample(cfg.batch_size)
                        loss = self.agents[aid].learn(batch)
                        if loss is not None:
                            losses.append(loss)

                # One target sync covers every agent — keeps their target nets in
                # sync with their respective policy nets at the same cadence.
                if (
                    cfg.target_update_interval > 0
                    and self.global_step % cfg.target_update_interval == 0
                ):
                    for agent in self.agents.values():
                        agent.update_target()
        finally:
            if step_logger is not None:
                step_logger.close()

        for agent in self.agents.values():
            agent.decay_epsilon(cfg.epsilon_decay)

        survivors = [aid for aid in range(n_agents) if self.arena.alive[aid]]
        winner = survivors[0] if len(survivors) == 1 else -1
        # Every agent shares the same schedule, so reporting agent 0's epsilon
        # is representative.
        epsilon = self.agents[0].epsilon

        return RoundResult(
            round_index=round_index,
            steps=self.arena.step_count,
            returns=returns,
            survived_steps=survived_steps,
            survivors=survivors,
            winner=winner,
            mean_loss=float(np.mean(losses)) if losses else float("nan"),
            epsilon=epsilon,
        )

    # ---------------------------------------------------------- step logging
    def _should_log_round(self, round_index: int, total_rounds: int) -> bool:
        """Return True if this round should produce a step-log CSV.

        ``total_rounds == 0`` means the caller did not provide a total (e.g.
        direct :meth:`run_round` call from tests) — treat as always-log.
        """
        if self.config.step_log_dir is None:
            return False
        if self.config.step_log_mode == "quick":
            return total_rounds == 0 or round_index == 1 or round_index == total_rounds
        return True  # "full" — every round

    def _open_step_log(self, round_index: int) -> StepLogger | None:
        """Open a per-round step CSV under ``step_log_dir`` if configured.

        Filename format mirrors ``main.py``: ``round_<YYYYMMDD>_<HHMMSS>_<NNN>``.
        ``NNN`` here is the trainer's round index, zero-padded so a 1k-round
        run sorts naturally in the file browser.
        """
        if self.config.step_log_dir is None:
            return None
        out_dir = Path(self.config.step_log_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        round_id = f"round_{timestamp}_{round_index:06d}"
        cfg = self.config
        training_params = {
            "learning_rate": cfg.learning_rate,
            "gamma": cfg.gamma,
            "batch_size": cfg.batch_size,
            "buffer_capacity": cfg.buffer_capacity,
            "min_buffer": cfg.min_buffer,
            "target_update_interval": cfg.target_update_interval,
            "epsilon_start": cfg.epsilon_start,
            "epsilon_min": cfg.epsilon_min,
            "epsilon_decay": cfg.epsilon_decay,
        }
        return StepLogger(out_dir / f"{round_id}.csv", round_id, training_params=training_params)

    # -------------------------------------------------------- checkpointing
    def checkpoint(self, round_index: int) -> Path:
        """Save every agent under ``checkpoint_dir/round_<NNNNNN>/agent_<i>.pt``."""
        out_dir = self.config.checkpoint_dir / f"round_{round_index:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for aid, agent in self.agents.items():
            agent.save(out_dir / f"agent_{aid}.pt")
        return out_dir

    def _should_checkpoint(self, round_index: int, n_rounds: int) -> bool:
        # Final round always saves so a long training run never ends empty-
        # handed — even if the user forgot to pass --checkpoint-interval.
        if round_index == n_rounds:
            return True
        interval = self.config.checkpoint_interval
        if interval <= 0:
            return False
        return round_index % interval == 0

    # ----------------------------------------------------------- metrics CSV
    def _open_metrics(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._metrics_fh = path.open("w", newline="")
        fieldnames = [
            "round_index", "steps", "winner", "mean_loss", "epsilon",
            *[f"return_{i}" for i in range(self.arena.config.n_agents)],
            *[f"survived_{i}" for i in range(self.arena.config.n_agents)],
        ]
        self._metrics_writer = csv.DictWriter(self._metrics_fh, fieldnames=fieldnames)
        self._metrics_writer.writeheader()

    def _log_metrics(self, result: RoundResult) -> None:
        if self._metrics_writer is None:
            return
        row: dict[str, float | int] = {
            "round_index": result.round_index,
            "steps": result.steps,
            "winner": result.winner,
            "mean_loss": result.mean_loss,
            "epsilon": result.epsilon,
        }
        for aid, ret in result.returns.items():
            row[f"return_{aid}"] = ret
        for aid, surv in result.survived_steps.items():
            row[f"survived_{aid}"] = surv
        self._metrics_writer.writerow(row)
        if self._metrics_fh is not None:
            self._metrics_fh.flush()

    def _close_metrics(self) -> None:
        if self._metrics_fh is not None:
            self._metrics_fh.close()
            self._metrics_fh = None
            self._metrics_writer = None
