"""Headless DQN training entry point (Phase 3).

Usage::

    uv run python train.py --rounds 50
    uv run python train.py --rounds 5000 --grid 20 --agents 4 \\
        --metrics logs/training_metrics.csv \\
        --checkpoint-interval 500 --checkpoint-dir checkpoints/run01

The script wires together :class:`environment.arena.Arena`,
:class:`agents.dqn_agent.DQNAgent` instances (one per arena agent), and
:class:`training.trainer.Trainer`. It does not start the pygame renderer —
that path remains owned by ``main.py``.

By default no per-round CSV is written; pass ``--metrics`` to enable it.
Checkpointing is opt-in via ``--checkpoint-interval > 0``.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from agents.dqn_agent import DQNAgent
from environment.arena import Arena, observation_size
from environment.config import GameConfig
from training.trainer import Trainer, TrainingConfig


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gu-Arena DQN training")
    p.add_argument("--rounds", type=int, default=50, help="Number of rounds to train")
    p.add_argument("--agents", type=int, default=4, help="Number of agents in the arena")
    p.add_argument("--grid", type=int, default=20, help="Grid side (height = width)")
    p.add_argument("--max-steps", type=int, default=1000, help="Max steps per round")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")

    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer", type=int, default=50_000, help="Replay buffer capacity")
    p.add_argument("--min-buffer", type=int, default=1_000,
                   help="Transitions required before learning starts")
    p.add_argument("--target-update", type=int, default=500,
                   help="Hard-copy target net every N global arena steps")
    p.add_argument("--epsilon-start", type=float, default=1.0)
    p.add_argument("--epsilon-min", type=float, default=0.05)
    p.add_argument("--epsilon-decay", type=float, default=0.995)

    p.add_argument("--metrics", type=Path, default=None,
                   help="Optional per-round metrics CSV (logs/training_metrics.csv)")
    p.add_argument("--step-log-dir", type=Path, default=None,
                   help="If set, write a per-round StepLogger CSV (17 cols, "
                        "matches main.py output) into this directory. One file per "
                        "round, named round_<ts>_<NNNNNN>.csv.")
    p.add_argument("--checkpoint-interval", type=int, default=0,
                   help="Save every N rounds (0 = disabled). Final round always saved.")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--resume", type=Path, default=None,
                   help="Resume from a checkpoint directory (e.g. "
                        "checkpoints/run01/round_005000). Loads each agent_<i>.pt "
                        "and continues training. Point --checkpoint-dir somewhere "
                        "new to avoid overwriting the source.")
    p.add_argument("--reset-epsilon", action="store_true",
                   help="When resuming, ignore the saved epsilon and start fresh "
                        "from --epsilon-start (useful for fine-tuning runs).")
    return p.parse_args()


def _build_arena(args: argparse.Namespace) -> Arena:
    game_config = GameConfig(
        grid_height=args.grid,
        grid_width=args.grid,
        n_agents=args.agents,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    return Arena(game_config)


def _build_agents(arena: Arena, args: argparse.Namespace) -> dict[int, DQNAgent]:
    obs_dim = observation_size(arena.config)
    return {
        aid: DQNAgent(
            agent_id=aid,
            observation_dim=obs_dim,
            n_actions=7,
            learning_rate=args.lr,
            gamma=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_min=args.epsilon_min,
            seed=args.seed + aid,
        )
        for aid in range(arena.config.n_agents)
    }


def _build_training_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        learning_rate=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer,
        min_buffer=args.min_buffer,
        target_update_interval=args.target_update,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        checkpoint_interval=args.checkpoint_interval,
        checkpoint_dir=args.checkpoint_dir,
        metrics_path=args.metrics,
        step_log_dir=args.step_log_dir,
        seed=args.seed,
    )


def _resume_agents(agents: dict[int, DQNAgent], resume_dir: Path,
                   reset_epsilon: bool, epsilon_start: float) -> None:
    """Load each agent from ``<resume_dir>/agent_<i>.pt``.

    Each checkpoint restores policy + target weights, optimizer state, and
    epsilon. When ``reset_epsilon`` is True, the saved epsilon is overridden
    by ``epsilon_start`` so the resumed run begins with fresh exploration
    (useful for fine-tuning a converged policy in a new environment).
    """
    if not resume_dir.is_dir():
        raise FileNotFoundError(f"--resume dir does not exist: {resume_dir}")
    print(f">>> Resuming from {resume_dir}")
    for aid, agent in agents.items():
        ckpt_path = resume_dir / f"agent_{aid}.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"missing checkpoint for agent {aid}: {ckpt_path}"
            )
        agent.load(ckpt_path)
        if reset_epsilon:
            agent.epsilon = epsilon_start
        print(f"    agent_{aid}: epsilon={agent.epsilon:.4f}")


def main() -> None:
    args = _parse_args()
    arena = _build_arena(args)
    agents = _build_agents(arena, args)

    if args.resume is not None:
        _resume_agents(agents, args.resume, args.reset_epsilon, args.epsilon_start)

    trainer = Trainer(arena, agents, _build_training_config(args))

    device = agents[0].device
    print(
        f"--- Training start --- rounds={args.rounds} agents={args.agents} "
        f"grid={args.grid}x{args.grid} obs_dim={trainer.obs_dim} device={device}"
    )
    start = time.perf_counter()
    results = trainer.train(args.rounds)
    elapsed = time.perf_counter() - start

    # Brief stdout summary — full per-round detail lives in the metrics CSV.
    winners = [r.winner for r in results]
    decisive = sum(1 for w in winners if w >= 0)
    avg_steps = sum(r.steps for r in results) / max(1, len(results))
    last_eps = results[-1].epsilon if results else float("nan")
    print(
        f"--- Training done in {elapsed:.2f}s "
        f"({elapsed / max(1, len(results)):.3f}s/round) ---"
    )
    print(
        f"decisive_rounds={decisive}/{len(results)} avg_steps={avg_steps:.1f} "
        f"final_epsilon={last_eps:.4f}"
    )
    final_dir = args.checkpoint_dir / f"round_{args.rounds:06d}"
    print(f"final_checkpoint={final_dir}  ({args.agents} agents)")
    if args.metrics is not None:
        print(f"metrics_csv={args.metrics}")
    if args.step_log_dir is not None:
        print(f"step_logs_dir={args.step_log_dir}  ({len(results)} CSV files)")


if __name__ == "__main__":
    main()
