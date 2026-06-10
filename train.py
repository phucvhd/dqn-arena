"""Headless DQN training entry point (Phase 3).

Usage::

    uv run python train.py                          # uses application.yaml
    uv run python train.py --config my_run.yaml     # override config file

All parameters live in the YAML config file (default: ``application.yaml``).
Edit that file to change hyperparameters — no CLI flags needed.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import yaml

from agents.dqn_agent import DQNAgent
from environment.arena import Arena, observation_size
from environment.config import GameConfig
from training.trainer import Trainer, TrainingConfig


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------

def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        data = yaml.safe_load(fh)
    return data or {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base; override wins on conflicts."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


_BASE_CONFIG = Path("application.yaml")


def _build_game_config(cfg: dict[str, Any]) -> GameConfig:
    g = cfg.get("game", {})
    return GameConfig(
        grid_height=g.get("grid_height", 20),
        grid_width=g.get("grid_width", 20),
        food_spawn_rate=g.get("food_spawn_rate", 0.03),
        max_food_per_step=g.get("max_food_per_step", 3),
        n_agents=g.get("n_agents", 4),
        start_energy=g.get("start_energy", 100),
        survival_tax=g.get("survival_tax", -1),
        tax_escalation_rate=g.get("tax_escalation_rate", 0.05),
        tax_escalation_cap=g.get("tax_escalation_cap", -10),
        move_cost=g.get("move_cost", -1),
        attack_cost=g.get("attack_cost", -5),
        attack_damage=g.get("attack_damage", -15),
        eat_reward=g.get("eat_reward", 10),
        kill_bonus=g.get("kill_bonus", 20),
        energy_floor=g.get("energy_floor", 0),
        vision_size=g.get("vision_size", 5),
        frame_stack=g.get("frame_stack", 4),
        max_steps=g.get("max_steps", 1000),
        propose_threshold=g.get("propose_threshold", 150),
        propose_cost=g.get("propose_cost", -3),
        reward_survive=g.get("reward_survive", 1.0),
        reward_eat=g.get("reward_eat", 5.0),
        reward_kill=g.get("reward_kill", 10.0),
        reward_rule_change=g.get("reward_rule_change", 3.0),
        reward_die=g.get("reward_die", -10.0),
        reward_attack_miss=g.get("reward_attack_miss", -2.0),
        reward_invalid=g.get("reward_invalid", -0.5),
        cell_size=g.get("cell_size", 28),
        render_fps=g.get("render_fps", 10),
        panel_width=g.get("panel_width", 340),
        header_height=g.get("header_height", 64),
        footer_height=g.get("footer_height", 110),
        margin=g.get("margin", 18),
        seed=g.get("seed", None),
    )


def _build_training_config(cfg: dict[str, Any]) -> TrainingConfig:
    t = cfg.get("training", {})
    metrics = t.get("metrics_path")
    step_log = t.get("step_log_dir")
    return TrainingConfig(
        learning_rate=t.get("learning_rate", 1e-4),
        gamma=t.get("gamma", 0.99),
        batch_size=t.get("batch_size", 64),
        buffer_capacity=t.get("buffer_capacity", 50_000),
        min_buffer=t.get("min_buffer", 1_000),
        target_update_interval=t.get("target_update_interval", 500),
        epsilon_start=t.get("epsilon_start", 1.0),
        epsilon_min=t.get("epsilon_min", 0.05),
        epsilon_decay=t.get("epsilon_decay", 0.995),
        checkpoint_interval=t.get("checkpoint_interval", 0),
        checkpoint_dir=Path(t.get("checkpoint_dir", "checkpoints")),
        metrics_path=Path(metrics) if metrics else None,
        step_log_dir=Path(step_log) if step_log else None,
        step_log_mode=t.get("step_log_mode", "full"),
        seed=t.get("seed", None),
    )


# ---------------------------------------------------------------------------
# Agent / Arena construction
# ---------------------------------------------------------------------------

def _build_arena(game_config: GameConfig) -> Arena:
    return Arena(game_config)


def _build_agents(arena: Arena, training_cfg: TrainingConfig) -> dict[int, DQNAgent]:
    obs_dim = observation_size(arena.config)
    seed = training_cfg.seed
    return {
        aid: DQNAgent(
            agent_id=aid,
            observation_dim=obs_dim,
            n_actions=7,
            learning_rate=training_cfg.learning_rate,
            gamma=training_cfg.gamma,
            epsilon_start=training_cfg.epsilon_start,
            epsilon_min=training_cfg.epsilon_min,
            seed=(seed + aid) if seed is not None else None,
        )
        for aid in range(arena.config.n_agents)
    }


def _resume_agents(
    agents: dict[int, DQNAgent],
    resume_dir: Path,
    reset_epsilon: bool,
    epsilon_start: float,
) -> None:
    """Load each agent from ``<resume_dir>/agent_<i>.pt``."""
    if not resume_dir.is_dir():
        raise FileNotFoundError(f"resume dir does not exist: {resume_dir}")
    print(f">>> Resuming from {resume_dir}")
    for aid, agent in agents.items():
        ckpt_path = resume_dir / f"agent_{aid}.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"missing checkpoint for agent {aid}: {ckpt_path}")
        agent.load(ckpt_path)
        if reset_epsilon:
            agent.epsilon = epsilon_start
        print(f"    agent_{aid}: epsilon={agent.epsilon:.4f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="DQN-Arena DQN training")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("application.yaml"),
        help="Path to YAML config file (default: application.yaml)",
    )
    args = parser.parse_args()

    if not args.config.is_file():
        raise FileNotFoundError(f"Config file not found: {args.config}")

    cfg = _load_yaml(_BASE_CONFIG) if _BASE_CONFIG.is_file() else {}
    if args.config != _BASE_CONFIG:
        cfg = _deep_merge(cfg, _load_yaml(args.config))
    run_cfg = cfg.get("run", {})

    game_config = _build_game_config(cfg)
    training_config = _build_training_config(cfg)

    n_rounds: int = run_cfg.get("rounds", 50)
    resume_path: str | None = run_cfg.get("resume")
    reset_epsilon: bool = bool(run_cfg.get("reset_epsilon", False))

    arena = _build_arena(game_config)
    agents = _build_agents(arena, training_config)

    if resume_path is not None:
        _resume_agents(
            agents,
            Path(resume_path),
            reset_epsilon,
            training_config.epsilon_start,
        )

    trainer = Trainer(arena, agents, training_config)

    device = agents[0].device
    print(
        f"--- Training start --- config={args.config} rounds={n_rounds} "
        f"agents={game_config.n_agents} grid={game_config.grid_height}x{game_config.grid_width} "
        f"obs_dim={trainer.obs_dim} device={device}"
    )
    start = time.perf_counter()
    results = trainer.train(n_rounds)
    elapsed = time.perf_counter() - start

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
    final_dir = training_config.checkpoint_dir / f"round_{n_rounds:06d}"
    print(f"final_checkpoint={final_dir}  ({game_config.n_agents} agents)")
    if training_config.metrics_path is not None:
        print(f"metrics_csv={training_config.metrics_path}")
    if training_config.step_log_dir is not None:
        mode = training_config.step_log_mode
        logged = 2 if (mode == "quick" and n_rounds > 2) else len(results)
        label = "first + last" if mode == "quick" else f"{logged} rounds"
        print(f"step_logs_dir={training_config.step_log_dir}  ({label} logged, mode={mode})")


if __name__ == "__main__":
    main()
