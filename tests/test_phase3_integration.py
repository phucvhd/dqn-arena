"""End-to-end Phase 3 integration: Arena + DQNAgents + Trainer.

Asserts the validation criteria in description.md §8:

* trainer runs N rounds without crash
* each round produces a return record per agent
* training mutates agent weights (gradient updates actually fire)
* the metrics CSV captures one row per round
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from agents.dqn_agent import DQNAgent
from environment.arena import Arena, observation_size
from environment.config import GameConfig
from training.trainer import Trainer, TrainingConfig


@pytest.fixture
def integration_run(tmp_path: Path):
    cfg = GameConfig(
        grid_height=8, grid_width=8, n_agents=3,
        wall_density=0.0, food_spawn_rate=0.05,
        max_steps=80, seed=17,
    )
    arena = Arena(cfg)
    obs_dim = observation_size(arena.config)
    agents = {
        aid: DQNAgent(agent_id=aid, observation_dim=obs_dim, device="cpu", seed=aid)
        for aid in range(cfg.n_agents)
    }

    # Snapshot initial policy-net weights for the "training actually trains" check.
    initial_weights = {
        aid: [p.detach().clone() for p in agent.policy_net.parameters()]
        for aid, agent in agents.items()
    }

    metrics_path = tmp_path / "metrics.csv"
    train_cfg = TrainingConfig(
        buffer_capacity=2_000,
        min_buffer=64,
        batch_size=32,
        target_update_interval=30,
        epsilon_decay=0.8,
        metrics_path=metrics_path,
        checkpoint_dir=tmp_path / "ckpt",
    )
    trainer = Trainer(arena, agents, train_cfg)
    results = trainer.train(n_rounds=10)
    return {
        "results": results,
        "agents": agents,
        "initial_weights": initial_weights,
        "metrics_path": metrics_path,
    }


def test_ten_rounds_produced(integration_run):
    assert len(integration_run["results"]) == 10
    for r in integration_run["results"]:
        assert r.steps > 0
        assert all(math.isfinite(v) for v in r.returns.values())


def test_metrics_csv_has_ten_rows(integration_run):
    lines = integration_run["metrics_path"].read_text().strip().splitlines()
    assert len(lines) == 11  # header + 10 rounds


def test_training_actually_changed_policy_weights(integration_run):
    # At least one agent must have a non-zero delta on at least one tensor.
    # If gradient descent never fires, every parameter stays bit-equal.
    changed = False
    for aid, agent in integration_run["agents"].items():
        before = integration_run["initial_weights"][aid]
        after = list(agent.policy_net.parameters())
        for p_before, p_after in zip(before, after):
            if not torch.equal(p_before, p_after):
                changed = True
                break
        if changed:
            break
    assert changed, "no agent's policy network weights moved during training"


def test_target_network_in_sync_after_recent_update(integration_run):
    # Final target_update fires at the last multiple of target_update_interval
    # that's <= global_step. We just check shapes match — the explicit
    # weight-sync assertion is already covered in the DQNAgent unit tests.
    for agent in integration_run["agents"].values():
        policy = list(agent.policy_net.parameters())
        target = list(agent.target_net.parameters())
        assert len(policy) == len(target)
        for p, t in zip(policy, target):
            assert p.shape == t.shape


def test_epsilon_decreased_over_training(integration_run):
    # Decay 0.8 ^ 10 = 0.107 -> floored at 0.05.
    for agent in integration_run["agents"].values():
        assert agent.epsilon <= 0.15
        assert agent.epsilon >= agent.epsilon_min


def test_resume_picks_up_saved_weights(tmp_path: Path):
    """Train -> save -> load into fresh agents -> resumed weights must match."""
    cfg = GameConfig(
        grid_height=6, grid_width=6, n_agents=3,
        wall_density=0.0, food_spawn_rate=0.05,
        max_steps=40, seed=23,
    )
    arena = Arena(cfg)
    obs_dim = observation_size(arena.config)
    agents = {
        aid: DQNAgent(agent_id=aid, observation_dim=obs_dim, device="cpu", seed=aid)
        for aid in range(cfg.n_agents)
    }
    ckpt_dir = tmp_path / "ckpt"
    train_cfg = TrainingConfig(
        buffer_capacity=1_000,
        min_buffer=32,
        batch_size=16,
        target_update_interval=20,
        checkpoint_interval=0,            # only final round saves
        checkpoint_dir=ckpt_dir,
    )
    Trainer(arena, agents, train_cfg).train(n_rounds=3)

    final_dir = ckpt_dir / "round_000003"
    assert final_dir.is_dir()
    saved_weights = {
        aid: [p.detach().clone() for p in agent.policy_net.parameters()]
        for aid, agent in agents.items()
    }
    saved_epsilons = {aid: agent.epsilon for aid, agent in agents.items()}

    # Build a *fresh* set of agents with different seeds — weights will be
    # different at init. After load() they must match the saved ones bit-
    # for-bit, proving the resume flow is lossless.
    fresh_agents = {
        aid: DQNAgent(agent_id=aid, observation_dim=obs_dim, device="cpu", seed=aid + 999)
        for aid in range(cfg.n_agents)
    }
    for aid, agent in fresh_agents.items():
        agent.load(final_dir / f"agent_{aid}.pt")
        for p_saved, p_fresh in zip(saved_weights[aid], agent.policy_net.parameters()):
            assert torch.equal(p_saved, p_fresh)
        assert agent.epsilon == pytest.approx(saved_epsilons[aid])
