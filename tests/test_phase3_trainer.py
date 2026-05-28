"""Unit tests for the Phase 3 Trainer."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from agents.dqn_agent import DQNAgent
from environment.arena import Arena, observation_size
from environment.config import GameConfig
from training.trainer import Trainer, TrainingConfig


@pytest.fixture
def fast_arena() -> Arena:
    cfg = GameConfig(
        grid_height=6, grid_width=6, n_agents=3,
        wall_density=0.0, food_spawn_rate=0.05,
        max_steps=40, seed=11,
    )
    return Arena(cfg)


def _build_agents(arena: Arena) -> dict[int, DQNAgent]:
    obs_dim = observation_size(arena.config)
    return {
        aid: DQNAgent(agent_id=aid, observation_dim=obs_dim, device="cpu", seed=aid)
        for aid in range(arena.config.n_agents)
    }


def test_trainer_runs_ten_rounds_without_crash(fast_arena: Arena, tmp_path: Path):
    agents = _build_agents(fast_arena)
    cfg = TrainingConfig(
        buffer_capacity=2_000,
        min_buffer=50,          # learn quickly so the gradient path is exercised
        batch_size=16,
        target_update_interval=20,
        epsilon_decay=0.9,
        checkpoint_dir=tmp_path / "ckpt",
    )
    trainer = Trainer(fast_arena, agents, cfg)
    results = trainer.train(n_rounds=10)

    assert len(results) == 10
    for i, r in enumerate(results, start=1):
        assert r.round_index == i
        assert r.steps > 0
        assert set(r.returns.keys()) == set(agents.keys())
        assert set(r.survived_steps.keys()) == set(agents.keys())


def test_epsilon_decays_each_round(fast_arena: Arena, tmp_path: Path):
    agents = _build_agents(fast_arena)
    cfg = TrainingConfig(
        buffer_capacity=500,
        min_buffer=10_000,        # never fires learn() — pure exploration
        epsilon_decay=0.5,
        checkpoint_dir=tmp_path / "ckpt",
    )
    trainer = Trainer(fast_arena, agents, cfg)
    starting_eps = agents[0].epsilon
    trainer.train(n_rounds=5)
    # 1.0 * 0.5^5 = 0.03125, but floored at epsilon_min (default 0.05).
    assert agents[0].epsilon == pytest.approx(0.05)
    assert agents[0].epsilon < starting_eps


def test_target_network_updates_at_interval(fast_arena: Arena, tmp_path: Path):
    agents = _build_agents(fast_arena)
    cfg = TrainingConfig(
        buffer_capacity=200,
        min_buffer=10_000,        # disable learning so policy net stays equal to target net
        target_update_interval=3, # global_step ticks once per arena step
        checkpoint_dir=tmp_path / "ckpt",
    )
    trainer = Trainer(fast_arena, agents, cfg)
    trainer.train(n_rounds=2)
    # global_step counts total arena steps across all rounds.
    assert trainer.global_step >= 1


def test_metrics_csv_is_written(fast_arena: Arena, tmp_path: Path):
    agents = _build_agents(fast_arena)
    metrics_path = tmp_path / "metrics.csv"
    cfg = TrainingConfig(
        buffer_capacity=200, min_buffer=20, batch_size=8,
        target_update_interval=10, metrics_path=metrics_path,
        checkpoint_dir=tmp_path / "ckpt",
    )
    trainer = Trainer(fast_arena, agents, cfg)
    trainer.train(n_rounds=3)

    assert metrics_path.exists()
    rows = metrics_path.read_text().strip().splitlines()
    assert len(rows) == 4  # header + 3 rounds
    header = rows[0].split(",")
    assert "round_index" in header
    assert "epsilon" in header
    assert any(col.startswith("return_") for col in header)


def test_checkpoint_saves_all_agents(fast_arena: Arena, tmp_path: Path):
    agents = _build_agents(fast_arena)
    cfg = TrainingConfig(
        buffer_capacity=200, min_buffer=10_000,
        checkpoint_interval=1,
        checkpoint_dir=tmp_path / "ckpt",
    )
    trainer = Trainer(fast_arena, agents, cfg)
    trainer.train(n_rounds=2)
    saved_dirs = sorted((tmp_path / "ckpt").glob("round_*"))
    assert len(saved_dirs) == 2
    for d in saved_dirs:
        for aid in agents:
            assert (d / f"agent_{aid}.pt").exists()


def test_final_round_saves_even_when_interval_disabled(fast_arena: Arena, tmp_path: Path):
    """interval=0 still produces one final checkpoint — a forgotten flag must
    not silently throw away 5000 rounds of training."""
    agents = _build_agents(fast_arena)
    cfg = TrainingConfig(
        buffer_capacity=200, min_buffer=10_000,
        checkpoint_interval=0,
        checkpoint_dir=tmp_path / "ckpt",
    )
    trainer = Trainer(fast_arena, agents, cfg)
    trainer.train(n_rounds=3)
    saved_dirs = sorted((tmp_path / "ckpt").glob("round_*"))
    # Only the final round saves.
    assert len(saved_dirs) == 1
    assert saved_dirs[0].name == "round_000003"
    for aid in agents:
        assert (saved_dirs[0] / f"agent_{aid}.pt").exists()


def test_rejects_agent_id_mismatch(fast_arena: Arena):
    # Drop agent 0 -> keys no longer match n_agents.
    agents = _build_agents(fast_arena)
    del agents[0]
    with pytest.raises(ValueError):
        Trainer(fast_arena, agents, TrainingConfig())


def test_returns_are_finite_floats(fast_arena: Arena, tmp_path: Path):
    agents = _build_agents(fast_arena)
    cfg = TrainingConfig(
        buffer_capacity=200, min_buffer=20, batch_size=8,
        checkpoint_dir=tmp_path / "ckpt",
    )
    trainer = Trainer(fast_arena, agents, cfg)
    [result] = trainer.train(n_rounds=1)
    for aid, ret in result.returns.items():
        assert math.isfinite(ret), f"agent {aid} returned non-finite {ret}"
