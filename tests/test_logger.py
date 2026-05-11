"""Tests for visualization.logger.StepLogger — CSV format + pandas round-trip."""
from __future__ import annotations

import pandas as pd

from agents.random_agent import RandomAgent
from environment.arena import Arena
from environment.config import GameConfig
from visualization.logger import StepLogger


def test_logger_writes_one_row_per_agent_per_step(tmp_path):
    cfg = GameConfig(grid_height=6, grid_width=6, n_agents=3,
                     wall_density=0.0, food_spawn_rate=0.0, seed=1)
    arena = Arena(cfg)
    agents = [RandomAgent(i, seed=i) for i in range(cfg.n_agents)]
    log_path = tmp_path / "round.csv"

    n_steps = 5
    observations = arena._all_observations()
    with StepLogger(log_path) as logger:
        for _ in range(n_steps):
            actions = {}
            for agent in agents:
                if arena.alive[agent.agent_id]:
                    actions[agent.agent_id] = agent.act(observations.get(agent.agent_id))
            observations, rewards, _, _ = arena.step(actions)
            logger.log_step(arena, actions, rewards)

    df = pd.read_csv(log_path)
    assert list(df.columns) == ["step", "agent_id", "action", "energy", "y", "x", "reward", "alive"]
    assert len(df) == n_steps * cfg.n_agents
    # Step values cover [1, n_steps] inclusive.
    assert sorted(df["step"].unique().tolist()) == list(range(1, n_steps + 1))
    # Each step has exactly n_agents rows.
    assert (df.groupby("step").size() == cfg.n_agents).all()
    # Dead agents are logged with position (-1, -1).
    dead_rows = df[df["alive"] == 0]
    if len(dead_rows):
        assert (dead_rows["y"] == -1).all()
        assert (dead_rows["x"] == -1).all()


def test_logger_pandas_dtypes_are_numeric(tmp_path):
    cfg = GameConfig(grid_height=6, grid_width=6, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=2)
    arena = Arena(cfg)
    log_path = tmp_path / "round.csv"
    with StepLogger(log_path) as logger:
        actions = {0: 0, 1: 0}  # both UP
        _, rewards, _, _ = arena.step(actions)
        logger.log_step(arena, actions, rewards)

    df = pd.read_csv(log_path)
    for col in ["step", "agent_id", "action", "energy", "y", "x", "alive"]:
        assert pd.api.types.is_integer_dtype(df[col]), f"{col} should be integer"
    assert pd.api.types.is_float_dtype(df["reward"])


def test_logger_raises_after_close(tmp_path):
    cfg = GameConfig(seed=3)
    arena = Arena(cfg)
    log_path = tmp_path / "x.csv"
    logger = StepLogger(log_path)
    logger.close()
    try:
        logger.log_step(arena, {}, {})
    except RuntimeError:
        return
    raise AssertionError("log_step should have raised after close()")
