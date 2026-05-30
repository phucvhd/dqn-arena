"""Tests for visualization.logger.StepLogger — single-CSV format."""
from __future__ import annotations

import pandas as pd

from agents.random_agent import RandomAgent
from environment.arena import Arena, ACTION_ATTACK, ACTION_PROPOSE, ACTION_UP
from environment.config import GameConfig
from visualization.logger import StepLogger


_EXPECTED_COLUMNS = [
    "round_id", "step", "agent_id",
    "energy", "pos_x", "pos_y", "action", "reward", "is_alive",
    "agents_alive", "food_count",
    "survival_tax", "food_spawn_rate", "attack_damage", "vision_range",
    "rule_changed", "rule_change_detail",
    "attack_target", "received_attack_from",
]


def test_logger_writes_one_row_per_agent_per_step(tmp_path):
    cfg = GameConfig(grid_height=6, grid_width=6, n_agents=3,
                     food_spawn_rate=0.0, seed=1)
    arena = Arena(cfg)
    agents = [RandomAgent(i, seed=i) for i in range(cfg.n_agents)]
    log_path = tmp_path / "round.csv"

    n_steps = 5
    observations = arena._all_observations()
    with StepLogger(log_path, "round_test_001") as logger:
        for _ in range(n_steps):
            actions = {}
            for agent in agents:
                if arena.alive[agent.agent_id]:
                    actions[agent.agent_id] = agent.act(observations.get(agent.agent_id))
            observations, rewards, _, info = arena.step(actions)
            logger.log_step(arena, actions, rewards, info)

    df = pd.read_csv(log_path)
    assert list(df.columns) == _EXPECTED_COLUMNS
    assert (df["round_id"] == "round_test_001").all()
    assert len(df) == n_steps * cfg.n_agents
    assert sorted(df["step"].unique().tolist()) == list(range(1, n_steps + 1))
    assert (df.groupby("step").size() == cfg.n_agents).all()
    dead_rows = df[df["is_alive"] == 0]
    if len(dead_rows):
        assert (dead_rows["pos_y"] == -1).all()
        assert (dead_rows["pos_x"] == -1).all()


def test_logger_pandas_dtypes_are_numeric(tmp_path):
    cfg = GameConfig(grid_height=6, grid_width=6, n_agents=2,
                     food_spawn_rate=0.0, seed=2)
    arena = Arena(cfg)
    log_path = tmp_path / "round.csv"
    with StepLogger(log_path, "round_test_dtypes") as logger:
        actions = {0: 0, 1: 0}
        _, rewards, _, info = arena.step(actions)
        logger.log_step(arena, actions, rewards, info)

    df = pd.read_csv(log_path)
    for col in ["step", "agent_id", "action", "energy", "pos_x", "pos_y", "is_alive"]:
        assert pd.api.types.is_integer_dtype(df[col]), f"{col} should be integer"
    assert pd.api.types.is_float_dtype(df["reward"])


def test_logger_raises_after_close(tmp_path):
    cfg = GameConfig(seed=3)
    arena = Arena(cfg)
    log_path = tmp_path / "x.csv"
    logger = StepLogger(log_path, "round_test_close")
    logger.close()
    try:
        logger.log_step(arena, {}, {})
    except RuntimeError:
        return
    raise AssertionError("log_step should have raised after close()")


def test_attack_columns_populated_when_agent_hits(tmp_path):
    """attack_target and received_attack_from are filled on hit; empty otherwise."""
    cfg = GameConfig(
        grid_height=5, grid_width=5, n_agents=2,
        food_spawn_rate=0.0, seed=21,
    )
    arena = Arena(cfg)
    arena.positions[0] = (2, 2)
    arena.positions[1] = (2, 3)   # adjacent — agent 0 will hit agent 1
    arena.energies[1] = 50        # survives the hit

    log_path = tmp_path / "round.csv"
    with StepLogger(log_path, "round_test_attack") as logger:
        _, rewards, _, info = arena.step({0: ACTION_ATTACK, 1: ACTION_UP})
        logger.log_step(arena, {0: ACTION_ATTACK, 1: ACTION_UP}, rewards, info)

    df = pd.read_csv(log_path, dtype=str, keep_default_na=False)
    row0 = df[df["agent_id"] == "0"].iloc[0]
    row1 = df[df["agent_id"] == "1"].iloc[0]

    assert row0["attack_target"] == "1", "attacker row should list victim id"
    assert row0["received_attack_from"] == "", "attacker was not hit"
    assert row1["attack_target"] == "", "victim did not attack"
    assert row1["received_attack_from"] == "0", "victim row should list attacker id"


def test_attack_columns_empty_when_no_attack(tmp_path):
    """Both attack columns are empty strings when no attack action occurs."""
    cfg = GameConfig(
        grid_height=6, grid_width=6, n_agents=2,
        food_spawn_rate=0.0, seed=5,
    )
    arena = Arena(cfg)
    log_path = tmp_path / "round.csv"
    with StepLogger(log_path, "round_test_no_attack") as logger:
        _, rewards, _, info = arena.step({0: ACTION_UP, 1: ACTION_UP})
        logger.log_step(arena, {0: ACTION_UP, 1: ACTION_UP}, rewards, info)

    df = pd.read_csv(log_path, dtype=str)
    assert (df["attack_target"].fillna("") == "").all()
    assert (df["received_attack_from"].fillna("") == "").all()


def test_attack_columns_empty_on_miss(tmp_path):
    """attack_target stays empty when the agent attacks but hits nobody."""
    cfg = GameConfig(
        grid_height=6, grid_width=6, n_agents=2,
        food_spawn_rate=0.0, seed=7,
    )
    arena = Arena(cfg)
    # Place agents far apart so attack misses.
    arena.positions[0] = (0, 0)
    arena.positions[1] = (5, 5)

    log_path = tmp_path / "round.csv"
    with StepLogger(log_path, "round_test_miss") as logger:
        _, rewards, _, info = arena.step({0: ACTION_ATTACK, 1: ACTION_UP})
        logger.log_step(arena, {0: ACTION_ATTACK, 1: ACTION_UP}, rewards, info)

    df = pd.read_csv(log_path, dtype=str, keep_default_na=False)
    row0 = df[df["agent_id"] == "0"].iloc[0]
    assert row0["attack_target"] == "", "miss should leave attack_target empty"
