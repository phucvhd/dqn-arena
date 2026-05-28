"""Tests for visualization.logger.StepLogger — CSV format + world sidecar."""
from __future__ import annotations

import json

import pandas as pd

from agents.random_agent import RandomAgent
from environment.arena import Arena, ACTION_ATTACK, ACTION_PROPOSE, ACTION_UP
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
    with StepLogger(log_path, "round_test_001") as logger:
        for _ in range(n_steps):
            actions = {}
            for agent in agents:
                if arena.alive[agent.agent_id]:
                    actions[agent.agent_id] = agent.act(observations.get(agent.agent_id))
            observations, rewards, _, _ = arena.step(actions)
            logger.log_step(arena, actions, rewards)

    df = pd.read_csv(log_path)
    assert list(df.columns) == [
        "round_id", "step", "agent_id",
        "energy", "pos_x", "pos_y", "action", "reward", "is_alive",
        "agents_alive", "food_count",
        "survival_tax", "food_spawn_rate", "attack_damage", "vision_range",
        "rule_changed", "rule_change_detail",
    ]
    assert (df["round_id"] == "round_test_001").all()
    assert len(df) == n_steps * cfg.n_agents
    # Step values cover [1, n_steps] inclusive.
    assert sorted(df["step"].unique().tolist()) == list(range(1, n_steps + 1))
    # Each step has exactly n_agents rows.
    assert (df.groupby("step").size() == cfg.n_agents).all()
    # Dead agents are logged with position (-1, -1).
    dead_rows = df[df["is_alive"] == 0]
    if len(dead_rows):
        assert (dead_rows["pos_y"] == -1).all()
        assert (dead_rows["pos_x"] == -1).all()


def test_logger_pandas_dtypes_are_numeric(tmp_path):
    cfg = GameConfig(grid_height=6, grid_width=6, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=2)
    arena = Arena(cfg)
    log_path = tmp_path / "round.csv"
    with StepLogger(log_path, "round_test_dtypes") as logger:
        actions = {0: 0, 1: 0}  # both UP
        _, rewards, _, _ = arena.step(actions)
        logger.log_step(arena, actions, rewards)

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


def test_world_sidecar_captures_walls_food_and_rule_events(tmp_path):
    """The .world.json sidecar should snapshot static walls, food per step,
    config, and rule_proposal events from the info dict."""
    cfg = GameConfig(
        grid_height=6, grid_width=6, n_agents=2,
        wall_density=0.1, food_spawn_rate=0.0, seed=11,
    )
    arena = Arena(cfg)
    arena.energies[0] = cfg.propose_threshold + 5  # so action 6 is accepted
    log_path = tmp_path / "round.csv"

    with StepLogger(log_path, "round_test_sidecar") as logger:
        _, rewards, _, info = arena.step({0: ACTION_PROPOSE, 1: 0})
        logger.log_step(arena, {0: ACTION_PROPOSE, 1: 0}, rewards, info)
        # Manually drop a food cell to make sure the sidecar serialises it.
        arena.food[3, 3] = 1
        _, rewards2, _, info2 = arena.step({0: 0, 1: 0})
        logger.log_step(arena, {0: 0, 1: 0}, rewards2, info2)

    world_path = log_path.with_suffix(".world.json")
    assert world_path.exists(), "sidecar JSON must be written next to the CSV"
    payload = json.loads(world_path.read_text())

    assert payload["schema_version"] == 1
    assert payload["config"]["grid_height"] == cfg.grid_height
    assert payload["config"]["seed"] == cfg.seed
    assert isinstance(payload["walls"], list)

    # Food snapshot: step "2" should contain the cell we manually placed.
    assert "1" in payload["food_by_step"]
    assert "2" in payload["food_by_step"]
    assert [3, 3] in payload["food_by_step"]["2"]

    # Rule event from the first step.
    assert any(ev["step"] == 1 and ev["agent_id"] == 0 for ev in payload["rule_events"])


def test_world_sidecar_captures_attack_events(tmp_path):
    cfg = GameConfig(
        grid_height=5, grid_width=5, n_agents=2,
        wall_density=0.0, food_spawn_rate=0.0, seed=21,
    )
    arena = Arena(cfg)
    arena.positions[0] = (2, 2)
    arena.positions[1] = (2, 3)  # adjacent
    arena.energies[1] = 5  # will die from one hit
    log_path = tmp_path / "round.csv"

    with StepLogger(log_path, "round_test_attacks") as logger:
        _, rewards, _, info = arena.step({0: ACTION_ATTACK, 1: ACTION_UP})
        logger.log_step(arena, {0: ACTION_ATTACK, 1: ACTION_UP}, rewards, info)

    world = json.loads(log_path.with_suffix(".world.json").read_text())
    assert len(world["attack_events"]) == 1
    event = world["attack_events"][0]
    assert event["step"] == 1
    assert event["attacker"] == 0
    assert event["attacker_pos"] == [2, 2]
    assert len(event["hits"]) == 1
    hit = event["hits"][0]
    assert hit["id"] == 1
    assert hit["pos"] == [2, 3]
    assert hit["killed"] is True


def test_world_sidecar_can_be_disabled(tmp_path):
    cfg = GameConfig(grid_height=4, grid_width=4, n_agents=2, wall_density=0.0,
                     food_spawn_rate=0.0, seed=12)
    arena = Arena(cfg)
    log_path = tmp_path / "round.csv"
    with StepLogger(log_path, "round_test_no_sidecar", write_world=False) as logger:
        _, rewards, _, info = arena.step({0: 0, 1: 0})
        logger.log_step(arena, {0: 0, 1: 0}, rewards, info)
    assert log_path.exists()
    assert not log_path.with_suffix(".world.json").exists()
