"""Phase 1 integration test — full random-agent round.

Each test asserts one of the master-prompt Phase 1 validation criteria
(``GU_ARENA_MASTER_PROMPT.md`` §5 Phase 1). The round is run once inside
the module-scoped fixture; each test then checks a separate signal recorded
during the run so failures point at exactly which criterion regressed.
"""
from __future__ import annotations

import pytest

from agents.random_agent import RandomAgent
from environment.arena import Arena
from environment.config import GameConfig


@pytest.fixture(scope="module")
def round_():
    cfg = GameConfig(seed=123, max_steps=2000)
    arena = Arena(cfg)
    agents = [RandomAgent(agent_id=i, seed=cfg.seed + i) for i in range(cfg.n_agents)]

    initial_alive = int(arena.alive.sum())
    food_observed = False
    energy_decreased = False
    agent_died = False
    rewards_returned = False

    prev_energies = arena.energies.copy()
    observations = arena._all_observations()

    while not arena.is_done():
        actions: dict[int, int] = {}
        for agent in agents:
            if arena.alive[agent.agent_id]:
                obs = observations.get(agent.agent_id)
                agent.observe(obs)
                actions[agent.agent_id] = agent.act(obs)

        observations, rewards, _dones, _info = arena.step(actions)

        if rewards:
            rewards_returned = True
        if arena.food.sum() > 0:
            food_observed = True
        for i in range(cfg.n_agents):
            if arena.alive[i] and arena.energies[i] < prev_energies[i]:
                energy_decreased = True
                break
        prev_energies = arena.energies.copy()
        if int(arena.alive.sum()) < initial_alive:
            agent_died = True

    return {
        "cfg": cfg,
        "arena": arena,
        "food_observed": food_observed,
        "energy_decreased": energy_decreased,
        "agent_died": agent_died,
        "rewards_returned": rewards_returned,
    }


def test_food_spawns_during_round(round_):
    assert round_["food_observed"], "no food appeared during the round"


def test_energy_decreases_over_time(round_):
    assert round_["energy_decreased"], "no alive agent's energy ever dropped between ticks"


def test_at_least_one_agent_dies(round_):
    assert round_["agent_died"], "every agent survived — energy floor is not eliminating"


def test_round_terminates(round_):
    arena = round_["arena"]
    cfg = round_["cfg"]
    survivors = int(arena.alive.sum())
    assert survivors <= 1 or arena.step_count >= cfg.max_steps, (
        f"round ended with {survivors} survivors at step {arena.step_count}"
    )


def test_step_returns_rewards(round_):
    assert round_["rewards_returned"], "Arena.step never returned a non-empty rewards dict"
