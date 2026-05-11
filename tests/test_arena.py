"""Unit tests for Arena mechanics — one assertion area per test."""
from __future__ import annotations

import numpy as np

from environment.arena import (
    ACTION_ATTACK,
    ACTION_DOWN,
    ACTION_EAT,
    ACTION_LEFT,
    ACTION_PROPOSE,
    ACTION_RIGHT,
    ACTION_UP,
    GLOBAL_VEC_LEN,
    N_ACTIONS,
    N_CHANNELS,
    Arena,
    observation_size,
)
from environment.config import GameConfig


# ----------------------------------------------------------- module-level shape
def test_action_space_size():
    assert N_ACTIONS == 7


# ------------------------------------------------------------------- reset/init
def test_reset_initialises_state(small_arena):
    cfg = small_arena.config
    assert small_arena.walls.shape == (cfg.grid_height, cfg.grid_width)
    assert small_arena.walls.dtype == np.int8
    assert small_arena.food.dtype == np.int8
    assert small_arena.energies.shape == (cfg.n_agents,)
    assert (small_arena.energies == cfg.start_energy).all()
    assert small_arena.alive.all()
    assert small_arena.step_count == 0


def test_reset_returns_observations_for_every_alive_agent(small_arena):
    obs = small_arena.reset()
    assert set(obs.keys()) == set(range(small_arena.config.n_agents))


def test_grid_is_int8_for_memory():
    arena = Arena(GameConfig(seed=0))
    assert arena.walls.dtype == np.int8
    assert arena.food.dtype == np.int8


# ----------------------------------------------------------------- world ticks
def test_apply_tax_reduces_alive_energies(small_arena):
    cfg = small_arena.config
    before = small_arena.energies.copy()
    small_arena.apply_tax()
    assert (small_arena.energies == before + cfg.survival_tax).all()


def test_apply_tax_skips_dead_agents(small_arena):
    cfg = small_arena.config
    small_arena.alive[0] = False
    before = int(small_arena.energies[0])
    small_arena.apply_tax()
    assert int(small_arena.energies[0]) == before  # untouched
    assert (small_arena.energies[1:] == cfg.start_energy + cfg.survival_tax).all()


def test_check_elimination_marks_dead_and_returns_ids(small_arena):
    small_arena.energies[0] = 0
    small_arena.energies[1] = -5
    died = small_arena.check_elimination()
    assert set(died) == {0, 1}
    assert not small_arena.alive[0] and not small_arena.alive[1]
    assert small_arena.alive[2]
    # Dead agents' positions are sentinel.
    assert (small_arena.positions[0] == -1).all()


def test_is_done_when_one_alive(small_arena):
    small_arena.alive[0] = False
    small_arena.alive[1] = False
    assert small_arena.is_done()


def test_is_done_on_max_steps(small_arena):
    small_arena.step_count = small_arena.config.max_steps
    assert small_arena.is_done()


def test_spawn_food_respects_walls_and_agents():
    cfg = GameConfig(
        grid_height=6, grid_width=6, n_agents=2,
        wall_density=0.0, food_spawn_rate=1.0,
        max_food_per_step=999, seed=0,
    )
    arena = Arena(cfg)
    # Manually drop a wall and ensure food won't spawn on it or on an agent.
    arena.walls[0, 0] = 1
    arena.spawn_food()
    assert arena.food[0, 0] == 0
    for i in range(cfg.n_agents):
        y, x = arena.positions[i]
        assert arena.food[y, x] == 0
    assert arena.food.sum() > 0


# ---------------------------------------------------------------- observations
def test_observation_shape_and_dtype():
    cfg = GameConfig(seed=0)
    arena = Arena(cfg)
    obs = arena.get_observation(0)
    expected_len = cfg.frame_stack * N_CHANNELS * cfg.vision_size * cfg.vision_size + GLOBAL_VEC_LEN
    assert obs.shape == (expected_len,)
    assert obs.shape == (observation_size(cfg),)
    assert obs.dtype == np.float32


def test_dead_agent_observation_is_zero():
    cfg = GameConfig(seed=0)
    arena = Arena(cfg)
    arena.alive[0] = False
    obs = arena.get_observation(0)
    assert (obs == 0).all()


# -------------------------------------------------------------------- step API
def test_step_returns_gym_tuple(small_arena):
    actions = {i: ACTION_UP for i in range(small_arena.config.n_agents)}
    obs, rewards, dones, info = small_arena.step(actions)
    assert isinstance(obs, dict)
    assert isinstance(rewards, dict)
    assert isinstance(dones, dict)
    assert isinstance(info, dict)
    assert "__all__" in dones
    assert info["step"] == 1
    assert info["alive_count"] == small_arena.config.n_agents


def test_move_blocked_by_wall_does_not_change_position():
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=1,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (1, 1)
    arena.walls[1, 2] = 1  # block ACTION_RIGHT
    arena.step({0: ACTION_RIGHT})
    assert (arena.positions[0] == (1, 1)).all()


def test_move_off_grid_rejected():
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=1,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (0, 0)
    arena.step({0: ACTION_UP})
    assert (arena.positions[0] == (0, 0)).all()


def test_move_blocked_by_stationary_agent():
    """Phase 2: a non-mover blocks the cell. (A mover leaving the cell does not — see following test.)"""
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (2, 2)
    arena.positions[1] = (2, 3)
    arena.step({0: ACTION_RIGHT, 1: ACTION_EAT})  # 1 stays put; 0 cannot enter
    assert (arena.positions[0] == (2, 2)).all()
    assert (arena.positions[1] == (2, 3)).all()


def test_move_following_a_leaving_neighbour_is_allowed():
    """Phase 2: when the occupier is itself moving away, the follower may take the freed cell."""
    cfg = GameConfig(grid_height=3, grid_width=4, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (1, 0)
    arena.positions[1] = (1, 1)
    arena.step({0: ACTION_RIGHT, 1: ACTION_RIGHT})
    assert (arena.positions[0] == (1, 1)).all()
    assert (arena.positions[1] == (1, 2)).all()


def test_move_conflict_higher_energy_wins():
    """Phase 2: when two agents target the same cell, the one with more energy wins."""
    cfg = GameConfig(grid_height=3, grid_width=3, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (0, 1)  # wants (1, 1) via DOWN
    arena.positions[1] = (2, 1)  # wants (1, 1) via UP
    arena.energies[0] = 50
    arena.energies[1] = 100  # higher
    arena.step({0: ACTION_DOWN, 1: ACTION_UP})
    assert (arena.positions[1] == (1, 1)).all()
    assert (arena.positions[0] == (0, 1)).all()


def test_move_swap_pair_blocked():
    """Phase 2: A wants B's cell AND B wants A's cell -> both rejected."""
    cfg = GameConfig(grid_height=1, grid_width=4, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (0, 0)
    arena.positions[1] = (0, 1)
    arena.step({0: ACTION_RIGHT, 1: ACTION_LEFT})
    assert (arena.positions[0] == (0, 0)).all()
    assert (arena.positions[1] == (0, 1)).all()


def test_step_emits_attack_outcome_with_hits_and_kill_flag():
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=3,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (2, 2)
    arena.positions[1] = (2, 3)  # adjacent, will survive
    arena.positions[2] = (1, 1)  # adjacent diagonally
    arena.energies[1] = 100
    arena.energies[2] = 5  # under |attack_damage|
    _, _, _, info = arena.step({0: ACTION_ATTACK, 1: ACTION_UP, 2: ACTION_UP})
    attacks = info["attacks"]
    assert len(attacks) == 1, "only one attacker, one outcome"
    outcome = attacks[0]
    assert outcome["attacker"] == 0
    assert outcome["attacker_pos"] == [2, 2]
    hits_by_id = {h["id"]: h for h in outcome["hits"]}
    assert set(hits_by_id) == {1, 2}
    assert hits_by_id[1]["killed"] is False
    assert hits_by_id[2]["killed"] is True
    assert hits_by_id[2]["pos"] == [1, 1]


def test_step_emits_attack_miss_with_empty_hits():
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (0, 0)
    arena.positions[1] = (4, 4)
    _, _, _, info = arena.step({0: ACTION_ATTACK, 1: ACTION_UP})
    assert info["attacks"] == [
        {"attacker": 0, "attacker_pos": [0, 0], "hits": []}
    ]


def test_attack_kills_two_enemies_in_one_swing():
    """Phase 2: a single attack hits every adjacent enemy; both kill bonuses are credited."""
    cfg = GameConfig(grid_height=3, grid_width=3, n_agents=3,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (1, 1)
    arena.positions[1] = (0, 0)  # diagonal -> within 8-neighbourhood
    arena.positions[2] = (2, 2)  # diagonal -> within 8-neighbourhood
    arena.energies[0] = 100
    arena.energies[1] = 5
    arena.energies[2] = 5
    e0_before = int(arena.energies[0])
    _, _, _, info = arena.step({0: ACTION_ATTACK, 1: ACTION_UP, 2: ACTION_UP})
    assert not arena.alive[1] and not arena.alive[2]
    killers = [killer for killer, _ in info["kills"]]
    assert killers.count(0) == 2
    # attack_cost (-5) + 2 * kill_bonus (40) + survival_tax (-1) = +34
    assert int(arena.energies[0]) == e0_before + cfg.attack_cost + 2 * cfg.kill_bonus + cfg.survival_tax


def test_eat_consumes_food_and_grants_energy():
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=1,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    y, x = int(arena.positions[0, 0]), int(arena.positions[0, 1])
    arena.food[y, x] = 1
    energy_before = int(arena.energies[0])
    arena.step({0: ACTION_EAT})
    # eat_reward + survival_tax
    assert arena.food[y, x] == 0
    assert int(arena.energies[0]) == energy_before + cfg.eat_reward + cfg.survival_tax


def test_attack_damages_adjacent_enemy():
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (2, 2)
    arena.positions[1] = (2, 3)  # adjacent
    energy_before = int(arena.energies[1])
    arena.step({0: ACTION_ATTACK, 1: ACTION_UP})
    assert int(arena.energies[1]) < energy_before


def test_attack_miss_when_no_adjacent_enemy():
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (0, 0)
    arena.positions[1] = (4, 4)  # far away
    _, rewards, _, info = arena.step({0: ACTION_ATTACK, 1: ACTION_UP})
    assert info["kills"] == []
    # attack_miss negative reward should appear (alongside survive +1)
    assert rewards[0] < cfg.reward_survive


def test_attack_kill_grants_bonus_and_marks_dead():
    cfg = GameConfig(grid_height=5, grid_width=5, n_agents=2,
                     wall_density=0.0, food_spawn_rate=0.0, seed=0)
    arena = Arena(cfg)
    arena.positions[0] = (2, 2)
    arena.positions[1] = (2, 3)
    arena.energies[1] = 5  # under |attack_damage|
    e0_before = int(arena.energies[0])
    _, _, _, info = arena.step({0: ACTION_ATTACK, 1: ACTION_UP})
    assert not arena.alive[1]
    assert (0, 1) in info["kills"]
    # 0 pays attack_cost(-5), gains kill_bonus(+20), pays survival_tax(-1).
    expected = e0_before + cfg.attack_cost + cfg.kill_bonus + cfg.survival_tax
    assert int(arena.energies[0]) == expected


def test_propose_below_threshold_is_rejected():
    cfg = GameConfig(seed=0)
    arena = Arena(cfg)
    arena.energies[0] = cfg.propose_threshold - 1
    _, _, _, info = arena.step({0: ACTION_PROPOSE})
    assert 0 not in info["rule_proposals"]


def test_propose_at_threshold_is_accepted():
    cfg = GameConfig(seed=0)
    arena = Arena(cfg)
    arena.energies[0] = cfg.propose_threshold + 10
    _, _, _, info = arena.step({0: ACTION_PROPOSE})
    assert 0 in info["rule_proposals"]


def test_step_increments_counter(small_arena):
    for expected in range(1, 4):
        small_arena.step({i: ACTION_UP for i in range(small_arena.config.n_agents)})
        assert small_arena.step_count == expected
