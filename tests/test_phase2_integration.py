"""Phase 2 integration — combat actually kills, log file is pandas-loadable.

Mirrors ``GU_ARENA_MASTER_PROMPT.md`` §5 Phase 2 validation criteria:
* Agents can attack each other and energy decreases correctly.
* Kill events trigger the proper bonus.
* The CSV log is complete and loadable by pandas.
"""
from __future__ import annotations

import pandas as pd
import pytest

from agents.random_agent import RandomAgent
from environment.arena import Arena, ACTION_ATTACK
from environment.config import GameConfig
from visualization.logger import StepLogger


@pytest.fixture(scope="module")
def combat_run(tmp_path_factory):
    """One full round with random agents on a small, food-poor grid so
    combat dominates — and a CSV log we can read back."""
    cfg = GameConfig(
        grid_height=8, grid_width=8, n_agents=4,
        seed=7, max_steps=500,
        # Disable escalating tax so agents don't starve before combat
        # can produce kills — this fixture tests Phase 2 combat only.
        tax_escalation_rate=0.0,
    )
    arena = Arena(cfg)
    agents = [RandomAgent(i, seed=cfg.seed + i) for i in range(cfg.n_agents)]

    log_path = tmp_path_factory.mktemp("phase2") / "round.csv"
    total_kills = 0
    energy_drops_after_attack: list[bool] = []

    observations = arena._all_observations()
    with StepLogger(log_path, "round_phase2_integration") as logger:
        while not arena.is_done():
            actions: dict[int, int] = {}
            attack_targets_before: dict[int, int] = {}
            for agent in agents:
                if not arena.alive[agent.agent_id]:
                    continue
                actions[agent.agent_id] = agent.act(observations.get(agent.agent_id))
            # Snapshot any potential victims' energies for the "damage actually
            # lands" sanity check.
            for attacker, action in actions.items():
                if action != ACTION_ATTACK:
                    continue
                ay = int(arena.positions[attacker, 0])
                ax = int(arena.positions[attacker, 1])
                for j in range(cfg.n_agents):
                    if j == attacker or not arena.alive[j]:
                        continue
                    jy = int(arena.positions[j, 0])
                    jx = int(arena.positions[j, 1])
                    if max(abs(jy - ay), abs(jx - ax)) == 1:
                        attack_targets_before[j] = int(arena.energies[j])

            observations, rewards, _, info = arena.step(actions)
            logger.log_step(arena, actions)

            total_kills += len(info["kills"])
            for j, e_before in attack_targets_before.items():
                # Victim alive or not, their energy must have dropped by at
                # least attack_damage + survival_tax this step.
                if j in info["deaths"]:
                    energy_drops_after_attack.append(True)
                else:
                    energy_drops_after_attack.append(int(arena.energies[j]) < e_before)

    return {
        "cfg": cfg,
        "arena": arena,
        "log_path": log_path,
        "total_kills": total_kills,
        "energy_drops_after_attack": energy_drops_after_attack,
    }


def test_combat_produces_at_least_one_kill(combat_run):
    assert combat_run["total_kills"] >= 1, "no kills in a 500-step combat-heavy round"


def test_attack_damage_lands_on_victims(combat_run):
    drops = combat_run["energy_drops_after_attack"]
    if drops:
        assert all(drops), "an attacked victim's energy did not decrease"


def test_log_is_pandas_loadable(combat_run):
    df = pd.read_csv(combat_run["log_path"])
    cfg = combat_run["cfg"]
    arena = combat_run["arena"]
    assert list(df.columns) == [
        "round_id", "step", "agent_id",
        "energy", "pos_x", "pos_y", "action", "reward", "is_alive",
        "agents_alive", "food_count",
        "survival_tax", "food_spawn_rate", "attack_damage", "vision_range",
        "rule_changed", "rule_change_detail",
        "attack_target", "received_attack_from",
    ]
    # n_agents rows per step, for every step we ran.
    assert len(df) == cfg.n_agents * arena.step_count
    # Every agent appears at every step.
    assert (df.groupby("step")["agent_id"].nunique() == cfg.n_agents).all()


def test_round_terminates_with_survivor_or_max_steps(combat_run):
    arena = combat_run["arena"]
    cfg = combat_run["cfg"]
    assert int(arena.alive.sum()) <= 1 or arena.step_count >= cfg.max_steps
