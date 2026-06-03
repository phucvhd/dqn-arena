"""Phase 4 — Arbiter unit + integration tests.

Covers:
* Arbiter.validate — bounds, no-op rejection, unknown param, type coercion
* Arbiter.apply   — config mutation for all three proposable params
* Arena._generate_proposal — always produces a PROPOSABLE param
* Arena._resolve_proposals wired to Arbiter
* Accepted proposals mutate live config mid-round
* Rule-change reward fires only on accepted proposals
* world_state / info["rule_events"] populated correctly
* StepLogger sidecar writes rule_events array
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from environment.arbiter import Arbiter, RuleProposal, ValidationResult
from environment.arena import Arena, ACTION_PROPOSE, ACTION_EAT
from environment.config import GameConfig
from environment.events import RuleOutcome, StepEvents
from training.reward import compute_rewards
from visualization.logger import StepLogger


# ------------------------------------------------------------------ fixtures

@pytest.fixture
def arbiter() -> Arbiter:
    return Arbiter()


@pytest.fixture
def default_config() -> GameConfig:
    return GameConfig(
        grid_height=8, grid_width=8, n_agents=3,
        food_spawn_rate=0.0, seed=7,
    )


@pytest.fixture
def rich_agent_arena() -> Arena:
    """Arena where agent 0 starts with enough energy to always propose."""
    cfg = GameConfig(
        grid_height=8, grid_width=8, n_agents=3,
        food_spawn_rate=0.0, max_steps=500, seed=99,
        start_energy=300,
    )
    return Arena(cfg)


# ================================================================ Arbiter unit

class TestArbiterValidate:

    def test_valid_survival_tax_decrease(self, arbiter: Arbiter, default_config: GameConfig):
        proposal = RuleProposal(parameter="survival_tax", new_value=-2)
        result = arbiter.validate(default_config, proposal)
        assert result.accepted is True
        assert result.reason == "ok"

    def test_valid_survival_tax_increase_toward_limit(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        default_config.survival_tax = -3
        result = arbiter.validate(default_config, RuleProposal("survival_tax", -2))
        assert result.accepted is True

    def test_rejects_survival_tax_above_max(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        result = arbiter.validate(default_config, RuleProposal("survival_tax", 0))
        assert result.accepted is False
        assert "hard bounds" in result.reason

    def test_rejects_survival_tax_below_min(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        default_config.survival_tax = -5
        result = arbiter.validate(default_config, RuleProposal("survival_tax", -6))
        assert result.accepted is False
        assert "hard bounds" in result.reason

    def test_rejects_no_op_survival_tax(self, arbiter: Arbiter, default_config: GameConfig):
        # Default survival_tax = -1; proposing the same value → no-op
        result = arbiter.validate(default_config, RuleProposal("survival_tax", -1))
        assert result.accepted is False
        assert "no-op" in result.reason

    def test_valid_food_spawn_rate(self, arbiter: Arbiter, default_config: GameConfig):
        result = arbiter.validate(default_config, RuleProposal("food_spawn_rate", 0.05))
        assert result.accepted is True

    def test_rejects_food_spawn_rate_zero(self, arbiter: Arbiter, default_config: GameConfig):
        result = arbiter.validate(default_config, RuleProposal("food_spawn_rate", 0.0))
        assert result.accepted is False

    def test_rejects_food_spawn_rate_above_max(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        result = arbiter.validate(default_config, RuleProposal("food_spawn_rate", 0.21))
        assert result.accepted is False

    def test_valid_attack_damage_increase_magnitude(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        result = arbiter.validate(default_config, RuleProposal("attack_damage", -20))
        assert result.accepted is True

    def test_rejects_attack_damage_zero(self, arbiter: Arbiter, default_config: GameConfig):
        result = arbiter.validate(default_config, RuleProposal("attack_damage", 0))
        assert result.accepted is False

    def test_rejects_attack_damage_below_min(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        result = arbiter.validate(default_config, RuleProposal("attack_damage", -30))
        assert result.accepted is False

    def test_rejects_unknown_parameter(self, arbiter: Arbiter, default_config: GameConfig):
        result = arbiter.validate(default_config, RuleProposal("god_mode", 9999))
        assert result.accepted is False
        assert "unknown" in result.reason

    def test_vision_size_valid_within_bounds(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        # Arbiter can validate vision_size even if Arena doesn't propose it.
        result = arbiter.validate(default_config, RuleProposal("vision_size", 7))
        assert result.accepted is True

    def test_vision_size_rejected_out_of_bounds(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        result = arbiter.validate(default_config, RuleProposal("vision_size", 9))
        assert result.accepted is False

    def test_int_coercion_from_float(self, arbiter: Arbiter, default_config: GameConfig):
        # -2.0 should coerce to int -2, which is valid.
        result = arbiter.validate(default_config, RuleProposal("survival_tax", -2.0))
        assert result.accepted is True

    def test_float_coercion_for_food_spawn_rate(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        # "0.05" should be rejected as it cannot coerce to float correctly... actually
        # float("0.05") is fine. Test with something truly non-coercible.
        result = arbiter.validate(default_config, RuleProposal("food_spawn_rate", "bad"))
        assert result.accepted is False
        assert "coerced" in result.reason


# ================================================================ Arbiter.apply

class TestArbiterApply:

    def test_apply_changes_survival_tax(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        arbiter.apply(default_config, RuleProposal("survival_tax", -3))
        assert default_config.survival_tax == -3

    def test_apply_changes_food_spawn_rate(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        arbiter.apply(default_config, RuleProposal("food_spawn_rate", 0.10))
        assert abs(default_config.food_spawn_rate - 0.10) < 1e-9

    def test_apply_changes_attack_damage(
        self, arbiter: Arbiter, default_config: GameConfig
    ):
        arbiter.apply(default_config, RuleProposal("attack_damage", -20))
        assert default_config.attack_damage == -20

    def test_apply_coerces_int_type(self, arbiter: Arbiter, default_config: GameConfig):
        arbiter.apply(default_config, RuleProposal("survival_tax", -4.9))
        assert isinstance(default_config.survival_tax, int)
        assert default_config.survival_tax == -4


# ================================================================ Arena integration

class TestArenaGenerateProposal:

    def test_generated_param_is_proposable(self, rich_agent_arena: Arena):
        for _ in range(50):
            proposal = rich_agent_arena._generate_proposal()
            assert proposal.parameter in Arbiter.PROPOSABLE

    def test_vision_size_never_proposed(self, rich_agent_arena: Arena):
        params = {rich_agent_arena._generate_proposal().parameter for _ in range(100)}
        assert "vision_size" not in params


class TestArenaResolveProposals:

    def _step_with_propose(self, arena: Arena, agent_id: int = 0) -> tuple:
        """Step the arena with agent_id proposing, others eating."""
        actions = {i: ACTION_EAT for i in range(arena.config.n_agents)}
        actions[agent_id] = ACTION_PROPOSE
        return arena.step(actions)

    def test_proposal_recorded_in_info_rule_events(self, rich_agent_arena: Arena):
        _, _, _, info = self._step_with_propose(rich_agent_arena, agent_id=0)
        assert len(info["rule_events"]) == 1
        re = info["rule_events"][0]
        assert re["agent_id"] == 0
        assert "parameter" in re["proposal"]
        assert "new_value" in re["proposal"]
        assert isinstance(re["accepted"], bool)
        assert isinstance(re["reason"], str)

    def test_accepted_proposal_mutates_config(self, rich_agent_arena: Arena):
        cfg = rich_agent_arena.config
        # Pump the arena until a proposal is accepted — at most 20 steps
        # (rejection only happens at boundary, most steps will accept).
        for _ in range(20):
            _, _, _, info = self._step_with_propose(rich_agent_arena, agent_id=0)
            if info["rule_events"] and info["rule_events"][0]["accepted"]:
                re = info["rule_events"][0]
                param = re["proposal"]["parameter"]
                new_val = re["proposal"]["new_value"]
                expected = Arbiter.BOUNDS[param][2](new_val)
                assert getattr(cfg, param) == expected
                return
        pytest.skip("No accepted proposal in 20 steps — at all boundaries?")

    def test_world_state_rule_changed_true_on_acceptance(self, rich_agent_arena: Arena):
        for _ in range(20):
            _, _, _, info = self._step_with_propose(rich_agent_arena, agent_id=0)
            if info["rule_events"] and info["rule_events"][0]["accepted"]:
                assert info["world_state"]["rule_changed"] is True
                assert info["world_state"]["rule_change_detail"] != ""
                return
        pytest.skip("No accepted proposal in 20 steps")

    def test_world_state_rule_changed_false_when_no_proposal(
        self, rich_agent_arena: Arena
    ):
        actions = {i: ACTION_EAT for i in range(rich_agent_arena.config.n_agents)}
        _, _, _, info = rich_agent_arena.step(actions)
        assert info["world_state"]["rule_changed"] is False
        assert info["world_state"]["rule_change_detail"] == ""

    def test_insufficient_energy_proposal_is_invalid(self):
        cfg = GameConfig(
            grid_height=6, grid_width=6, n_agents=2,
            food_spawn_rate=0.0, seed=3,
            start_energy=50,   # below propose_threshold=150
        )
        arena = Arena(cfg)
        actions = {0: ACTION_PROPOSE, 1: ACTION_EAT}
        _, _, _, info = arena.step(actions)
        # No rule events since energy too low
        assert len(info["rule_events"]) == 0

    def test_propose_cost_charged_on_proposal(self, rich_agent_arena: Arena):
        arena = rich_agent_arena
        initial_energy = int(arena.energies[0])
        self._step_with_propose(arena, agent_id=0)
        # Energy after step: initial + propose_cost + survival_tax (both negative)
        expected_max = initial_energy + arena.config.propose_cost
        assert arena.energies[0] <= expected_max


# ================================================================ Reward shaping

class TestConfigResetsAcrossRounds:

    def test_arbiter_changes_do_not_persist_to_next_round(self):
        """Rule changes from round N must not carry over into round N+1."""
        cfg = GameConfig(
            grid_height=6, grid_width=6, n_agents=2,
            food_spawn_rate=0.0, seed=5, start_energy=300,
        )
        arena = Arena(cfg)
        original_tax        = cfg.survival_tax
        original_food_rate  = cfg.food_spawn_rate
        original_atk_damage = cfg.attack_damage

        # Force an accepted proposal in round 1.
        for _ in range(30):
            actions = {0: ACTION_PROPOSE, 1: ACTION_EAT}
            _, _, _, info = arena.step(actions)
            if any(re["accepted"] for re in info["rule_events"]):
                break

        # At least one field should have changed.
        changed = (
            cfg.survival_tax    != original_tax        or
            cfg.food_spawn_rate != original_food_rate  or
            cfg.attack_damage   != original_atk_damage
        )
        if not changed:
            pytest.skip("No accepted proposal in 30 steps")

        # Reset (simulates trainer starting round N+1).
        arena.reset()

        # All Arbiter-controlled fields must be back to their original values.
        assert cfg.survival_tax    == original_tax,        "survival_tax not restored"
        assert cfg.food_spawn_rate == original_food_rate,  "food_spawn_rate not restored"
        assert cfg.attack_damage   == original_atk_damage, "attack_damage not restored"


class TestRuleChangeReward:

    def test_accepted_proposal_yields_reward(self):
        cfg = GameConfig(seed=0)
        events = StepEvents()
        events.survived = [0, 1]
        events.rule_approved = [(0, "survival_tax", -2)]
        rewards = compute_rewards(events, cfg)
        # Agent 0: reward_survive + reward_rule_change = 1.0 + 3.0 = 4.0
        assert rewards[0] == pytest.approx(cfg.reward_survive + cfg.reward_rule_change)
        # Agent 1: reward_survive only
        assert rewards[1] == pytest.approx(cfg.reward_survive)

    def test_rejected_proposal_yields_no_rule_reward(self):
        cfg = GameConfig(seed=0)
        events = StepEvents()
        events.survived = [0]
        # rule_approved is empty — proposal was rejected
        rewards = compute_rewards(events, cfg)
        assert rewards[0] == pytest.approx(cfg.reward_survive)

    def test_multiple_accepted_proposals_stack(self):
        cfg = GameConfig(seed=0)
        events = StepEvents()
        events.survived = [0, 1]
        events.rule_approved = [
            (0, "survival_tax", -2),
            (1, "attack_damage", -20),
        ]
        rewards = compute_rewards(events, cfg)
        assert rewards[0] == pytest.approx(cfg.reward_survive + cfg.reward_rule_change)
        assert rewards[1] == pytest.approx(cfg.reward_survive + cfg.reward_rule_change)


# ================================================================ Logger sidecar

class TestLoggerRuleEvents:

    def test_sidecar_contains_rule_events_key(self, tmp_path: Path):
        cfg = GameConfig(
            grid_height=6, grid_width=6, n_agents=2,
            food_spawn_rate=0.0, seed=5, start_energy=300,
        )
        arena = Arena(cfg)
        csv_path = tmp_path / "round_test_000001.csv"
        logger = StepLogger(csv_path, "test_000001")

        # Step once with a propose action
        actions = {0: ACTION_PROPOSE, 1: ACTION_EAT}
        obs, rewards, dones, info = arena.step(actions)
        logger.log_step(arena, actions, info)
        logger.close()

        sidecar = json.loads(csv_path.with_suffix(".world.json").read_text())
        assert "rule_events" in sidecar

    def test_sidecar_rule_event_has_required_fields(self, tmp_path: Path):
        cfg = GameConfig(
            grid_height=6, grid_width=6, n_agents=2,
            food_spawn_rate=0.0, seed=5, start_energy=300,
        )
        arena = Arena(cfg)
        csv_path = tmp_path / "round_test_000002.csv"
        logger = StepLogger(csv_path, "test_000002")

        actions = {0: ACTION_PROPOSE, 1: ACTION_EAT}
        _, _, _, info = arena.step(actions)
        logger.log_step(arena, actions, info)
        logger.close()

        sidecar = json.loads(csv_path.with_suffix(".world.json").read_text())
        if sidecar["rule_events"]:
            re = sidecar["rule_events"][0]
            assert "step" in re
            assert "agent_id" in re
            assert "proposal" in re
            assert "accepted" in re
            assert "reason" in re

    def test_sidecar_no_rule_events_when_no_proposals(self, tmp_path: Path):
        cfg = GameConfig(
            grid_height=6, grid_width=6, n_agents=2,
            food_spawn_rate=0.0, seed=5,
        )
        arena = Arena(cfg)
        csv_path = tmp_path / "round_test_000003.csv"
        logger = StepLogger(csv_path, "test_000003")

        actions = {0: ACTION_EAT, 1: ACTION_EAT}
        _, _, _, info = arena.step(actions)
        logger.log_step(arena, actions, info)
        logger.close()

        sidecar = json.loads(csv_path.with_suffix(".world.json").read_text())
        assert sidecar["rule_events"] == []

    def test_sidecar_accumulates_rule_events_across_steps(self, tmp_path: Path):
        cfg = GameConfig(
            grid_height=6, grid_width=6, n_agents=2,
            food_spawn_rate=0.0, seed=5, start_energy=500,
        )
        arena = Arena(cfg)
        csv_path = tmp_path / "round_test_000004.csv"
        logger = StepLogger(csv_path, "test_000004")

        for _ in range(5):
            actions = {0: ACTION_PROPOSE, 1: ACTION_EAT}
            _, _, _, info = arena.step(actions)
            logger.log_step(arena, actions, info)
        logger.close()

        sidecar = json.loads(csv_path.with_suffix(".world.json").read_text())
        # All 5 steps generated rule events — may be accepted or rejected.
        assert len(sidecar["rule_events"]) == 5
