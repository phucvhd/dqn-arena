"""Tests for the reward shaping function."""
from __future__ import annotations

from environment.config import GameConfig
from environment.events import StepEvents
from training.reward import compute_rewards


def test_only_survived_agents_get_survive_reward():
    cfg = GameConfig()
    events = StepEvents(survived=[0, 1], died=[2])
    r = compute_rewards(events, cfg)
    assert r[0] == cfg.reward_survive
    assert r[1] == cfg.reward_survive
    assert r[2] == cfg.reward_die  # died doesn't get survive on top


def test_kill_credits_only_the_killer():
    cfg = GameConfig()
    events = StepEvents(survived=[0], died=[1], kills=[(0, 1)])
    r = compute_rewards(events, cfg)
    assert r[0] == cfg.reward_survive + cfg.reward_kill
    assert r[1] == cfg.reward_die


def test_attack_miss_adds_negative_shaping():
    cfg = GameConfig()
    events = StepEvents(survived=[0], attack_missed=[0])
    r = compute_rewards(events, cfg)
    assert r[0] == cfg.reward_survive + cfg.reward_attack_miss


def test_invalid_action_stacks_with_other_signals():
    cfg = GameConfig()
    events = StepEvents(survived=[0], ate=[0], invalid_action=[0])
    # An agent that ate AND had an invalid action (impossible in practice, but
    # the formula must be additive).
    r = compute_rewards(events, cfg)
    assert r[0] == cfg.reward_survive + cfg.reward_eat + cfg.reward_invalid


def test_rule_proposed_does_not_pay_reward_in_phase_2():
    """Until Phase 4 wires the Arbiter, a proposal that meets the threshold
    is logged but does not carry reward_rule_change."""
    cfg = GameConfig()
    events = StepEvents(survived=[0], rule_proposed=[0])
    r = compute_rewards(events, cfg)
    assert r[0] == cfg.reward_survive  # no reward_rule_change yet


def test_empty_events_returns_empty_dict():
    cfg = GameConfig()
    assert compute_rewards(StepEvents(), cfg) == {}
