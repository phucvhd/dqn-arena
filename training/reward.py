"""Reward shaping for DQN-Arena.

Single source of truth for the master-prompt shaping matrix
(``GU_ARENA_MASTER_PROMPT.md`` §4.3). Arena emits :class:`StepEvents` and
calls :func:`compute_rewards` to convert events into a per-agent reward dict.
The Phase 3 trainer reuses the same function so any future tweak to shaping
propagates everywhere at once.

Phase 4 wires ``rule_approved`` — each proposer whose proposal was accepted
by the Arbiter receives ``config.reward_rule_change`` (+3.0).  Rejected
proposals carry no reward.
"""
from __future__ import annotations

from environment.config import GameConfig
from environment.events import StepEvents


def compute_rewards(events: StepEvents, config: GameConfig) -> dict[int, float]:
    """Apply the shaping matrix to a single step's events.

    The returned dict contains every agent that participated in this step
    (anyone in ``survived`` or ``died``). Other ids are omitted so trainers
    don't accidentally credit ghosts.
    """
    rewards: dict[int, float] = {}

    def bump(agent_id: int, delta: float) -> None:
        rewards[agent_id] = rewards.get(agent_id, 0.0) + delta

    for agent_id in events.survived:
        bump(agent_id, config.reward_survive)

    for agent_id in events.ate:
        bump(agent_id, config.reward_eat)

    for agent_id in events.attack_missed:
        bump(agent_id, config.reward_attack_miss)

    for killer, _victim in events.kills:
        bump(killer, config.reward_kill)

    for agent_id in events.invalid_action:
        bump(agent_id, config.reward_invalid)

    for agent_id in events.died:
        bump(agent_id, config.reward_die)

    for agent_id, _param, _new_val in events.rule_approved:
        bump(agent_id, config.reward_rule_change)

    return rewards
