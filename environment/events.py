"""Per-step events emitted by :class:`environment.arena.Arena`.

Decouples *what happened* (mechanics) from *how much the agent should care*
(reward shaping in :mod:`training.reward`). Each agent appears in at most one
"action-outcome" list per step (``ate``, ``attack_missed``, ``rule_proposed``,
``invalid_action``); the survival/death/kill lists overlay on top.

Phase 4 adds ``rule_approved`` (for reward shaping) and ``rule_outcomes`` (full
proposal records for the sidecar logger) once the Arbiter validates proposals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AttackHit:
    """One victim of one attack action, captured at attack-resolution time
    so the dashboard can draw the attack vector at the correct positions
    even after subsequent move/eat phases shift everyone around."""
    victim_id: int
    victim_y: int
    victim_x: int
    killed: bool


@dataclass
class AttackOutcome:
    """Everything that happened during one agent's ATTACK action this step."""
    attacker_id: int
    attacker_y: int
    attacker_x: int
    hits: list[AttackHit] = field(default_factory=list)


@dataclass
class RuleOutcome:
    """Full record of one rule proposal and its Arbiter verdict.

    Stored in :attr:`StepEvents.rule_outcomes` so the sidecar logger can write
    the complete ``rule_events`` array in the ``.world.json`` file.
    """

    agent_id: int
    parameter: str
    new_value: Any
    accepted: bool
    reason: str


@dataclass
class StepEvents:
    """Events produced during a single :meth:`Arena.step` call."""

    # Action outcomes (mutually exclusive per agent).
    ate: list[int] = field(default_factory=list)
    attack_missed: list[int] = field(default_factory=list)
    rule_proposed: list[int] = field(default_factory=list)
    invalid_action: list[int] = field(default_factory=list)

    # Per-attack detail. One entry per attacker that committed ATTACK this
    # step, regardless of whether they hit anyone. `attack_missed` and
    # `kills` remain populated alongside for reward-shaping compatibility.
    attacks: list[AttackOutcome] = field(default_factory=list)

    # Outcome events (overlay on action outcomes).
    survived: list[int] = field(default_factory=list)
    died: list[int] = field(default_factory=list)
    kills: list[tuple[int, int]] = field(default_factory=list)  # (killer_id, victim_id)

    # Phase 4: accepted proposals (agent_id, parameter, new_value) — used by
    # reward.py to give reward_rule_change.  rule_outcomes holds the full
    # record (including rejections) for the sidecar logger.
    rule_approved: list[tuple[int, str, Any]] = field(default_factory=list)
    rule_outcomes: list[RuleOutcome] = field(default_factory=list)
