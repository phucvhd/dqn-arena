"""Per-step events emitted by :class:`environment.arena.Arena`.

Decouples *what happened* (mechanics) from *how much the agent should care*
(reward shaping in :mod:`training.reward`). Each agent appears in at most one
"action-outcome" list per step (``ate``, ``attack_missed``, ``rule_proposed``,
``invalid_action``); the survival/death/kill lists overlay on top.

Phase 4 plans to add ``rule_approved`` once the Arbiter validates proposals;
``rule_proposed`` is kept event-only (no reward) until then to mirror Phase 1
behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass, field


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
