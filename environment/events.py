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
class StepEvents:
    """Events produced during a single :meth:`Arena.step` call."""

    # Action outcomes (mutually exclusive per agent).
    ate: list[int] = field(default_factory=list)
    attack_missed: list[int] = field(default_factory=list)
    rule_proposed: list[int] = field(default_factory=list)
    invalid_action: list[int] = field(default_factory=list)

    # Outcome events (overlay on action outcomes).
    survived: list[int] = field(default_factory=list)
    died: list[int] = field(default_factory=list)
    kills: list[tuple[int, int]] = field(default_factory=list)  # (killer_id, victim_id)
