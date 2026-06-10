"""Round-log writer for DQN-Arena.

One CSV file per round with 19 columns (one row per agent per step):

    round_id, step, agent_id,
    energy, pos_x, pos_y, action, reward, is_alive,
    agents_alive, food_count,
    survival_tax, food_spawn_rate, attack_damage, vision_range,
    rule_changed, rule_change_detail,
    attack_target, received_attack_from

``attack_target`` is the comma-separated IDs of agents the row's agent hit
this step (empty string when the agent did not attack or missed entirely).
``received_attack_from`` is the comma-separated IDs of agents that hit the
row's agent this step (empty string when not hit).

Both columns are empty strings in most rows; parse with
``str.split(",")`` when non-empty.

A companion ``<stem>.world.json`` sidecar is written alongside the CSV on
:meth:`StepLogger.close`. It stores the static wall grid once and the food
grid for every step, enabling the dashboard to render food locations without
bloating the per-agent CSV rows.

Sidecar schema::

    {
      "round_id": "20260530_121357_000001",
      "grid_height": 10,
      "grid_width": 10,
      "walls": [0, 0, 1, ...],        // flat row-major int8, static
      "steps": [
        {"step": 1, "food": [0, 1, ...]},  // flat row-major int8 per step
        ...
      ]
    }
"""
from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path
from typing import IO, Any

from environment.arena import (
    Arena,
    ACTION_EAT, ACTION_ATTACK, ACTION_PROPOSE,
    _MOVE_DELTAS,
)
from environment.config import GameConfig


_COLUMNS = [
    "round_id", "step", "agent_id",
    "energy", "pos_x", "pos_y", "action", "reward", "is_alive",
    "agents_alive", "food_count",
    "survival_tax", "food_spawn_rate", "attack_damage", "vision_range",
    "rule_changed", "rule_change_detail",
    "attack_target", "received_attack_from",
]


def _action_energy(action: int, config: GameConfig) -> float:
    """Return the energy change a given action causes on the acting agent."""
    if action in _MOVE_DELTAS:
        return float(config.move_cost)
    if action == ACTION_EAT:
        return float(config.eat_reward)
    if action == ACTION_ATTACK:
        return float(config.attack_cost)
    if action == ACTION_PROPOSE:
        return float(config.propose_cost)
    return 0.0


class StepLogger:
    """Append-only CSV writer — one row per agent per step, single file per round."""

    def __init__(
        self,
        path: str | Path,
        round_id: str,
        training_params: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._round_id = round_id
        self._training_params = training_params
        self._file: IO[str] = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(_COLUMNS)
        self._closed = False
        # Sidecar buffers — populated on first log_step call.
        self._grid_height: int | None = None
        self._grid_width: int | None = None
        self._game_config_dict: dict[str, Any] | None = None
        self._world_steps: list[dict[str, Any]] = []
        self._rule_events: list[dict[str, Any]] = []

    def log_step(
        self,
        arena: Arena,
        actions: dict[int, int],
        info: dict[str, Any] | None = None,
    ) -> None:
        """Write one CSV row per agent for the current step.

        ``info`` is the dict returned by :meth:`Arena.step`. Attack columns
        are populated from ``info["attacks"]`` when present.
        The ``reward`` column records the energy impact of the agent's action
        (a config constant — e.g. eat_reward, move_cost, attack_cost).
        """
        if self._closed:
            raise RuntimeError("StepLogger is already closed.")
        step = arena.step_count

        # Capture grid dimensions and full game config on first call.
        if self._grid_height is None:
            self._grid_height = arena.config.grid_height
            self._grid_width = arena.config.grid_width
            self._game_config_dict = dataclasses.asdict(arena.config)

        # Buffer per-step food grid (flat row-major 0/1 ints).
        self._world_steps.append({"step": step, "food": arena.food.flatten().tolist()})

        # Collect Phase 4 rule events (proposal + Arbiter verdict) for the sidecar.
        for re in (info or {}).get("rule_events", []):
            self._rule_events.append({
                "step": step,
                "agent_id": re["agent_id"],
                "proposal": re["proposal"],
                "accepted": re["accepted"],
                "reason": re["reason"],
            })

        world_state = (info or {}).get("world_state") or {}
        agents_alive = int(world_state.get("agents_alive", arena.alive.sum()))
        food_count = int(world_state.get("food_count", arena.food.sum()))
        survival_tax = world_state.get("survival_tax", arena.config.survival_tax)
        food_spawn_rate = world_state.get("food_spawn_rate", arena.config.food_spawn_rate)
        attack_damage = world_state.get("attack_damage", arena.config.attack_damage)
        vision_range = world_state.get("vision_range", arena.config.vision_size)
        rule_changed = 1 if world_state.get("rule_changed") else 0
        rule_change_detail = world_state.get("rule_change_detail", "") or ""

        # Build per-agent attack columns from info["attacks"].
        # attack_map[attacker_id] = [victim_id, ...] (only agents actually hit)
        # victim_map[victim_id]   = [attacker_id, ...]
        attack_map: dict[int, list[int]] = {}
        victim_map: dict[int, list[int]] = {}
        for atk in (info or {}).get("attacks", []):
            attacker = int(atk["attacker"])
            hit_ids = [int(h["id"]) for h in atk.get("hits", [])]
            if hit_ids:
                attack_map[attacker] = hit_ids
            for victim_id in hit_ids:
                victim_map.setdefault(victim_id, []).append(attacker)

        for agent_id in range(arena.config.n_agents):
            if arena.alive[agent_id]:
                pos_y = int(arena.positions[agent_id, 0])
                pos_x = int(arena.positions[agent_id, 1])
            else:
                pos_y, pos_x = -1, -1

            self._writer.writerow([
                self._round_id,
                step,
                agent_id,
                int(arena.energies[agent_id]),
                pos_x,
                pos_y,
                actions.get(agent_id, ""),
                f"{_action_energy(actions.get(agent_id, -1), arena.config):.4f}",
                int(arena.alive[agent_id]),
                agents_alive,
                food_count,
                survival_tax,
                f"{food_spawn_rate:.6f}",
                attack_damage,
                vision_range,
                rule_changed,
                rule_change_detail,
                ",".join(str(v) for v in attack_map.get(agent_id, [])),
                ",".join(str(a) for a in victim_map.get(agent_id, [])),
            ])

    def close(self) -> None:
        if self._closed:
            return
        self._file.close()
        if self._grid_height is not None:
            sidecar: dict[str, Any] = {
                "round_id": self._round_id,
                "grid_height": self._grid_height,
                "grid_width": self._grid_width,
                "game_config": self._game_config_dict,
                "training_config": self._training_params,
                "steps": self._world_steps,
                "rule_events": self._rule_events,
            }
            sidecar_path = self.path.with_suffix(".world.json")
            sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
        self._closed = True

    def __enter__(self) -> "StepLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
