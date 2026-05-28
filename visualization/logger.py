"""Round-log writer for Gu-Arena.

Two files per round, sharing a base path:

* ``round_<...>.csv`` — one row per agent per step with 17 columns:
  ``[round_id, step, agent_id, energy, pos_x, pos_y, action, reward,
  is_alive, agents_alive, food_count, survival_tax, food_spawn_rate,
  attack_damage, vision_range, rule_changed, rule_change_detail]``. Column
  layout matches the proposal submitted with the project, except
  ``round_id`` (we never call rounds "episodes" in this codebase). The four
  config columns let Phase 5/6 analysers trace how Arbiter rule changes
  correlate with behavioural shifts without cross-referencing the sidecar.
* ``round_<...>.world.json`` — everything that doesn't fit the per-agent
  row shape: the GameConfig snapshot, static wall layout, food cells per
  step, and rule-proposal events. Lets the dashboard reconstruct the
  full grid state per step instead of just agent positions.

The JSON sidecar is opt-in via ``write_world=True`` (default). Tests that
exercise only the CSV path can pass ``write_world=False`` to skip it.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import IO, Any

import numpy as np

from environment.arena import Arena


_COLUMNS = [
    "round_id", "step", "agent_id",
    "energy", "pos_x", "pos_y", "action", "reward", "is_alive",
    "agents_alive", "food_count",
    "survival_tax", "food_spawn_rate", "attack_damage", "vision_range",
    "rule_changed", "rule_change_detail",
]
_WORLD_SCHEMA_VERSION = 1


class StepLogger:
    """Append-only CSV writer with an optional ``.world.json`` sidecar.

    Use as a context manager so both files are closed and flushed even if
    a round bails early. The world sidecar captures walls **once** on the
    first ``log_step`` call (they're static), food positions on every
    call, and rule-proposal events whenever the caller passes them in
    via the ``info`` argument.
    """

    def __init__(
        self,
        path: str | Path,
        round_id: str,
        *,
        write_world: bool = True,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._round_id = round_id
        self._file: IO[str] = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(_COLUMNS)
        self._closed = False

        self._write_world = write_world
        self.world_path: Path | None = (
            self.path.with_suffix(".world.json") if write_world else None
        )
        self._world: dict[str, Any] = {
            "schema_version": _WORLD_SCHEMA_VERSION,
            "config": None,
            "walls": None,
            "food_by_step": {},
            "rule_events": [],
            "attack_events": [],
        }
        self._world_initialised = False

    def log_step(
        self,
        arena: Arena,
        actions: dict[int, int],
        rewards: dict[int, float],
        info: dict[str, Any] | None = None,
    ) -> None:
        """Write one CSV row per agent and (optionally) snapshot the world.

        ``info`` is the same dict returned by :meth:`Arena.step`. When the
        sidecar is enabled, rule proposals + per-step food state are
        recorded from this dict and the arena's current grids.
        """
        if self._closed:
            raise RuntimeError("StepLogger is already closed.")
        step = arena.step_count

        # Prefer the snapshot the Arena hands us (info["world_state"]); fall
        # back to reading the arena directly for callers that don't pass info
        # (e.g. test fixtures that step manually).
        world_state = (info or {}).get("world_state") or {}
        agents_alive = int(world_state.get("agents_alive", arena.alive.sum()))
        food_count = int(world_state.get("food_count", arena.food.sum()))
        survival_tax = world_state.get("survival_tax", arena.config.survival_tax)
        food_spawn_rate = world_state.get("food_spawn_rate", arena.config.food_spawn_rate)
        attack_damage = world_state.get("attack_damage", arena.config.attack_damage)
        vision_range = world_state.get("vision_range", arena.config.vision_size)
        rule_changed = 1 if world_state.get("rule_changed") else 0
        rule_change_detail = world_state.get("rule_change_detail", "") or ""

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
                f"{rewards.get(agent_id, 0.0):.4f}",
                int(arena.alive[agent_id]),
                agents_alive,
                food_count,
                survival_tax,
                f"{food_spawn_rate:.6f}",
                attack_damage,
                vision_range,
                rule_changed,
                rule_change_detail,
            ])

        if self._write_world:
            if not self._world_initialised:
                self._capture_world_static(arena)
            self._snapshot_world(arena, step, info)

    def close(self) -> None:
        if self._closed:
            return
        self._file.close()
        if self._write_world and self._world_initialised and self.world_path is not None:
            with self.world_path.open("w", encoding="utf-8") as handle:
                json.dump(self._world, handle, separators=(",", ":"))
        self._closed = True

    def __enter__(self) -> "StepLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ---------------------------------------------------------- internals
    def _capture_world_static(self, arena: Arena) -> None:
        cfg = arena.config
        self._world["config"] = {
            "grid_height": cfg.grid_height,
            "grid_width": cfg.grid_width,
            "n_agents": cfg.n_agents,
            "seed": cfg.seed,
            "start_energy": cfg.start_energy,
            "vision_size": cfg.vision_size,
            "max_steps": cfg.max_steps,
            "food_spawn_rate": cfg.food_spawn_rate,
            "propose_threshold": cfg.propose_threshold,
        }
        wall_ys, wall_xs = np.where(arena.walls == 1)
        self._world["walls"] = [[int(y), int(x)] for y, x in zip(wall_ys, wall_xs)]
        self._world_initialised = True

    def _snapshot_world(
        self,
        arena: Arena,
        step: int,
        info: dict[str, Any] | None,
    ) -> None:
        food_ys, food_xs = np.where(arena.food == 1)
        self._world["food_by_step"][str(step)] = [
            [int(y), int(x)] for y, x in zip(food_ys, food_xs)
        ]
        if info is None:
            return
        for agent_id in info.get("rule_proposals", []) or []:
            event = {
                "step": step,
                "agent_id": int(agent_id),
                # Phase 4 will populate these once the Arbiter ships:
                #   "proposal" = {"survival_tax": -3} etc.
                #   "accepted" = True/False, "reason" = arbiter verdict.
                "proposal": None,
                "accepted": None,
                "reason": None,
            }
            self._world["rule_events"].append(event)
        for atk in info.get("attacks", []) or []:
            self._world["attack_events"].append({"step": step, **atk})
