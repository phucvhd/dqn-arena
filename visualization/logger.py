"""CSV step logger for Gu-Arena.

One row per agent per step: ``[step, agent_id, action, energy, y, x, reward,
alive]``. Files are vanilla CSV — pandas-loadable for the Phase 6 analysis
pipeline. Dead agents are still logged each tick (position ``(-1, -1)``,
``alive=0``) so survival curves can be reconstructed without inference.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import IO

from environment.arena import Arena


_COLUMNS = ["step", "agent_id", "action", "energy", "y", "x", "reward", "alive"]


class StepLogger:
    """Append-only CSV writer; safe as a context manager."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: IO[str] = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(_COLUMNS)
        self._closed = False

    def log_step(
        self,
        arena: Arena,
        actions: dict[int, int],
        rewards: dict[int, float],
    ) -> None:
        """Emit one row per agent for the just-completed step."""
        if self._closed:
            raise RuntimeError("StepLogger is already closed.")
        step = arena.step_count
        for agent_id in range(arena.config.n_agents):
            if arena.alive[agent_id]:
                y = int(arena.positions[agent_id, 0])
                x = int(arena.positions[agent_id, 1])
            else:
                y, x = -1, -1
            self._writer.writerow([
                step,
                agent_id,
                actions.get(agent_id, ""),
                int(arena.energies[agent_id]),
                y,
                x,
                f"{rewards.get(agent_id, 0.0):.4f}",
                int(arena.alive[agent_id]),
            ])

    def close(self) -> None:
        if not self._closed:
            self._file.close()
            self._closed = True

    def __enter__(self) -> "StepLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
