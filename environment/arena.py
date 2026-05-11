"""Arena — the Gu-Arena grid world.

Coordinate convention: ``(row, col) == (y, x)``. Grids are numpy ``int8`` to
keep memory cheap for the eventual 50k-step replay buffer that Phase 3 stands
up. Per-agent state (position, energy, alive flag) lives in parallel numpy
arrays indexed by ``agent_id``.

The :meth:`Arena.step` method returns a 4-tuple ``(observations, rewards,
dones, info)`` — the Gym-like contract that the DQN trainer (Phase 3) expects.
Action priority inside one step is ``Attack -> Eat -> Move -> Propose``;
Phase 2 layers richer conflict resolution on top, and Phase 4 wires the
Propose action to the Arbiter.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from environment.config import GameConfig


# Action ids ----------------------------------------------------------------
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_EAT = 4
ACTION_ATTACK = 5
ACTION_PROPOSE = 6
N_ACTIONS = 7

# (dy, dx) per movement action.
_MOVE_DELTAS: dict[int, tuple[int, int]] = {
    ACTION_UP:    (-1,  0),
    ACTION_DOWN:  ( 1,  0),
    ACTION_LEFT:  ( 0, -1),
    ACTION_RIGHT: ( 0,  1),
}

# Observation channel indices.
CH_FOOD = 0
CH_ENEMY = 1
CH_WALL = 2
N_CHANNELS = 3

# Global vector length appended after the flattened spatial stack.
GLOBAL_VEC_LEN = 5


def observation_size(config: GameConfig) -> int:
    """Length of the flattened observation vector for a given config.

    Useful for sizing the DQN input layer in Phase 3 without instantiating
    the Arena.
    """
    v = config.vision_size
    return config.frame_stack * N_CHANNELS * v * v + GLOBAL_VEC_LEN


class Arena:
    """Grid-world MARL environment with a Gym-like step interface."""

    def __init__(self, config: GameConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        # Allocated by reset().
        self.walls: np.ndarray = np.zeros((config.grid_height, config.grid_width), dtype=np.int8)
        self.food: np.ndarray = np.zeros((config.grid_height, config.grid_width), dtype=np.int8)
        self.positions: np.ndarray = np.zeros((config.n_agents, 2), dtype=np.int16)
        self.energies: np.ndarray = np.zeros(config.n_agents, dtype=np.int32)
        self.alive: np.ndarray = np.zeros(config.n_agents, dtype=bool)
        self._frame_history: dict[int, list[np.ndarray]] = {}
        self.step_count: int = 0

        self.reset()

    # ---------------------------------------------------------------- lifecycle
    def reset(self) -> dict[int, np.ndarray]:
        """Reinitialise grid, walls, food, agents. Return per-agent observations."""
        cfg = self.config
        h, w = cfg.grid_height, cfg.grid_width

        # Walls: random scatter; cells with walls cannot host agents or food.
        n_walls = int(h * w * cfg.wall_density)
        self.walls = np.zeros((h, w), dtype=np.int8)
        if n_walls > 0:
            wall_cells = self.rng.choice(h * w, size=n_walls, replace=False)
            self.walls.flat[wall_cells] = 1

        self.food = np.zeros((h, w), dtype=np.int8)

        empty_cells = np.argwhere(self.walls == 0)
        if len(empty_cells) < cfg.n_agents:
            raise ValueError(
                f"Grid {h}x{w} with wall_density={cfg.wall_density} cannot fit "
                f"{cfg.n_agents} agents."
            )
        chosen = self.rng.choice(len(empty_cells), size=cfg.n_agents, replace=False)
        self.positions = empty_cells[chosen].astype(np.int16)
        self.energies = np.full(cfg.n_agents, cfg.start_energy, dtype=np.int32)
        self.alive = np.ones(cfg.n_agents, dtype=bool)

        self._frame_history = {i: [] for i in range(cfg.n_agents)}
        self.step_count = 0

        return self._all_observations()

    # -------------------------------------------------------- world primitives
    def spawn_food(self) -> None:
        """Stochastically spawn food on empty, agent-free cells."""
        cfg = self.config
        agent_mask = np.zeros_like(self.walls, dtype=bool)
        for i in range(cfg.n_agents):
            if self.alive[i]:
                y, x = self.positions[i]
                agent_mask[y, x] = True

        eligible = (self.walls == 0) & (self.food == 0) & (~agent_mask)
        candidates = np.argwhere(eligible)
        if len(candidates) == 0:
            return

        rolls = self.rng.random(len(candidates))
        chosen = candidates[rolls < cfg.food_spawn_rate]
        if len(chosen) > cfg.max_food_per_step:
            idx = self.rng.choice(len(chosen), size=cfg.max_food_per_step, replace=False)
            chosen = chosen[idx]
        for y, x in chosen:
            self.food[y, x] = 1

    def apply_tax(self) -> None:
        """Deduct the survival tax from every alive agent."""
        self.energies[self.alive] += self.config.survival_tax

    def check_elimination(self) -> list[int]:
        """Mark agents at or below the energy floor as dead.

        Returns the ids that died as a result of this call so the caller can
        attribute the death-reward and book-keep kill credits.
        """
        cfg = self.config
        died: list[int] = []
        for i in range(cfg.n_agents):
            if self.alive[i] and self.energies[i] <= cfg.energy_floor:
                self.alive[i] = False
                self.positions[i] = (-1, -1)
                died.append(i)
        return died

    def is_done(self) -> bool:
        """Episode terminates when at most one agent survives or max_steps hit."""
        return int(self.alive.sum()) <= 1 or self.step_count >= self.config.max_steps

    # ----------------------------------------------------------- observation
    def get_observation(self, agent_id: int) -> np.ndarray:
        """Return the flattened observation vector for ``agent_id``.

        Layout: ``(frame_stack * N_CHANNELS * V * V) + GLOBAL_VEC_LEN``. Cells
        beyond the grid edge are reported as walls so the agent treats the
        boundary as impassable. Dead agents get a zero vector with the same
        shape so collate logic downstream stays simple.
        """
        cfg = self.config
        v = cfg.vision_size
        half = v // 2

        if not self.alive[agent_id]:
            return np.zeros(observation_size(cfg), dtype=np.float32)

        y, x = int(self.positions[agent_id, 0]), int(self.positions[agent_id, 1])

        food_layer = np.zeros((v, v), dtype=np.float32)
        enemy_layer = np.zeros((v, v), dtype=np.float32)
        # Off-map cells read as walls -> default the layer to ones.
        wall_layer = np.ones((v, v), dtype=np.float32)

        h, w = cfg.grid_height, cfg.grid_width
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                gy, gx = y + dy, x + dx
                ly, lx = dy + half, dx + half
                if 0 <= gy < h and 0 <= gx < w:
                    wall_layer[ly, lx] = float(self.walls[gy, gx])
                    food_layer[ly, lx] = float(self.food[gy, gx])

        for j in range(cfg.n_agents):
            if j == agent_id or not self.alive[j]:
                continue
            ey, ex = int(self.positions[j, 0]), int(self.positions[j, 1])
            dy, dx = ey - y, ex - x
            if -half <= dy <= half and -half <= dx <= half:
                enemy_layer[dy + half, dx + half] = 1.0

        frame = np.stack([food_layer, enemy_layer, wall_layer], axis=0)  # (3, V, V)

        history = self._frame_history[agent_id]
        history.append(frame)
        if len(history) > cfg.frame_stack:
            history.pop(0)
        padded = list(history)
        while len(padded) < cfg.frame_stack:
            # Replay the oldest frame to fill the stack at episode start.
            padded.insert(0, padded[0])
        spatial = np.stack(padded, axis=0)  # (frame_stack, 3, V, V)

        global_vec = np.array([
            self.energies[agent_id] / max(1, cfg.start_energy),
            y / max(1, h - 1),
            x / max(1, w - 1),
            int(self.alive.sum()) / max(1, cfg.n_agents),
            self.step_count / max(1, cfg.max_steps),
        ], dtype=np.float32)

        return np.concatenate([spatial.flatten().astype(np.float32), global_vec])

    def _all_observations(self) -> dict[int, np.ndarray]:
        return {
            i: self.get_observation(i)
            for i in range(self.config.n_agents)
            if self.alive[i]
        }

    # -------------------------------------------------------------------- step
    def step(
        self, actions: dict[int, int]
    ) -> tuple[dict[int, np.ndarray], dict[int, float], dict[int, bool], dict[str, Any]]:
        """Advance the simulation by one tick.

        Resolution order: Attack -> Eat -> Move -> Propose, then survival tax,
        food spawn, survival reward, and elimination. The order matters: by
        running attacks first an agent that gets killed cannot also eat or
        move on the same tick. Phase 2 will refine conflict resolution
        (simultaneous moves onto the same cell, etc.); Phase 1 keeps it simple
        by processing in ``agent_id`` order and rejecting blocked moves.
        """
        cfg = self.config
        rewards: dict[int, float] = {
            i: 0.0 for i in range(cfg.n_agents) if self.alive[i]
        }
        info: dict[str, Any] = {
            "kills": [],
            "deaths": [],
            "rule_proposals": [],
        }

        # ---- 1) Attacks --------------------------------------------------
        for agent_id, action in actions.items():
            if not self.alive[agent_id] or action != ACTION_ATTACK:
                continue
            self.energies[agent_id] += cfg.attack_cost
            ay, ax = int(self.positions[agent_id, 0]), int(self.positions[agent_id, 1])
            hit_any = False
            for j in range(cfg.n_agents):
                if j == agent_id or not self.alive[j]:
                    continue
                jy, jx = int(self.positions[j, 0]), int(self.positions[j, 1])
                # 8-neighbourhood: Chebyshev distance of 1.
                if max(abs(jy - ay), abs(jx - ax)) == 1:
                    self.energies[j] += cfg.attack_damage
                    hit_any = True
                    if self.energies[j] <= cfg.energy_floor:
                        self.energies[agent_id] += cfg.kill_bonus
                        rewards[agent_id] = rewards.get(agent_id, 0.0) + cfg.reward_kill
                        info["kills"].append((agent_id, j))
            if not hit_any:
                rewards[agent_id] = rewards.get(agent_id, 0.0) + cfg.reward_attack_miss

        # ---- 2) Eats -----------------------------------------------------
        for agent_id, action in actions.items():
            if not self.alive[agent_id] or action != ACTION_EAT:
                continue
            ay, ax = int(self.positions[agent_id, 0]), int(self.positions[agent_id, 1])
            if self.food[ay, ax] == 1:
                self.food[ay, ax] = 0
                self.energies[agent_id] += cfg.eat_reward
                rewards[agent_id] = rewards.get(agent_id, 0.0) + cfg.reward_eat
            else:
                rewards[agent_id] = rewards.get(agent_id, 0.0) + cfg.reward_invalid

        # ---- 3) Moves ----------------------------------------------------
        for agent_id, action in actions.items():
            if not self.alive[agent_id] or action not in _MOVE_DELTAS:
                continue
            ay, ax = int(self.positions[agent_id, 0]), int(self.positions[agent_id, 1])
            dy, dx = _MOVE_DELTAS[action]
            ny, nx = ay + dy, ax + dx
            if not (0 <= ny < cfg.grid_height and 0 <= nx < cfg.grid_width):
                rewards[agent_id] = rewards.get(agent_id, 0.0) + cfg.reward_invalid
                continue
            if self.walls[ny, nx] == 1:
                rewards[agent_id] = rewards.get(agent_id, 0.0) + cfg.reward_invalid
                continue
            blocked = False
            for j in range(cfg.n_agents):
                if j == agent_id or not self.alive[j]:
                    continue
                if self.positions[j, 0] == ny and self.positions[j, 1] == nx:
                    blocked = True
                    break
            if blocked:
                rewards[agent_id] = rewards.get(agent_id, 0.0) + cfg.reward_invalid
                continue
            self.positions[agent_id] = (ny, nx)
            self.energies[agent_id] += cfg.move_cost

        # ---- 4) Propose Rule --------------------------------------------
        # Phase 4 routes the proposal through environment.arbiter; for now we
        # just log intent and charge the cost when the threshold is met.
        for agent_id, action in actions.items():
            if not self.alive[agent_id] or action != ACTION_PROPOSE:
                continue
            if self.energies[agent_id] >= cfg.propose_threshold:
                self.energies[agent_id] += cfg.propose_cost
                info["rule_proposals"].append(agent_id)
            else:
                rewards[agent_id] = rewards.get(agent_id, 0.0) + cfg.reward_invalid

        # ---- 5) Survival tax + food spawn -------------------------------
        self.apply_tax()
        self.spawn_food()

        # ---- 6) Survive reward + eliminate ------------------------------
        for i in list(rewards.keys()):
            if self.alive[i]:
                rewards[i] += cfg.reward_survive

        died = self.check_elimination()
        for i in died:
            rewards[i] = rewards.get(i, 0.0) + cfg.reward_die
            info["deaths"].append(i)

        self.step_count += 1

        observations = self._all_observations()
        dones: dict[int, bool] = {i: bool(not self.alive[i]) for i in range(cfg.n_agents)}
        dones["__all__"] = self.is_done()
        info["step"] = self.step_count
        info["alive_count"] = int(self.alive.sum())

        return observations, rewards, dones, info
