"""Arena — the DQN-Arena grid world.

Coordinate convention: ``(row, col) == (y, x)``. Grids are numpy ``int8`` to
keep memory cheap for the eventual 50k-step replay buffer that Phase 3 stands
up. Per-agent state (position, energy, alive flag) lives in parallel numpy
arrays indexed by ``agent_id``.

The :meth:`Arena.step` method returns a 4-tuple ``(observations, rewards,
dones, info)`` — the Gym-like contract that the DQN trainer (Phase 3) expects.
Action priority inside one step is ``Attack -> Eat -> Move -> Propose``.
Mechanics emit a :class:`StepEvents` object that :func:`training.reward.compute_rewards`
converts into the per-agent reward dict; Phase 4 wires the Propose action to
the Arbiter.

Phase 2 conflict resolution:
* After the attack phase, eliminate agents whose energy dropped to/below the
  floor — dead agents skip Eat/Move/Propose so they cannot "act from the
  grave" for the remainder of the tick.
* Move phase resolves intents simultaneously: each mover's destination is
  checked against (a) out-of-bounds, (b) stationary occupiers, (c)
  other movers' destinations (higher-energy wins, ties broken by lower id),
  and (d) direct swap pairs (both blocked). Following a leaving neighbour is
  allowed.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from environment.arbiter import Arbiter, RuleProposal
from environment.config import GameConfig
from environment.events import AttackHit, AttackOutcome, RuleOutcome, StepEvents
from training.reward import compute_rewards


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
N_CHANNELS = 2

# Global vector length appended after the flattened spatial stack. Nine
# scalars: agent energy, normalised (y, x), alive fraction, round progress,
# plus four Arbiter-controlled config knobs (survival_tax, food_spawn_rate,
# attack_damage, vision_size) so agents can observe rule changes directly.
GLOBAL_VEC_LEN = 9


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
        self.food: np.ndarray = np.zeros((config.grid_height, config.grid_width), dtype=np.int8)
        self.positions: np.ndarray = np.zeros((config.n_agents, 2), dtype=np.int16)
        self.energies: np.ndarray = np.zeros(config.n_agents, dtype=np.int32)
        self.alive: np.ndarray = np.zeros(config.n_agents, dtype=bool)
        self._frame_history: dict[int, list[np.ndarray]] = {}
        self.step_count: int = 0
        self.arbiter: Arbiter = Arbiter()
        # Snapshot of the original Arbiter-controlled fields so reset() can
        # restore them between rounds.  Other fields (grid size, n_agents, …)
        # are fixed for the lifetime of the Arena and need no restoration.
        self._base_survival_tax:    int   = config.survival_tax
        self._base_food_spawn_rate: float = config.food_spawn_rate
        self._base_attack_damage:   int   = config.attack_damage

        self.reset()

    # ---------------------------------------------------------------- lifecycle
    def reset(self) -> dict[int, np.ndarray]:
        """Reinitialise grid, walls, food, agents. Return per-agent observations.

        Arbiter-controlled config fields (survival_tax, food_spawn_rate,
        attack_damage) are restored to their original values so rule changes
        from one round do not leak into the next.
        """
        cfg = self.config
        cfg.survival_tax    = self._base_survival_tax
        cfg.food_spawn_rate = self._base_food_spawn_rate
        cfg.attack_damage   = self._base_attack_damage

        h, w = cfg.grid_height, cfg.grid_width

        self.food = np.zeros((h, w), dtype=np.int8)

        empty_cells = np.argwhere(np.ones((h, w), dtype=np.int8))
        if len(empty_cells) < cfg.n_agents:
            raise ValueError(f"Grid {h}x{w} cannot fit {cfg.n_agents} agents.")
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
        agent_mask = np.zeros((cfg.grid_height, cfg.grid_width), dtype=bool)
        for i in range(cfg.n_agents):
            if self.alive[i]:
                y, x = self.positions[i]
                agent_mask[y, x] = True

        eligible = (self.food == 0) & (~agent_mask)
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

    def effective_tax(self) -> int:
        """Survival tax at the current step, ramping up linearly over the round.

        Keeps eating viable early but forces kill-seeking late game — pure
        eating stops covering costs around step 500–750 depending on config.
        """
        cfg = self.config
        ramp = int(self.step_count * cfg.tax_escalation_rate)
        return max(cfg.tax_escalation_cap, cfg.survival_tax - ramp)

    def apply_tax(self) -> None:
        """Deduct the (escalated) survival tax from every alive agent."""
        self.energies[self.alive] += self.effective_tax()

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
        """Round terminates when at most one agent survives or max_steps hit."""
        return int(self.alive.sum()) <= 1 or self.step_count >= self.config.max_steps

    # ----------------------------------------------------------- observation
    def get_observation(self, agent_id: int) -> np.ndarray:
        """Return the flattened observation vector for ``agent_id``.

        Layout: ``(frame_stack * N_CHANNELS * V * V) + GLOBAL_VEC_LEN``.
        Dead agents get a zero vector with the same shape so collate logic
        downstream stays simple.
        """
        cfg = self.config
        v = cfg.vision_size
        half = v // 2

        if not self.alive[agent_id]:
            return np.zeros(observation_size(cfg), dtype=np.float32)

        y, x = int(self.positions[agent_id, 0]), int(self.positions[agent_id, 1])

        food_layer = np.zeros((v, v), dtype=np.float32)
        enemy_layer = np.zeros((v, v), dtype=np.float32)

        h, w = cfg.grid_height, cfg.grid_width
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                gy, gx = y + dy, x + dx
                ly, lx = dy + half, dx + half
                if 0 <= gy < h and 0 <= gx < w:
                    food_layer[ly, lx] = float(self.food[gy, gx])

        for j in range(cfg.n_agents):
            if j == agent_id or not self.alive[j]:
                continue
            ey, ex = int(self.positions[j, 0]), int(self.positions[j, 1])
            dy, dx = ey - y, ex - x
            if -half <= dy <= half and -half <= dx <= half:
                enemy_layer[dy + half, dx + half] = 1.0

        frame = np.stack([food_layer, enemy_layer], axis=0)  # (2, V, V)

        history = self._frame_history[agent_id]
        history.append(frame)
        if len(history) > cfg.frame_stack:
            history.pop(0)
        padded = list(history)
        while len(padded) < cfg.frame_stack:
            # Replay the oldest frame to fill the stack at round start.
            padded.insert(0, padded[0])
        spatial = np.stack(padded, axis=0)  # (frame_stack, 2, V, V)

        global_vec = np.array([
            self.energies[agent_id] / max(1, cfg.start_energy),
            y / max(1, cfg.grid_height - 1),
            x / max(1, cfg.grid_width - 1),
            int(self.alive.sum()) / max(1, cfg.n_agents),
            self.step_count / max(1, cfg.max_steps),
            # Effective (escalated) tax normalised by the cap magnitude so
            # agents can directly observe late-game pressure in [0, 1].
            abs(self.effective_tax()) / abs(cfg.tax_escalation_cap),
            cfg.food_spawn_rate / 0.2,           # Arbiter max 0.2
            abs(cfg.attack_damage) / 25.0,       # Arbiter max 25
            cfg.vision_size / 7.0,               # Arbiter max 7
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
        """Advance the simulation by one tick. See module docstring for ordering."""
        cfg = self.config
        events = StepEvents()

        self._resolve_attacks(actions, events)
        # Eliminate mid-step so the dead cannot eat / move / propose.
        events.died.extend(self.check_elimination())

        self._resolve_eats(actions, events)
        self._resolve_moves(actions, events)
        self._resolve_proposals(actions, events)

        # Survival tax + food spawn happen after all actions resolve.
        self.apply_tax()
        self.spawn_food()

        # Tax can push energy below the floor — eliminate again before tallying
        # the survivor list.
        events.died.extend(self.check_elimination())
        events.survived = [i for i in range(cfg.n_agents) if self.alive[i]]

        self.step_count += 1

        rewards = compute_rewards(events, cfg)
        observations = self._all_observations()
        dones: dict[int, bool] = {i: bool(not self.alive[i]) for i in range(cfg.n_agents)}
        dones["__all__"] = self.is_done()

        # World-state snapshot for the logger / dashboard.
        rule_changed = len(events.rule_approved) > 0
        rule_change_detail = "; ".join(
            f"{param} → {new_val}"
            for _, param, new_val in events.rule_approved
        )
        # survival_tax stores the BASE config value (Arbiter-controlled), not
        # effective_tax() which folds in the escalation ramp. Using the base
        # value keeps world_state consistent with rule_change_detail — after
        # "survival_tax → -3" is accepted, the column immediately shows -3.
        # The escalation ramp is a derived quantity: effective = base - ramp.
        world_state: dict[str, Any] = {
            "agents_alive": int(self.alive.sum()),
            "food_count": int(self.food.sum()),
            "survival_tax": cfg.survival_tax,
            "food_spawn_rate": cfg.food_spawn_rate,
            "attack_damage": cfg.attack_damage,
            "vision_range": cfg.vision_size,
            "rule_changed": rule_changed,
            "rule_change_detail": rule_change_detail,
        }

        info: dict[str, Any] = {
            "events": events,
            "step": self.step_count,
            "alive_count": int(self.alive.sum()),
            "kills": list(events.kills),
            "deaths": list(events.died),
            "rule_proposals": list(events.rule_proposed),
            "rule_events": [
                {
                    "agent_id": ro.agent_id,
                    "proposal": {"parameter": ro.parameter, "new_value": ro.new_value},
                    "accepted": ro.accepted,
                    "reason": ro.reason,
                }
                for ro in events.rule_outcomes
            ],
            "world_state": world_state,
            "attacks": [
                {
                    "attacker": atk.attacker_id,
                    "attacker_pos": [atk.attacker_y, atk.attacker_x],
                    "hits": [
                        {
                            "id": h.victim_id,
                            "pos": [h.victim_y, h.victim_x],
                            "killed": bool(h.killed),
                        }
                        for h in atk.hits
                    ],
                }
                for atk in events.attacks
            ],
        }
        return observations, rewards, dones, info

    # --------------------------------------------------------- resolvers
    def _resolve_attacks(self, actions: dict[int, int], events: StepEvents) -> None:
        """Apply attack actions: 8-neighbour damage, kill bonus, miss penalty.

        Each attacker's outcome (hits, kills, position) is appended to
        ``events.attacks`` so downstream consumers (logger, dashboard) can
        reconstruct exactly which agent struck whom.
        """
        cfg = self.config
        for agent_id, action in actions.items():
            if not self.alive[agent_id] or action != ACTION_ATTACK:
                continue
            self.energies[agent_id] += cfg.attack_cost
            ay = int(self.positions[agent_id, 0])
            ax = int(self.positions[agent_id, 1])
            outcome = AttackOutcome(attacker_id=agent_id, attacker_y=ay, attacker_x=ax)
            for j in range(cfg.n_agents):
                if j == agent_id or not self.alive[j]:
                    continue
                jy = int(self.positions[j, 0])
                jx = int(self.positions[j, 1])
                if max(abs(jy - ay), abs(jx - ax)) == 1:
                    self.energies[j] += cfg.attack_damage
                    killed = False
                    if self.energies[j] <= cfg.energy_floor:
                        # Kill bonus is paid even if a simultaneous attacker
                        # also damaged the same victim — first hitter banks it.
                        if not any(victim == j for _, victim in events.kills):
                            self.energies[agent_id] += cfg.kill_bonus
                            events.kills.append((agent_id, j))
                            killed = True
                    outcome.hits.append(AttackHit(j, jy, jx, killed))
            events.attacks.append(outcome)
            if not outcome.hits:
                events.attack_missed.append(agent_id)

    def _resolve_eats(self, actions: dict[int, int], events: StepEvents) -> None:
        """Eat food on the current cell, or mark the action invalid."""
        cfg = self.config
        for agent_id, action in actions.items():
            if not self.alive[agent_id] or action != ACTION_EAT:
                continue
            ay = int(self.positions[agent_id, 0])
            ax = int(self.positions[agent_id, 1])
            if self.food[ay, ax] == 1:
                self.food[ay, ax] = 0
                self.energies[agent_id] += cfg.eat_reward
                events.ate.append(agent_id)
            else:
                events.invalid_action.append(agent_id)

    def _resolve_moves(self, actions: dict[int, int], events: StepEvents) -> None:
        """Resolve simultaneous moves with energy-priority conflict handling.

        Pipeline:
          1. Parse intents (skip dead / non-movers). Reject out-of-bounds
             destinations as invalid_action.
          2. Reject intents whose destination is occupied by a stationary
             agent (one that is alive but not in the mover set).
          3. Group remaining intents by destination; the highest-energy
             contender wins, ties broken by lower id, others rejected.
          4. Detect swap pairs (A wants B's cell AND B wants A's cell). Block
             both.
          5. Apply the surviving intents and charge move_cost.
        """
        cfg = self.config

        intents: dict[int, tuple[int, int]] = {}
        for agent_id, action in actions.items():
            if not self.alive[agent_id] or action not in _MOVE_DELTAS:
                continue
            ay = int(self.positions[agent_id, 0])
            ax = int(self.positions[agent_id, 1])
            dy, dx = _MOVE_DELTAS[action]
            ny, nx = ay + dy, ax + dx
            if not (0 <= ny < cfg.grid_height and 0 <= nx < cfg.grid_width):
                events.invalid_action.append(agent_id)
                continue
            intents[agent_id] = (ny, nx)

        movers = set(intents.keys())
        stationary_cells = {
            (int(self.positions[j, 0]), int(self.positions[j, 1])): j
            for j in range(cfg.n_agents)
            if self.alive[j] and j not in movers
        }
        for agent_id in list(intents.keys()):
            if intents[agent_id] in stationary_cells:
                events.invalid_action.append(agent_id)
                del intents[agent_id]

        by_dest: dict[tuple[int, int], list[int]] = {}
        for agent_id, dest in intents.items():
            by_dest.setdefault(dest, []).append(agent_id)
        for dest, contestants in by_dest.items():
            if len(contestants) <= 1:
                continue
            contestants.sort(key=lambda i: (-int(self.energies[i]), i))
            for loser in contestants[1:]:
                events.invalid_action.append(loser)
                del intents[loser]

        swap_blocked: set[int] = set()
        intent_ids = list(intents.keys())
        for i, a in enumerate(intent_ids):
            if a in swap_blocked:
                continue
            a_pos = (int(self.positions[a, 0]), int(self.positions[a, 1]))
            for b in intent_ids[i + 1:]:
                if b in swap_blocked:
                    continue
                b_pos = (int(self.positions[b, 0]), int(self.positions[b, 1]))
                if intents[a] == b_pos and intents[b] == a_pos:
                    swap_blocked.add(a)
                    swap_blocked.add(b)
                    break
        for agent_id in swap_blocked:
            events.invalid_action.append(agent_id)
            del intents[agent_id]

        for agent_id, (ny, nx) in intents.items():
            self.positions[agent_id] = (ny, nx)
            self.energies[agent_id] += cfg.move_cost

    def _resolve_proposals(self, actions: dict[int, int], events: StepEvents) -> None:
        """Charge propose_cost, generate a proposal, and validate it through the Arbiter.

        Agents that meet the energy threshold get a :class:`RuleProposal` generated
        by the arena's RNG (a random ±-delta on one of the three safe parameters).
        The Arbiter validates bounds and no-ops.  Accepted proposals are applied to
        the live config immediately so subsequent steps see the updated values.
        Both accepted and rejected outcomes are recorded in ``events.rule_outcomes``
        for the sidecar logger; only accepted ones go into ``events.rule_approved``
        for reward shaping.
        """
        cfg = self.config
        for agent_id, action in actions.items():
            if not self.alive[agent_id] or action != ACTION_PROPOSE:
                continue
            if self.energies[agent_id] < cfg.propose_threshold:
                events.invalid_action.append(agent_id)
                continue

            self.energies[agent_id] += cfg.propose_cost
            events.rule_proposed.append(agent_id)

            proposal = self._generate_proposal()
            result = self.arbiter.validate(cfg, proposal)

            if result.accepted:
                self.arbiter.apply(cfg, proposal)
                events.rule_approved.append((agent_id, proposal.parameter, proposal.new_value))

            events.rule_outcomes.append(
                RuleOutcome(
                    agent_id=agent_id,
                    parameter=proposal.parameter,
                    new_value=proposal.new_value,
                    accepted=result.accepted,
                    reason=result.reason,
                )
            )

    def _generate_proposal(self) -> RuleProposal:
        """Randomly generate a rule proposal: ±delta on one of the three safe parameters.

        ``vision_size`` is excluded because changing it mid-round would alter the
        observation tensor shape and invalidate the DQN's fixed input layer.
        """
        params = list(self.arbiter.PROPOSABLE)
        param = str(self.rng.choice(params))
        cfg = self.config

        if param == "survival_tax":
            delta = int(self.rng.integers(0, 2)) * 2 - 1   # -1 or +1
            new_value: Any = int(cfg.survival_tax) + delta
        elif param == "food_spawn_rate":
            delta_f = (int(self.rng.integers(0, 2)) * 2 - 1) * 0.01   # ±0.01
            new_value = round(float(cfg.food_spawn_rate) + delta_f, 4)
        else:  # attack_damage
            delta = (int(self.rng.integers(0, 2)) * 2 - 1) * 5        # ±5
            new_value = int(cfg.attack_damage) + delta

        return RuleProposal(parameter=param, new_value=new_value)
