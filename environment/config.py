"""Game configuration for DQN-Arena.

Every tunable parameter that affects gameplay lives in :class:`GameConfig`.
No magic numbers may appear anywhere else in the codebase — the Arbiter
(Phase 4) mutates this dataclass at runtime, so undocumented constants would
escape its hard-constraint validation.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GameConfig:
    """All tunable parameters for the DQN-Arena environment.

    Attributes are grouped by concern. Negative integers denote costs (subtracted
    from energy); positive integers denote gains. Reward fields use floats so the
    shaping coefficients can be tuned independently of the energy economy.
    """

    # World ---------------------------------------------------------------
    grid_height: int = 20
    grid_width: int = 20
    food_spawn_rate: float = 0.03         # per eligible cell, per step
    max_food_per_step: int = 3            # cap on newly spawned food each step

    # Agents --------------------------------------------------------------
    n_agents: int = 4
    start_energy: int = 100

    # Energy economy (signed integers) ------------------------------------
    survival_tax: int = -1
    move_cost: int = -1
    attack_cost: int = -5
    attack_damage: int = -15              # applied to the victim
    eat_reward: int = 10                  # energy from eating food
    kill_bonus: int = 20                  # loot from a felled enemy
    energy_floor: int = 0                 # energy <= floor => DEAD

    # Vision / observation -----------------------------------------------
    vision_size: int = 5                  # local view is vision_size x vision_size
    frame_stack: int = 4                  # temporal stack feeding the DQN

    # Escalating survival tax -----------------------------------------
    # Each step the effective tax grows by this amount (magnitude), so
    # pure eating stops being viable late-game and agents must kill.
    # effective_tax(t) = max(tax_escalation_cap, survival_tax - floor(t * rate))
    tax_escalation_rate: float = 0.05      # extra cost per step
    tax_escalation_cap: int = -10           # hard floor for effective tax

    # Round ---------------------------------------------------------------
    max_steps: int = 1000

    # Rule proposal (used in Phase 4) -------------------------------------
    propose_threshold: int = 150
    propose_cost: int = -3

    # Reward shaping ------------------------------------------------------
    reward_survive: float = 1.0
    reward_eat: float = 5.0
    reward_kill: float = 10.0
    reward_rule_change: float = 3.0
    reward_die: float = -10.0
    reward_attack_miss: float = -2.0
    reward_invalid: float = -0.5

    # Rendering -----------------------------------------------------------
    cell_size: int = 28
    render_fps: int = 10
    panel_width: int = 340
    header_height: int = 64
    footer_height: int = 110
    margin: int = 18

    # RNG -----------------------------------------------------------------
    seed: int | None = None
