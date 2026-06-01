/**
 * Shared type vocabulary for the log viewer.
 *
 * Attack events and rule events are reconstructed directly from the CSV
 * (columns attack_target / received_attack_from / rule_changed).
 * Food + wall grids come from the optional .world.json sidecar; when absent
 * the dashboard degrades gracefully (food dots are hidden, walls not shown).
 */

// ---------------------------------------------------------------------------
// World sidecar (round_*.world.json)
// ---------------------------------------------------------------------------

export interface WorldStep {
  step: number;
  /** Flat row-major 0/1 array of length grid_height * grid_width. */
  food: number[];
}

export interface TrainingConfig {
  learning_rate: number;
  gamma: number;
  batch_size: number;
  buffer_capacity: number;
  min_buffer: number;
  target_update_interval: number;
  epsilon_start: number;
  epsilon_min: number;
  epsilon_decay: number;
}

export interface WorldSidecar {
  round_id: string;
  grid_height: number;
  grid_width: number;
  steps: WorldStep[];
  /** Full GameConfig snapshot captured at round start. */
  game_config?: Record<string, unknown>;
  /** Populated by Trainer when step logs are enabled (Phase 3+). */
  training_config?: TrainingConfig;
  /** Rule proposal outcomes per step (Phase 4+). */
  rule_events?: RuleEvent[];
}

export interface RawRow {
  step: number;
  agentId: number;
  /** `null` when the agent was already dead at this step. */
  action: number | null;
  energy: number;
  /** -1 when the agent is dead. */
  y: number;
  /** -1 when the agent is dead. */
  x: number;
  reward: number;
  alive: boolean;
  // Phase 2+ columns — optional for backward-compat with old 8-column CSVs.
  agentsAlive?: number;
  foodCount?: number;
  survivalTax?: number;
  foodSpawnRate?: number;
  attackDamage?: number;
  visionRange?: number;
  ruleChanged?: boolean;
  ruleChangeDetail?: string | null;
  // Attack columns (Phase 3+ schema).
  attackTarget?: number[];         // agents this agent hit this step
  receivedAttackFrom?: number[];   // agents that hit this agent this step
}

export interface AliveSample {
  step: number;
  alive: number;
}

export interface RuleProposal {
  parameter: string;   // e.g. "survival_tax"
  new_value: number;   // the proposed value
}

export interface RuleEvent {
  step: number;
  agent_id: number;
  proposal: RuleProposal | null;
  accepted: boolean | null;
  reason: string | null;
}

export interface AttackHit {
  /** Victim agent id. */
  id: number;
  /** Victim position `[y, x]` at attack-resolution time. */
  pos: [number, number];
  killed: boolean;
}

export interface AttackEvent {
  step: number;
  attacker: number;
  attacker_pos: [number, number];
  hits: AttackHit[];
}

export interface ParsedLog {
  rows: RawRow[];
  /** All rows for a given step, grouped. */
  byStep: Map<number, RawRow[]>;
  /** All rows for a given agent, in chronological order. */
  byAgent: Map<number, RawRow[]>;
  steps: number[];
  agentIds: number[];
  maxStep: number;
  /** Inferred from max(y/x) + 1 across all rows, or from world.json when present. */
  gridHeight: number;
  gridWidth: number;
  /** Agents alive at the final step. */
  finalAlive: number[];
  /** Count of alive=1 → alive=0 transitions across the whole round. */
  totalKills: number;
  /** Time series of `alive_count` for the survival curve. */
  aliveOverTime: AliveSample[];
  /**
   * Action counts per agent across the whole round. Each value is a
   * length-7 array indexed by action id (0..6).
   */
  actionCountsByAgent: Map<number, number[]>;
  /** Step → attack events, reconstructed from CSV columns. */
  attackEventsByStep: Map<number, AttackEvent[]>;
  /** Step → rule events, reconstructed from rule_changed column. */
  ruleEventsByStep?: Map<number, RuleEvent[]>;
  // --- World sidecar fields (populated when .world.json is available) -------
  /** Step → flat row-major food grid (0/1). Absent when no sidecar was loaded. */
  foodByStep?: Map<number, number[]>;
  /** DQN training hyperparameters. Present when sidecar has training_config. */
  trainingConfig?: TrainingConfig;
  /** Minimum energy required to submit a rule proposal. Defaults to 150. */
  proposeThreshold: number;
}

export interface ParseSuccess {
  ok: true;
  data: ParsedLog;
  filename: string;
}

export interface ParseFailure {
  ok: false;
  error: string;
}

export type ParseResult = ParseSuccess | ParseFailure;
