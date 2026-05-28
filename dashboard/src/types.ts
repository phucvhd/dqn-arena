/**
 * Shared type vocabulary for the log viewer.
 *
 * Every component consumes some slice of {@link ParsedLog}; the parser
 * (`lib/parseLog.ts`) is the single place that turns raw CSV rows into
 * these structures. The optional {@link WorldSnapshot} arrives via the
 * companion `.world.json` sidecar that `visualization/logger.py`
 * writes alongside the CSV.
 */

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
  // Phase 2+ columns. All optional — old 8-column CSVs still parse.
  agentsAlive?: number;
  foodCount?: number;
  survivalTax?: number;
  foodSpawnRate?: number;
  attackDamage?: number;
  visionRange?: number;
  ruleChanged?: boolean;
  ruleChangeDetail?: string | null;
}

export interface AliveSample {
  step: number;
  alive: number;
}

export interface WorldConfig {
  grid_height: number;
  grid_width: number;
  n_agents: number;
  seed: number | null;
  start_energy: number;
  vision_size: number;
  max_steps: number;
  food_spawn_rate: number;
  propose_threshold: number;
}

export interface RuleEvent {
  step: number;
  agent_id: number;
  /** Populated once the Phase 4 Arbiter is wired (e.g. `{survival_tax: -3}`). */
  proposal: Record<string, number> | null;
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

/** Per-step world snapshot read from the `.world.json` sidecar. */
export interface WorldSnapshot {
  schema_version: number;
  config: WorldConfig;
  /** Static across the round — captured once at first step. */
  walls: [number, number][];
  /** Step-id (string) → list of (y, x) food cells. */
  food_by_step: Record<string, [number, number][]>;
  rule_events: RuleEvent[];
  /** Per-attack outcome. One entry per ATTACK action committed. */
  attack_events: AttackEvent[];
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
  /** Inferred from world JSON if present, else max(y) + 1 from CSV. */
  gridHeight: number;
  /** Inferred similarly. */
  gridWidth: number;
  /** Agents alive at the final step. */
  finalAlive: number[];
  /** Count of alive=1 → alive=0 transitions across the whole round. */
  totalKills: number;
  /** Time series of `alive_count` for the survival curve. */
  aliveOverTime: AliveSample[];
  /**
   * Action counts per agent across the whole round. Each value is a
   * length-7 array indexed by action id (0..6). NULL actions skipped.
   */
  actionCountsByAgent: Map<number, number[]>;
  /** Optional richer world state loaded from the sidecar JSON. */
  world?: WorldSnapshot;
  /** Step → list of rule events that fired at that step, for fast lookup. */
  ruleEventsByStep?: Map<number, RuleEvent[]>;
  /** Step → list of attack events at that step, for fast lookup. */
  attackEventsByStep?: Map<number, AttackEvent[]>;
}

export interface ParseSuccess {
  ok: true;
  data: ParsedLog;
  filename: string;
  /** True iff a `.world.json` sidecar was also loaded. */
  hasWorld: boolean;
}

export interface ParseFailure {
  ok: false;
  error: string;
}

export type ParseResult = ParseSuccess | ParseFailure;
