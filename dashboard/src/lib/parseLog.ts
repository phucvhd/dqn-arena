/**
 * File(s) → ParsedLog pipeline.
 *
 * Entry points:
 * - {@link parseCsv}         parse a single CSV text string.
 * - {@link parseWorldJson}   parse a world.json sidecar text.
 * - {@link parseRoundFiles}  parse a mixed File[] (CSV + optional JSON sidecars),
 *                            pairing them by round stem and grouping by round_id.
 *
 * Attack events and rule events are reconstructed from CSV columns.
 * Food + wall grids are merged from the .world.json sidecar when present.
 */
import Papa from 'papaparse';

import type {
  AliveSample,
  AttackEvent,
  AttackHit,
  ParseResult,
  ParsedLog,
  RawRow,
  RuleEvent,
  RuleProposal,
  TrainingConfig,
  WorldSidecar,
} from '../types';
import { N_ACTIONS } from './actionLabels';

const REQUIRED_BASE_COLUMNS = [
  'step',
  'agent_id',
  'action',
  'energy',
  'reward',
] as const;

const REQUIRED_ALIAS_GROUPS: ReadonlyArray<readonly [string, string]> = [
  ['pos_x', 'x'],
  ['pos_y', 'y'],
  ['is_alive', 'alive'],
];

function pickFirst(raw: Record<string, string | undefined>, keys: readonly string[]): string | undefined {
  for (const k of keys) {
    const v = raw[k];
    if (v !== undefined) return v;
  }
  return undefined;
}

type RawCsvRow = Record<string, string | undefined>;

function toInt(value: string | undefined): number {
  if (value === undefined || value === '') return Number.NaN;
  const n = parseInt(value, 10);
  return Number.isFinite(n) ? n : Number.NaN;
}

function toFloat(value: string | undefined): number {
  if (value === undefined || value === '') return Number.NaN;
  const n = parseFloat(value);
  return Number.isFinite(n) ? n : 0;
}

function parseIdList(value: string | undefined): number[] | undefined {
  if (!value || value.trim() === '') return undefined;
  const ids = value.split(',').map((s) => parseInt(s.trim(), 10)).filter((n) => Number.isFinite(n));
  return ids.length > 0 ? ids : undefined;
}

export function parseCsv(text: string, filename: string): ParseResult {
  const trimmed = text.trim();
  if (!trimmed) {
    return { ok: false, error: 'File is empty.' };
  }

  const result = Papa.parse<RawCsvRow>(trimmed, {
    header: true,
    skipEmptyLines: true,
  });

  if (result.errors.length > 0) {
    return { ok: false, error: `CSV parse error: ${result.errors[0]!.message}` };
  }

  const cols = (result.meta.fields ?? []).map((c) => c.trim());
  const missingBase = REQUIRED_BASE_COLUMNS.filter((c) => !cols.includes(c));
  const missingAlias = REQUIRED_ALIAS_GROUPS.filter(
    (group) => !group.some((alias) => cols.includes(alias)),
  );
  if (missingBase.length > 0 || missingAlias.length > 0) {
    const missing = [
      ...missingBase,
      ...missingAlias.map((g) => `${g[0]} (or ${g[1]})`),
    ];
    return {
      ok: false,
      error:
        `Missing column(s): ${missing.join(', ')}. ` +
        'Expected: step, agent_id, energy, pos_x, pos_y, action, reward, is_alive.',
    };
  }

  const rows: RawRow[] = [];
  for (const raw of result.data) {
    const step = toInt(raw.step);
    const agentId = toInt(raw.agent_id);
    if (!Number.isFinite(step) || !Number.isFinite(agentId)) continue;

    const rawAction = raw.action;
    const action = rawAction === undefined || rawAction === '' ? null : toInt(rawAction);

    const agentsAlive    = raw.agents_alive    !== undefined ? toInt(raw.agents_alive)      : undefined;
    const foodCount      = raw.food_count      !== undefined ? toInt(raw.food_count)        : undefined;
    const survivalTax    = raw.survival_tax    !== undefined ? toFloat(raw.survival_tax)    : undefined;
    const foodSpawnRate  = raw.food_spawn_rate !== undefined ? toFloat(raw.food_spawn_rate) : undefined;
    const attackDamage   = raw.attack_damage   !== undefined ? toInt(raw.attack_damage)     : undefined;
    const visionRange    = raw.vision_range    !== undefined ? toInt(raw.vision_range)      : undefined;
    const ruleChanged    = raw.rule_changed    !== undefined ? toInt(raw.rule_changed) === 1 : undefined;
    const ruleChangeDetail =
      raw.rule_change_detail !== undefined && raw.rule_change_detail !== ''
        ? raw.rule_change_detail
        : undefined;
    const attackTarget       = parseIdList(raw.attack_target);
    const receivedAttackFrom = parseIdList(raw.received_attack_from);

    rows.push({
      step,
      agentId,
      action: action === null || Number.isNaN(action) ? null : action,
      energy: toInt(raw.energy),
      y: toInt(pickFirst(raw, ['pos_y', 'y'])),
      x: toInt(pickFirst(raw, ['pos_x', 'x'])),
      reward: toFloat(raw.reward),
      alive: toInt(pickFirst(raw, ['is_alive', 'alive'])) === 1,
      ...(agentsAlive    !== undefined && { agentsAlive }),
      ...(foodCount      !== undefined && { foodCount }),
      ...(survivalTax    !== undefined && { survivalTax }),
      ...(foodSpawnRate  !== undefined && { foodSpawnRate }),
      ...(attackDamage   !== undefined && { attackDamage }),
      ...(visionRange    !== undefined && { visionRange }),
      ...(ruleChanged    !== undefined && { ruleChanged }),
      ...(ruleChangeDetail !== undefined && { ruleChangeDetail }),
      ...(attackTarget       !== undefined && { attackTarget }),
      ...(receivedAttackFrom !== undefined && { receivedAttackFrom }),
    });
  }

  if (rows.length === 0) {
    return { ok: false, error: 'No data rows after parsing.' };
  }

  const byStep  = new Map<number, RawRow[]>();
  const byAgent = new Map<number, RawRow[]>();
  const agentIdSet = new Set<number>();
  let maxStep = 0;
  let maxY = -1;
  let maxX = -1;

  for (const row of rows) {
    if (!byStep.has(row.step))   byStep.set(row.step, []);
    if (!byAgent.has(row.agentId)) byAgent.set(row.agentId, []);
    byStep.get(row.step)!.push(row);
    byAgent.get(row.agentId)!.push(row);
    agentIdSet.add(row.agentId);
    if (row.step  > maxStep) maxStep = row.step;
    if (row.y     > maxY)    maxY    = row.y;
    if (row.x     > maxX)    maxX    = row.x;
  }

  const agentIds = [...agentIdSet].sort((a, b) => a - b);
  const steps    = [...byStep.keys()].sort((a, b) => a - b);

  for (const list of byAgent.values()) {
    list.sort((a, b) => a.step - b.step);
  }

  // Alive time-series.
  const aliveOverTime: AliveSample[] = steps.map((step) => ({
    step,
    alive: byStep.get(step)!.filter((r) => r.alive).length,
  }));

  // Kill count from alive transitions.
  let totalKills = 0;
  for (const list of byAgent.values()) {
    for (let i = 1; i < list.length; i += 1) {
      if (list[i - 1]!.alive && !list[i]!.alive) totalKills += 1;
    }
  }

  // Action histograms.
  const finalStepRows = byStep.get(maxStep) ?? [];
  const finalAlive    = finalStepRows.filter((r) => r.alive).map((r) => r.agentId);

  const actionCountsByAgent = new Map<number, number[]>();
  for (const id of agentIds) {
    actionCountsByAgent.set(id, new Array<number>(N_ACTIONS).fill(0));
  }
  for (const row of rows) {
    if (row.action == null || row.action < 0 || row.action >= N_ACTIONS) continue;
    const counts = actionCountsByAgent.get(row.agentId);
    if (counts) counts[row.action] = (counts[row.action] ?? 0) + 1;
  }

  // Reconstruct attack events from attack_target column.
  // For each attacking row, look up victim positions from same-step rows.
  const attackEventsByStep = new Map<number, AttackEvent[]>();
  for (const [step, stepRows] of byStep) {
    const posById   = new Map<number, [number, number]>();
    const aliveById = new Map<number, boolean>();
    for (const r of stepRows) {
      posById.set(r.agentId, [r.y, r.x]);
      aliveById.set(r.agentId, r.alive);
    }

    const events: AttackEvent[] = [];
    for (const r of stepRows) {
      if (!r.attackTarget || r.attackTarget.length === 0) continue;
      const hits: AttackHit[] = r.attackTarget.map((victimId) => ({
        id:     victimId,
        pos:    posById.get(victimId) ?? [-1, -1] as [number, number],
        killed: !(aliveById.get(victimId) ?? true),
      }));
      events.push({
        step,
        attacker:     r.agentId,
        attacker_pos: [r.y, r.x] as [number, number],
        hits,
      });
    }
    if (events.length > 0) attackEventsByStep.set(step, events);
  }

  // Reconstruct rule events from rule_changed column (deduplicated per step).
  const ruleEventsByStep = new Map<number, RuleEvent[]>();
  const ruleStepSeen     = new Set<number>();
  for (const row of rows) {
    if (!row.ruleChanged) continue;
    if (ruleStepSeen.has(row.step)) continue;
    ruleStepSeen.add(row.step);
    ruleEventsByStep.set(row.step, [{
      step:     row.step,
      agent_id: row.agentId,
      proposal: null,
      accepted: null,
      reason:   row.ruleChangeDetail ?? null,
    }]);
  }

  const data: ParsedLog = {
    rows,
    byStep,
    byAgent,
    steps,
    agentIds,
    maxStep,
    gridHeight: Math.max(1, maxY + 1),
    gridWidth:  Math.max(1, maxX + 1),
    finalAlive,
    totalKills,
    aliveOverTime,
    actionCountsByAgent,
    attackEventsByStep,
    proposeThreshold: 150,
    ...(ruleEventsByStep.size > 0 && { ruleEventsByStep }),
  };

  return { ok: true, data, filename };
}

/**
 * Parse a world.json sidecar text into a {@link WorldSidecar}.
 * Returns null on malformed input (caller degrades gracefully).
 */
export function parseWorldJson(text: string): WorldSidecar | null {
  try {
    const data = JSON.parse(text) as unknown;
    if (
      typeof data !== 'object' ||
      data === null ||
      !Array.isArray((data as WorldSidecar).steps)
    ) {
      return null;
    }
    return data as WorldSidecar;
  } catch {
    return null;
  }
}

/** Merge food grid data, rule events, and optional training config from a sidecar. */
function mergeWorldData(log: ParsedLog, sidecar: WorldSidecar): ParsedLog {
  const foodByStep = new Map<number, number[]>();
  for (const s of sidecar.steps) {
    foodByStep.set(s.step, s.food);
  }

  // Override the CSV-reconstructed ruleEventsByStep (proposal: null, accepted-only)
  // with richer sidecar data that includes ALL proposals + proposal payload + verdict.
  let ruleEventsByStep = log.ruleEventsByStep;
  if (Array.isArray(sidecar.rule_events) && sidecar.rule_events.length > 0) {
    const richMap = new Map<number, RuleEvent[]>();
    for (const re of sidecar.rule_events) {
      const s = re.step;
      if (!richMap.has(s)) richMap.set(s, []);
      richMap.get(s)!.push({
        step:     re.step,
        agent_id: re.agent_id,
        proposal: isRuleProposal(re.proposal) ? re.proposal : null,
        accepted: typeof re.accepted === 'boolean' ? re.accepted : null,
        reason:   typeof re.reason   === 'string'  ? re.reason  : null,
      });
    }
    if (richMap.size > 0) ruleEventsByStep = richMap;
  }

  const trainingConfig = isValidTrainingConfig(sidecar.training_config)
    ? sidecar.training_config
    : undefined;

  const rawThreshold = sidecar.game_config?.propose_threshold;
  const proposeThreshold =
    typeof rawThreshold === 'number' && rawThreshold > 0
      ? rawThreshold
      : log.proposeThreshold;

  return {
    ...log,
    foodByStep,
    gridHeight: sidecar.grid_height > 0 ? sidecar.grid_height : log.gridHeight,
    gridWidth:  sidecar.grid_width  > 0 ? sidecar.grid_width  : log.gridWidth,
    ruleEventsByStep,
    proposeThreshold,
    ...(trainingConfig && { trainingConfig }),
  };
}

function isRuleProposal(v: unknown): v is RuleProposal {
  return (
    typeof v === 'object' && v !== null &&
    typeof (v as RuleProposal).parameter === 'string' &&
    typeof (v as RuleProposal).new_value  === 'number'
  );
}

function isValidTrainingConfig(cfg: unknown): cfg is TrainingConfig {
  if (typeof cfg !== 'object' || cfg === null) return false;
  const c = cfg as Record<string, unknown>;
  return (
    typeof c.learning_rate         === 'number' &&
    typeof c.gamma                 === 'number' &&
    typeof c.batch_size            === 'number' &&
    typeof c.buffer_capacity       === 'number' &&
    typeof c.min_buffer            === 'number' &&
    typeof c.target_update_interval === 'number' &&
    typeof c.epsilon_start         === 'number' &&
    typeof c.epsilon_min           === 'number' &&
    typeof c.epsilon_decay         === 'number'
  );
}

/**
 * Extract the round base stem from a filename for CSV/JSON pairing.
 * - `round_20260530_000001.csv`        → `round_20260530_000001`
 * - `round_20260530_000001.world.json` → `round_20260530_000001`
 * Returns null for unrecognised filenames.
 */
function roundStem(filename: string): string | null {
  const lower = filename.toLowerCase();
  if (lower.endsWith('.world.json')) return filename.slice(0, -'.world.json'.length);
  if (lower.endsWith('.csv'))       return filename.slice(0, -'.csv'.length);
  return null;
}

/**
 * Parse a mixed File[] (CSV + optional .world.json sidecars).
 *
 * Files are paired by round stem (e.g. `round_20260530_121357_000001`).
 * Each CSV is parsed independently; if a matching .world.json exists the food
 * and wall data are merged into the resulting {@link ParsedLog}.
 * Results are sorted by CSV filename (chronological for `round_YYYYMMDD_…`).
 */
export async function parseRoundFiles(files: File[]): Promise<ParseResult[]> {
  const csvFiles  = new Map<string, File>();
  const jsonFiles = new Map<string, File>();

  for (const f of files) {
    const stem = roundStem(f.name);
    if (!stem) continue;
    if (f.name.toLowerCase().endsWith('.csv'))        csvFiles.set(stem, f);
    else if (f.name.toLowerCase().endsWith('.json'))  jsonFiles.set(stem, f);
  }

  if (csvFiles.size === 0) {
    return [{ ok: false, error: 'No round_*.csv files found in the selection.' }];
  }

  const sortedStems = [...csvFiles.keys()].sort();

  return Promise.all(
    sortedStems.map(async (stem) => {
      const csvFile  = csvFiles.get(stem)!;
      const jsonFile = jsonFiles.get(stem);

      const csvText  = await csvFile.text();
      const result   = parseCsv(csvText, csvFile.name);
      if (!result.ok) return result;

      if (jsonFile) {
        const jsonText = await jsonFile.text();
        const sidecar  = parseWorldJson(jsonText);
        if (sidecar) {
          return { ...result, data: mergeWorldData(result.data, sidecar) };
        }
      }

      return result;
    }),
  );
}

/**
 * @deprecated Use {@link parseRoundFiles} — it handles both CSV and JSON sidecars.
 */
export async function parseCsvFiles(files: File[]): Promise<ParseResult[]> {
  return parseRoundFiles(files);
}
