/**
 * File(s) → ParsedLog pipeline.
 *
 * Two entry points:
 * - {@link parseCsv} handles the canonical CSV log on its own.
 * - {@link parseFiles} accepts a `FileList` (drag-drop or `<input multiple>`)
 *   and pairs the CSV with an optional `.world.json` sidecar so the
 *   replay can render walls + food + rule events.
 *
 * The CSV emitted by `visualization/logger.py` has one row per agent per
 * step. We parse it into both row-oriented and indexed structures
 * (byStep / byAgent) so each chart can take the shape it prefers without
 * recomputing. Derived signals — alive curve, kills, action counts —
 * are computed here, in a single linear pass.
 */
import Papa from 'papaparse';

import type {
  AliveSample,
  AttackEvent,
  ParseResult,
  ParsedLog,
  RawRow,
  RuleEvent,
  WorldSnapshot,
} from '../types';
import { N_ACTIONS } from './actionLabels';

const REQUIRED_BASE_COLUMNS = [
  'step',
  'agent_id',
  'action',
  'energy',
  'reward',
] as const;

// Each tuple is an OR group — at least one alias must be present. The first
// alias is the canonical name (Phase 2.5 schema); the second is the legacy
// name kept for backward compatibility with logs predating the rename.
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
        'Expected columns: step, agent_id, energy, pos_x, pos_y, action, reward, is_alive ' +
        '[optional: round_id, agents_alive, food_count, survival_tax, ' +
        'food_spawn_rate, attack_damage, vision_range, rule_changed, ' +
        'rule_change_detail]. Older logs using y/x/alive are also accepted.',
    };
  }

  const rows: RawRow[] = [];
  for (const raw of result.data) {
    const step = toInt(raw.step);
    const agentId = toInt(raw.agent_id);
    if (!Number.isFinite(step) || !Number.isFinite(agentId)) continue;
    const rawAction = raw.action;
    const action =
      rawAction === undefined || rawAction === '' ? null : toInt(rawAction);

    // Optional Phase 2+ columns — only forwarded when present so consumers
    // can distinguish "absent" from "zero".
    const agentsAlive    = raw.agents_alive    !== undefined ? toInt(raw.agents_alive)     : undefined;
    const foodCount      = raw.food_count      !== undefined ? toInt(raw.food_count)       : undefined;
    const survivalTax    = raw.survival_tax    !== undefined ? toFloat(raw.survival_tax)   : undefined;
    const foodSpawnRate  = raw.food_spawn_rate !== undefined ? toFloat(raw.food_spawn_rate): undefined;
    const attackDamage   = raw.attack_damage   !== undefined ? toInt(raw.attack_damage)    : undefined;
    const visionRange    = raw.vision_range    !== undefined ? toInt(raw.vision_range)     : undefined;
    const ruleChanged    = raw.rule_changed    !== undefined ? toInt(raw.rule_changed) === 1 : undefined;
    const ruleChangeDetail =
      raw.rule_change_detail !== undefined && raw.rule_change_detail !== ''
        ? raw.rule_change_detail
        : undefined;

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
    });
  }

  if (rows.length === 0) {
    return { ok: false, error: 'No data rows after parsing.' };
  }

  const byStep = new Map<number, RawRow[]>();
  const byAgent = new Map<number, RawRow[]>();
  const agentIdSet = new Set<number>();
  let maxStep = 0;
  let maxY = -1;
  let maxX = -1;

  for (const row of rows) {
    if (!byStep.has(row.step)) byStep.set(row.step, []);
    byStep.get(row.step)!.push(row);
    if (!byAgent.has(row.agentId)) byAgent.set(row.agentId, []);
    byAgent.get(row.agentId)!.push(row);
    agentIdSet.add(row.agentId);
    if (row.step > maxStep) maxStep = row.step;
    if (row.y > maxY) maxY = row.y;
    if (row.x > maxX) maxX = row.x;
  }

  const agentIds = [...agentIdSet].sort((a, b) => a - b);
  const steps = [...byStep.keys()].sort((a, b) => a - b);

  for (const list of byAgent.values()) {
    list.sort((a, b) => a.step - b.step);
  }

  const aliveOverTime: AliveSample[] = steps.map((step) => ({
    step,
    alive: byStep.get(step)!.filter((r) => r.alive).length,
  }));

  let totalKills = 0;
  for (const list of byAgent.values()) {
    for (let i = 1; i < list.length; i += 1) {
      if (list[i - 1]!.alive && !list[i]!.alive) totalKills += 1;
    }
  }

  const finalStepRows = byStep.get(maxStep) ?? [];
  const finalAlive = finalStepRows.filter((r) => r.alive).map((r) => r.agentId);

  const actionCountsByAgent = new Map<number, number[]>();
  for (const id of agentIds) {
    actionCountsByAgent.set(id, new Array<number>(N_ACTIONS).fill(0));
  }
  for (const row of rows) {
    if (row.action == null) continue;
    if (row.action < 0 || row.action >= N_ACTIONS) continue;
    const counts = actionCountsByAgent.get(row.agentId);
    if (counts) counts[row.action] = (counts[row.action] ?? 0) + 1;
  }

  const data: ParsedLog = {
    rows,
    byStep,
    byAgent,
    steps,
    agentIds,
    maxStep,
    gridHeight: Math.max(1, maxY + 1),
    gridWidth: Math.max(1, maxX + 1),
    finalAlive,
    totalKills,
    aliveOverTime,
    actionCountsByAgent,
  };

  return { ok: true, data, filename, hasWorld: false };
}

/** Loose validation of the world JSON payload. */
function isValidWorld(payload: unknown): payload is WorldSnapshot {
  if (!payload || typeof payload !== 'object') return false;
  const p = payload as Record<string, unknown>;
  if (typeof p.schema_version !== 'number') return false;
  if (!p.config || typeof p.config !== 'object') return false;
  if (!Array.isArray(p.walls)) return false;
  if (!p.food_by_step || typeof p.food_by_step !== 'object') return false;
  if (!Array.isArray(p.rule_events)) return false;
  return true;
}

function attachWorld(data: ParsedLog, world: WorldSnapshot): void {
  // `attack_events` was added in a later schema bump — be tolerant of old
  // sidecar files that pre-date it.
  if (!Array.isArray(world.attack_events)) {
    world.attack_events = [];
  }
  data.world = world;
  data.gridHeight = world.config.grid_height;
  data.gridWidth = world.config.grid_width;

  const ruleByStep = new Map<number, RuleEvent[]>();
  for (const event of world.rule_events) {
    if (!ruleByStep.has(event.step)) ruleByStep.set(event.step, []);
    ruleByStep.get(event.step)!.push(event);
  }
  data.ruleEventsByStep = ruleByStep;

  const attackByStep = new Map<number, AttackEvent[]>();
  for (const event of world.attack_events) {
    if (!attackByStep.has(event.step)) attackByStep.set(event.step, []);
    attackByStep.get(event.step)!.push(event);
  }
  data.attackEventsByStep = attackByStep;
}

/**
 * Process drag-drop / file-picker input: looks for one `.csv` and an
 * optional `.world.json` sidecar, then returns the merged result.
 */
export async function parseFiles(files: File[]): Promise<ParseResult> {
  if (files.length === 0) {
    return { ok: false, error: 'No file received.' };
  }

  const csvFile = files.find((f) => f.name.toLowerCase().endsWith('.csv'));
  if (!csvFile) {
    return {
      ok: false,
      error: 'No CSV file in the dropped set. Drop a round_*.csv (and optionally its .world.json).',
    };
  }

  const csvText = await csvFile.text();
  const csvResult = parseCsv(csvText, csvFile.name);
  if (!csvResult.ok) return csvResult;

  const worldFile = files.find((f) => f.name.toLowerCase().endsWith('.world.json'));
  if (!worldFile) return csvResult;

  try {
    const worldText = await worldFile.text();
    const parsed: unknown = JSON.parse(worldText);
    if (!isValidWorld(parsed)) {
      return {
        ok: false,
        error: 'Sidecar JSON is not a recognised world snapshot (schema_version / config / walls / food_by_step / rule_events).',
      };
    }
    attachWorld(csvResult.data, parsed);
    return { ...csvResult, hasWorld: true };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { ok: false, error: `Failed to read world JSON: ${message}` };
  }
}
