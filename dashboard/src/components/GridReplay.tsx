/**
 * GridReplay — scrub through the round and watch agents move on a grid.
 *
 * Side panel shows per-step detail: EAT +n, RECV –n, active rules, cumulative score.
 */
import { useEffect, useMemo, useRef, useState } from 'react';

import { Card } from './Card';
import { agentColor } from '../lib/agentColors';
import { ACTION_GLYPHS, actionLabel } from '../lib/actionLabels';
import type { AttackEvent, ParsedLog, RawRow, RuleEvent, RuleProposal } from '../types';
import styles from './GridReplay.module.css';

export interface GridReplayProps {
  log: ParsedLog;
}

const SPEEDS = [0.5, 1, 2, 5] as const;
const BASE_TICKS_PER_SEC = 10;
const TRAIL_LENGTH = 4;
const VIEWPORT_PX = 480;
const ACTION_EAT     = 4;
const ACTION_ATTACK  = 5;
const ACTION_PROPOSE = 6;

type Speed = (typeof SPEEDS)[number];

function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

const PARAM_LABELS: Record<string, string> = {
  survival_tax:    'SURVIVAL TAX',
  food_spawn_rate: 'FOOD RATE',
  attack_damage:   'ATTACK DMG',
  vision_size:     'VISION SIZE',
};

function formatProposal(proposal: RuleProposal): string {
  const label = PARAM_LABELS[proposal.parameter] ?? proposal.parameter.replace(/_/g, ' ').toUpperCase();
  const val   = proposal.parameter === 'food_spawn_rate'
    ? `${(proposal.new_value * 100).toFixed(1)}%`
    : String(proposal.new_value);
  return `${label}  →  ${val}`;
}

function fmtReward(r: number): string {
  const n = Math.round(r * 10) / 10;
  return (n > 0 ? '+' : '') + n.toFixed(1);
}

export function GridReplay({ log }: GridReplayProps) {
  const [step, setStep]       = useState(1);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed]     = useState<Speed>(1);
  const rafRef      = useRef<number | null>(null);
  const accumRef    = useRef<number>(0);
  const lastTickRef = useRef<number>(0);

  useEffect(() => {
    setStep(1);
    setPlaying(false);
  }, [log]);

  useEffect(() => {
    if (!playing) return undefined;
    const intervalMs = 1000 / (BASE_TICKS_PER_SEC * speed);

    const tick = (now: number) => {
      if (lastTickRef.current === 0) lastTickRef.current = now;
      accumRef.current += now - lastTickRef.current;
      lastTickRef.current = now;
      let nextStep = step;
      while (accumRef.current >= intervalMs) {
        accumRef.current -= intervalMs;
        nextStep += 1;
        if (nextStep > log.maxStep) { nextStep = log.maxStep; break; }
      }
      if (nextStep !== step) setStep(nextStep);
      if (nextStep >= log.maxStep) { setPlaying(false); return; }
      rafRef.current = requestAnimationFrame(tick);
    };

    lastTickRef.current = 0;
    accumRef.current = 0;
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    };
  }, [playing, speed, step, log.maxStep]);

  const currentRows = log.byStep.get(step) ?? [];
  const aliveCount  = currentRows.filter((r) => r.alive).length;

  const cellSize = useMemo(() => {
    const longer = Math.max(log.gridWidth, log.gridHeight);
    return Math.max(8, Math.floor(VIEWPORT_PX / longer));
  }, [log.gridWidth, log.gridHeight]);

  const gridPxWidth  = cellSize * log.gridWidth;
  const gridPxHeight = cellSize * log.gridHeight;

  const attackEventsAtStep: AttackEvent[] = useMemo(
    () => log.attackEventsByStep.get(step) ?? [],
    [log.attackEventsByStep, step],
  );

  const attackByAttacker = useMemo(() => {
    const map = new Map<number, AttackEvent>();
    for (const ev of attackEventsAtStep) map.set(ev.attacker, ev);
    return map;
  }, [attackEventsAtStep]);

  const ruleEventsAtStep: RuleEvent[] = useMemo(
    () => (log.ruleEventsByStep ? log.ruleEventsByStep.get(step) ?? [] : []),
    [log.ruleEventsByStep, step],
  );

  const ruleEventStepList = useMemo(() => {
    if (!log.ruleEventsByStep) return [] as number[];
    return [...log.ruleEventsByStep.keys()].sort((a, b) => a - b);
  }, [log.ruleEventsByStep]);

  const proposerAgentIds = useMemo(
    () => new Set(ruleEventsAtStep.map((ev) => ev.agent_id)),
    [ruleEventsAtStep],
  );

  const foodGrid  = log.foodByStep?.get(step);
  const foodCount = foodGrid
    ? foodGrid.reduce((s, v) => s + v, 0)
    : currentRows.find((r) => r.foodCount !== undefined)?.foodCount;

  const attacksThisStep = currentRows.filter(
    (r) => r.alive && r.action === ACTION_ATTACK,
  ).length;

  // Active game config extracted from any row at the current step.
  const currentConfig = useMemo(() => {
    const row = currentRows.find((r) => r.survivalTax !== undefined)
      ?? currentRows.find((r) => r.foodSpawnRate !== undefined)
      ?? currentRows[0];
    if (!row) return null;
    return {
      survivalTax:   row.survivalTax,
      foodSpawnRate: row.foodSpawnRate,
      attackDamage:  row.attackDamage,
      visionRange:   row.visionRange,
    };
  }, [currentRows]);

  const hasConfigData = currentConfig !== null && (
    currentConfig.survivalTax   !== undefined ||
    currentConfig.foodSpawnRate !== undefined ||
    currentConfig.attackDamage  !== undefined ||
    currentConfig.visionRange   !== undefined
  );

  const trailByAgent = useMemo(() => {
    const result = new Map<number, RawRow[]>();
    for (const agentId of log.agentIds) {
      const rows  = log.byAgent.get(agentId) ?? [];
      const trail: RawRow[] = [];
      for (let i = rows.length - 1; i >= 0; i -= 1) {
        const row = rows[i]!;
        if (row.step > step) continue;
        if (row.step < step - TRAIL_LENGTH) break;
        if (row.alive && row.y >= 0) trail.push(row);
        if (trail.length >= TRAIL_LENGTH + 1) break;
      }
      result.set(agentId, trail.reverse());
    }
    return result;
  }, [log, step]);

  return (
    <Card
      label="ROUND REPLAY"
      index="09"
      right={
        <span className={styles.headerRight}>
          {ruleEventsAtStep.length > 0 && (
            <span className={styles.headerRuleBadge}>
              RULE × {ruleEventsAtStep.length}
            </span>
          )}
          STEP <strong className={styles.headerStep}>{step}</strong> / {log.maxStep}
        </span>
      }
    >
      <div className={styles.layout}>
        {/* ──────────────────── SVG grid ──────────────────── */}
        <div className={styles.viewport}>
          <svg
            className={styles.grid}
            viewBox={`0 0 ${gridPxWidth} ${gridPxHeight}`}
            width={gridPxWidth}
            height={gridPxHeight}
            preserveAspectRatio="xMidYMid meet"
            role="img"
            aria-label={`Agents at step ${step}`}
          >
            <rect x={0} y={0} width={gridPxWidth} height={gridPxHeight} fill="var(--panel-deep)" />

            {Array.from({ length: log.gridWidth + 1 }).map((_, col) => (
              <line key={`v-${col}`}
                x1={col * cellSize} y1={0}
                x2={col * cellSize} y2={gridPxHeight}
                stroke="var(--grid-line)" strokeWidth={1} />
            ))}
            {Array.from({ length: log.gridHeight + 1 }).map((_, row) => (
              <line key={`h-${row}`}
                x1={0} y1={row * cellSize}
                x2={gridPxWidth} y2={row * cellSize}
                stroke="var(--grid-line)" strokeWidth={1} />
            ))}

            {foodGrid && foodGrid.map((val, idx) => {
              if (val === 0) return null;
              const row = Math.floor(idx / log.gridWidth);
              const col = idx % log.gridWidth;
              const cx  = col * cellSize + cellSize / 2;
              const cy  = row * cellSize + cellSize / 2;
              return (
                <circle key={`food-${idx}`} cx={cx} cy={cy}
                  r={Math.max(2, cellSize * 0.2)}
                  fill="var(--food)" opacity={0.85} />
              );
            })}

            {currentRows
              .filter((r) => r.alive && r.y >= 0 && r.action === ACTION_ATTACK)
              .map((r) => {
                const color  = agentColor(r.agentId);
                const y1Cell = Math.max(0, r.y - 1);
                const x1Cell = Math.max(0, r.x - 1);
                const y2Cell = Math.min(log.gridHeight - 1, r.y + 1);
                const x2Cell = Math.min(log.gridWidth  - 1, r.x + 1);
                return (
                  <rect key={`range-${r.agentId}`}
                    x={x1Cell * cellSize} y={y1Cell * cellSize}
                    width={(x2Cell - x1Cell + 1) * cellSize}
                    height={(y2Cell - y1Cell + 1) * cellSize}
                    fill={color} fillOpacity={0.09}
                    stroke={color} strokeOpacity={0.55}
                    strokeWidth={1.5} strokeDasharray="4 2" rx={3} />
                );
              })}

            {attackEventsAtStep.flatMap((atk) => {
              const ax = atk.attacker_pos[1] * cellSize + cellSize / 2;
              const ay = atk.attacker_pos[0] * cellSize + cellSize / 2;
              if (atk.hits.length === 0) {
                const r = Math.max(6, cellSize * 0.55);
                return [
                  <g key={`miss-${atk.attacker}`}>
                    <line x1={ax - r * 0.4} y1={ay - r * 0.4} x2={ax + r * 0.4} y2={ay + r * 0.4}
                      stroke="var(--text-muted)" strokeWidth={1.2} strokeLinecap="round" />
                    <line x1={ax - r * 0.4} y1={ay + r * 0.4} x2={ax + r * 0.4} y2={ay - r * 0.4}
                      stroke="var(--text-muted)" strokeWidth={1.2} strokeLinecap="round" />
                  </g>,
                ];
              }
              return atk.hits.map((hit, idx) => {
                const vx     = hit.pos[1] * cellSize + cellSize / 2;
                const vy     = hit.pos[0] * cellSize + cellSize / 2;
                const stroke = hit.killed ? 'var(--border)' : 'rgba(255, 61, 90, 0.55)';
                const dash   = hit.killed ? undefined : '4 3';
                const width  = hit.killed ? 2.4 : 1.6;
                return (
                  <g key={`atk-${atk.attacker}-${hit.id}-${idx}`}>
                    <line x1={ax} y1={ay} x2={vx} y2={vy}
                      stroke={stroke} strokeWidth={width}
                      strokeDasharray={dash} strokeLinecap="round" />
                    <circle cx={vx} cy={vy}
                      r={hit.killed ? Math.max(8, cellSize * 0.55) : Math.max(5, cellSize * 0.36)}
                      fill="none" stroke="var(--border)"
                      strokeWidth={hit.killed ? 2.4 : 1.4}
                      strokeOpacity={hit.killed ? 0.9 : 0.55} />
                    {hit.killed && (
                      <>
                        <line x1={vx - cellSize * 0.3} y1={vy - cellSize * 0.3}
                          x2={vx + cellSize * 0.3} y2={vy + cellSize * 0.3}
                          stroke="var(--border)" strokeWidth={2} strokeLinecap="round" />
                        <line x1={vx - cellSize * 0.3} y1={vy + cellSize * 0.3}
                          x2={vx + cellSize * 0.3} y2={vy - cellSize * 0.3}
                          stroke="var(--border)" strokeWidth={2} strokeLinecap="round" />
                      </>
                    )}
                  </g>
                );
              });
            })}

            {log.agentIds.flatMap((agentId) => {
              const trail = trailByAgent.get(agentId) ?? [];
              const color = agentColor(agentId);
              return trail.slice(0, -1).map((row, idx) => {
                const ageRatio = (idx + 1) / (trail.length + 1);
                const opacity  = 0.08 + ageRatio * 0.22;
                return (
                  <circle key={`trail-${agentId}-${row.step}`}
                    cx={row.x * cellSize + cellSize / 2}
                    cy={row.y * cellSize + cellSize / 2}
                    r={Math.max(2, cellSize * 0.18)}
                    fill={color} opacity={opacity} />
                );
              });
            })}

            {currentRows
              .filter((row) => row.alive && row.y >= 0)
              .map((row) => {
                const color       = agentColor(row.agentId);
                const cx          = row.x * cellSize + cellSize / 2;
                const cy          = row.y * cellSize + cellSize / 2;
                const r           = Math.max(5, cellSize * 0.42);
                const isProposing = proposerAgentIds.has(row.agentId);
                return (
                  <g key={`agent-${row.agentId}`}>
                    {isProposing && (
                      <>
                        <circle key={`pulse-${step}-${row.agentId}`}
                          cx={cx} cy={cy} r={r}
                          fill="none" stroke="var(--border)" strokeWidth={2}>
                          <animate attributeName="r" from={r * 0.9} to={r * 2.8}
                            dur="1.4s" repeatCount="indefinite" />
                          <animate attributeName="opacity" from="0.9" to="0"
                            dur="1.4s" repeatCount="indefinite" />
                        </circle>
                        <circle cx={cx} cy={cy} r={r + 5}
                          fill="none" stroke="var(--border)"
                          strokeOpacity={0.5} strokeDasharray="3 4" strokeWidth={1.5} />
                      </>
                    )}
                    <circle cx={cx} cy={cy} r={r + 2}
                      fill="none" stroke={color} strokeOpacity={0.55} strokeWidth={1.5} />
                    <circle cx={cx} cy={cy} r={r} fill={color} />
                    <text x={cx} y={cy + 1}
                      textAnchor="middle" dominantBaseline="middle"
                      fontFamily="var(--font-display)" fontWeight={900}
                      fontSize={Math.max(9, cellSize * 0.5)}
                      fill="var(--panel-deep)">
                      {row.agentId}
                    </text>
                  </g>
                );
              })}
          </svg>
        </div>

        {/* ──────────────────── Side panel ──────────────────── */}
        <aside className={styles.side}>
          <div className={styles.sideHead}>// AGENTS @ STEP {step}</div>
          <ul className={styles.agentList}>
            {log.agentIds.map((agentId) => {
              const row              = currentRows.find((r) => r.agentId === agentId);
              const color            = agentColor(agentId);
              const proposalForAgent = ruleEventsAtStep.find((ev) => ev.agent_id === agentId);

              if (!row) {
                return (
                  <li key={agentId} className={styles.agentRow} data-dead>
                    <span className={styles.agentDot} style={{ background: 'var(--text-muted)' }} />
                    <span className={styles.agentId}>#{agentId}</span>
                    <span className={styles.agentMeta}>no data</span>
                  </li>
                );
              }
              if (!row.alive) {
                return (
                  <li key={agentId} className={styles.agentRow} data-dead>
                    <span className={styles.agentDot} style={{ background: 'var(--text-muted)' }} />
                    <span className={styles.agentId}>#{agentId}</span>
                    <span className={styles.agentMeta}>DEAD</span>
                  </li>
                );
              }

              const isEating    = row.action === ACTION_EAT;
              const isAttacking = row.action === ACTION_ATTACK;
              const isProposing = row.action === ACTION_PROPOSE;
              const attackForAgent = attackByAttacker.get(agentId);
              const recvAttacks    = row.receivedAttackFrom ?? [];
              const dmgPerHit      = currentConfig?.attackDamage ?? 15;
              const totalRecvDmg   = recvAttacks.length * dmgPerHit;

              return (
                <li key={agentId}
                  className={styles.agentRow}
                  data-proposing={proposalForAgent ? 'true' : undefined}
                  data-attacking={isAttacking ? 'true' : undefined}
                >
                  <span className={styles.agentDot} style={{ background: color }} />
                  <span className={styles.agentId}>#{agentId}</span>
                  <span className={styles.agentMeta}>
                    E: {row.energy}
                  </span>

                  <span className={styles.agentAction}>
                    {ACTION_GLYPHS[row.action ?? -1] ?? '·'}{' '}
                    {actionLabel(row.action)}
                  </span>

                  {/* Eat result */}
                  {isEating && (
                    <span className={styles.eatDetail} data-miss={row.reward <= 0 ? 'true' : 'false'}>
                      {row.reward > 0
                        ? `EAT  ${fmtReward(row.reward)}`
                        : 'EAT · MISS'}
                    </span>
                  )}

                  {/* Received damage */}
                  {recvAttacks.length > 0 && (
                    <span className={styles.recvDetail}>
                      {`Damaged ${totalRecvDmg}  ·  ${recvAttacks.map((id) => `#${id}`).join(' ')}`}
                    </span>
                  )}

                  {/* Rule proposal — always shown when action=PROPOSE */}
                  {isProposing && (
                    <span className={styles.rulePayload}
                      data-invalid={!proposalForAgent ? 'true' : undefined}>
                      {proposalForAgent?.proposal ? (
                        /* valid propose + sidecar data: show parameter → value */
                        <span className={styles.ruleParamLine}>
                          {formatProposal(proposalForAgent.proposal)}
                        </span>
                      ) : proposalForAgent ? (
                        /* valid propose but no payload (no sidecar loaded) */
                        <span className={styles.ruleParamLine}>RULE PROPOSED</span>
                      ) : (
                        /* invalid: energy < propose_threshold */
                        <span className={styles.ruleParamLine}>
                          PROPOSE · INVALID  ·  E &lt; {log.proposeThreshold}
                        </span>
                      )}
                      {proposalForAgent?.accepted != null && (
                        <span className={styles.ruleVerdict}
                          data-ok={String(proposalForAgent.accepted)}>
                          {proposalForAgent.accepted ? 'ACCEPTED' : 'REJECTED'}
                        </span>
                      )}
                      {proposalForAgent?.accepted === false && proposalForAgent.reason && (
                        <span className={styles.ruleReason}>
                          {proposalForAgent.reason}
                        </span>
                      )}
                    </span>
                  )}

                  {/* Attack detail */}
                  {isAttacking && (
                    <span className={styles.attackPayload}
                      data-miss={!attackForAgent || attackForAgent.hits.length === 0}>
                      {!attackForAgent || attackForAgent.hits.length === 0 ? (
                        <span className={styles.attackLine}>ATTACK · NO TARGET</span>
                      ) : (
                        <span className={styles.attackLine}>
                          ATTACK →{' '}
                          {attackForAgent.hits.map((hit) => (
                            <span key={hit.id} className={styles.victimChip}
                              data-killed={hit.killed}
                              style={{ ['--victim-color' as string]: agentColor(hit.id) }}
                            >
                              <span className={styles.victimDot}
                                style={{ background: agentColor(hit.id) }} />
                              #{hit.id}
                              {hit.killed && (
                                <span className={styles.killedTag}>KILLED</span>
                              )}
                            </span>
                          ))}
                        </span>
                      )}
                    </span>
                  )}
                </li>
              );
            })}
          </ul>

          {/* Active rules */}
          {hasConfigData && (
            <div className={styles.rulesSection}>
              <div className={styles.rulesSectionHead}>
                <span>// ACTIVE RULES</span>
                {ruleEventsAtStep.length > 0 && (
                  <span className={styles.ruleChangedBadge}>CHANGED</span>
                )}
              </div>
              {currentConfig?.survivalTax !== undefined && (
                <div className={styles.ruleItem}>
                  <span className={styles.ruleKey}>TAX</span>
                  <span className={styles.ruleVal}>{currentConfig.survivalTax} / step</span>
                </div>
              )}
              {currentConfig?.foodSpawnRate !== undefined && (
                <div className={styles.ruleItem}>
                  <span className={styles.ruleKey}>FOOD RATE</span>
                  <span className={styles.ruleVal}>
                    {(currentConfig.foodSpawnRate * 100).toFixed(1)}%
                  </span>
                </div>
              )}
              {currentConfig?.attackDamage !== undefined && (
                <div className={styles.ruleItem}>
                  <span className={styles.ruleKey}>ATK DMG</span>
                  <span className={styles.ruleVal}>{currentConfig.attackDamage}</span>
                </div>
              )}
              {currentConfig?.visionRange !== undefined && (
                <div className={styles.ruleItem}>
                  <span className={styles.ruleKey}>VISION</span>
                  <span className={styles.ruleVal}>{currentConfig.visionRange}</span>
                </div>
              )}
            </div>
          )}

          <div className={styles.sideStats}>
            <div className={styles.statRow}>
              <span className={styles.statLabel}>ALIVE</span>
              <span className={styles.statValue}>{aliveCount}</span>
            </div>
            <div className={styles.statRow}>
              <span className={styles.statLabel}>FOOD</span>
              <span className={styles.statValue}>
                {foodCount !== undefined ? foodCount : '—'}
              </span>
            </div>
            <div className={styles.statRow}>
              <span className={styles.statLabel}>ATTACKS</span>
              <span className={styles.statValue}>{attacksThisStep}</span>
            </div>
            <div className={styles.statRow}>
              <span className={styles.statLabel}>GRID</span>
              <span className={styles.statValue}>{log.gridHeight}×{log.gridWidth}</span>
            </div>
          </div>
        </aside>
      </div>

      {/* Controls */}
      <div className={styles.controls}>
        <button type="button" className={styles.playBtn}
          onClick={() => {
            if (step >= log.maxStep) setStep(1);
            setPlaying((p) => !p);
          }}
          aria-label={playing ? 'Pause' : 'Play'}
        >
          {playing ? '❚❚ PAUSE' : '▶  PLAY'}
        </button>

        <div className={styles.speedGroup}>
          <span className={styles.speedLabel}>SPEED</span>
          {SPEEDS.map((s) => (
            <button key={s} type="button" className={styles.speedBtn}
              data-active={s === speed} onClick={() => setSpeed(s)}>
              {s}×
            </button>
          ))}
        </div>

        <div className={styles.sliderWrap}>
          <input type="range" min={1} max={log.maxStep} value={step}
            onChange={(e) => setStep(clamp(Number(e.target.value), 1, log.maxStep))}
            className={styles.slider}
            style={{ ['--progress' as string]: `${(step / Math.max(1, log.maxStep)) * 100}%` }} />
          {ruleEventStepList.length > 0 && (
            <div className={styles.tickLayer} aria-hidden>
              {ruleEventStepList.map((eventStep) => {
                const pct = (eventStep / Math.max(1, log.maxStep)) * 100;
                return (
                  <button key={eventStep} type="button" className={styles.tick}
                    style={{ left: `${pct}%` }}
                    title={`Jump to rule event @ step ${eventStep}`}
                    onClick={() => setStep(eventStep)} />
                );
              })}
            </div>
          )}
        </div>

        <input type="number" min={1} max={log.maxStep} value={step}
          onChange={(e) => setStep(clamp(Number(e.target.value || 1), 1, log.maxStep))}
          className={styles.numberInput} />
      </div>

      <p className={styles.note}>
        Dashed box = 3×3 attack range (Chebyshev-1). Solid line = hit · dashed = attack miss.
        {log.foodByStep ? ' Green dots = food (from world.json).' : ' Food count from CSV — drop world.json for grid overlay.'}
        {' '}Σ = cumulative reward. Step badge = reward delta this step.
      </p>
    </Card>
  );
}
