/**
 * RuleTimeline — scatter chart of rule-proposal events across the round.
 *
 * Layout: each agent occupies a horizontal swim lane on the Y axis; the X
 * axis is the step number.  A filled dot marks an accepted proposal; a
 * hollow ring marks a rejected one.  Hovering a dot shows a tooltip with
 * the parameter name, proposed value, and Arbiter reason.
 *
 * A "dominant agent" badge appears when one agent accounts for ≥ 60 % of
 * all accepted proposals — the closest the dashboard gets to naming a
 * dictator.
 *
 * If `log.ruleEventsByStep` is absent the card renders an empty-state
 * message (governance was never triggered, or the sidecar JSON was not
 * loaded).
 */
import { useEffect, useRef, useState } from 'react';

import { Card } from './Card';
import { agentColor } from '../lib/agentColors';
import type { ParsedLog, RuleEvent } from '../types';
import styles from './RuleTimeline.module.css';

// ---------------------------------------------------------------------------
// Layout constants
// ---------------------------------------------------------------------------
const LANE_H    = 46;   // px per agent swim lane
const PAD_TOP   = 8;    // above first lane
const PAD_BTM   = 36;   // below last lane (x-axis ticks)
const PAD_LEFT  = 64;   // agent labels
const PAD_RIGHT = 20;

const DOT_R_ACCEPTED = 6;
const DOT_R_REJECTED = 5;

// ---------------------------------------------------------------------------
// Data helpers
// ---------------------------------------------------------------------------

interface FlatEvent extends RuleEvent {
  agentIndex: number;   // index into sorted agentIds
}

function buildFlatEvents(log: ParsedLog): FlatEvent[] {
  if (!log.ruleEventsByStep) return [];
  const agentIndex = new Map(log.agentIds.map((id, i) => [id, i]));
  const out: FlatEvent[] = [];
  for (const stepEvents of log.ruleEventsByStep.values()) {
    for (const ev of stepEvents) {
      out.push({ ...ev, agentIndex: agentIndex.get(ev.agent_id) ?? 0 });
    }
  }
  return out.sort((a, b) => a.step - b.step);
}

interface AgentStats { proposals: number; accepted: number }

function computeStats(events: FlatEvent[], agentIds: number[]): Map<number, AgentStats> {
  const map = new Map<number, AgentStats>(agentIds.map((id) => [id, { proposals: 0, accepted: 0 }]));
  for (const ev of events) {
    const s = map.get(ev.agent_id);
    if (!s) continue;
    s.proposals += 1;
    if (ev.accepted === true) s.accepted += 1;
  }
  return map;
}

// ---------------------------------------------------------------------------
// Tooltip
// ---------------------------------------------------------------------------

interface TipState {
  svgX: number;
  svgY: number;
  containerX: number;
  containerY: number;
  event: FlatEvent;
}

function Tooltip({ tip }: { tip: TipState }) {
  const color = agentColor(tip.event.agent_id);
  const accepted = tip.event.accepted === true;
  const param   = tip.event.proposal?.parameter ?? null;
  const newVal  = tip.event.proposal?.new_value  ?? null;

  return (
    <div
      className={styles.tooltip}
      style={{
        left: tip.containerX,
        top:  tip.containerY,
      }}
    >
      <div className={styles.tipHeader}>
        <span className={styles.tipDot} style={{ background: color }} />
        <span className={styles.tipAgent}>AGENT #{tip.event.agent_id}</span>
        <span
          className={styles.tipVerdict}
          data-accepted={accepted}
        >
          {accepted ? 'ACCEPTED' : 'REJECTED'}
        </span>
      </div>
      <div className={styles.tipRows}>
        <div className={styles.tipRow}>
          <span className={styles.tipKey}>STEP</span>
          <span className={styles.tipVal}>{tip.event.step}</span>
        </div>
        {param !== null && (
          <div className={styles.tipRow}>
            <span className={styles.tipKey}>PARAM</span>
            <span className={styles.tipVal}>{param}</span>
          </div>
        )}
        {newVal !== null && (
          <div className={styles.tipRow}>
            <span className={styles.tipKey}>VALUE</span>
            <span className={styles.tipVal}>{newVal}</span>
          </div>
        )}
        {tip.event.reason && (
          <div className={styles.tipRow}>
            <span className={styles.tipKey}>REASON</span>
            <span className={`${styles.tipVal} ${styles.tipReason}`}>{tip.event.reason}</span>
          </div>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// SVG chart
// ---------------------------------------------------------------------------

interface ChartProps {
  events: FlatEvent[];
  agentIds: number[];
  maxStep: number;
  width: number;
}

function Chart({ events, agentIds, maxStep, width }: ChartProps) {
  const [tip, setTip] = useState<TipState | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const n      = agentIds.length;
  const h      = PAD_TOP + n * LANE_H + PAD_BTM;
  const chartW = Math.max(1, width - PAD_LEFT - PAD_RIGHT);

  const xScale = (step: number) => PAD_LEFT + (step / Math.max(1, maxStep)) * chartW;
  const yCenter = (idx: number) => PAD_TOP + idx * LANE_H + LANE_H / 2;

  // X-axis tick count based on available width
  const nTicks  = Math.min(10, Math.max(4, Math.floor(chartW / 80)));
  const tickSteps = Array.from({ length: nTicks + 1 }, (_, i) =>
    Math.round((i / nTicks) * maxStep)
  );

  function handleEnter(_ev: React.MouseEvent<SVGCircleElement>, flat: FlatEvent) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect   = svg.getBoundingClientRect();
    const svgX   = xScale(flat.step);
    const svgY   = yCenter(flat.agentIndex);
    // Convert SVG logical coords to container-relative px (SVG scales to fill)
    const scaleX = rect.width  / width;
    const scaleY = rect.height / h;
    const cx = rect.left + svgX * scaleX;
    const cy = rect.top  + svgY * scaleY;
    // Position tooltip relative to the SVG container's parent (position:relative)
    const parent = svg.parentElement?.getBoundingClientRect();
    const pLeft  = parent?.left ?? 0;
    const pTop   = parent?.top  ?? 0;
    setTip({
      svgX, svgY,
      containerX: cx - pLeft + 14,
      containerY: cy - pTop  - 16,
      event: flat,
    });
  }

  return (
    <div className={styles.svgWrap} style={{ position: 'relative' }}>
      <svg
        ref={svgRef}
        width={width}
        height={h}
        viewBox={`0 0 ${width} ${h}`}
        className={styles.svg}
        onMouseLeave={() => setTip(null)}
      >
        {/* lane bands */}
        {agentIds.map((id, idx) => (
          <rect
            key={id}
            x={PAD_LEFT}
            y={PAD_TOP + idx * LANE_H}
            width={chartW}
            height={LANE_H}
            fill={idx % 2 === 0 ? 'rgba(255,255,255,0.015)' : 'transparent'}
          />
        ))}

        {/* horizontal lane dividers */}
        {agentIds.map((_, idx) => (
          <line
            key={idx}
            x1={PAD_LEFT} y1={PAD_TOP + idx * LANE_H}
            x2={PAD_LEFT + chartW} y2={PAD_TOP + idx * LANE_H}
            stroke="var(--divider)"
            strokeWidth={0.5}
          />
        ))}
        <line
          x1={PAD_LEFT} y1={PAD_TOP + n * LANE_H}
          x2={PAD_LEFT + chartW} y2={PAD_TOP + n * LANE_H}
          stroke="var(--divider)"
          strokeWidth={0.5}
        />

        {/* agent labels */}
        {agentIds.map((id, idx) => (
          <g key={id}>
            <circle
              cx={14}
              cy={yCenter(idx)}
              r={5}
              fill={agentColor(id)}
            />
            <text
              x={24}
              y={yCenter(idx)}
              dominantBaseline="middle"
              fill="var(--text-dim)"
              fontFamily="var(--font-mono)"
              fontSize={11}
            >
              #{id}
            </text>
          </g>
        ))}

        {/* X-axis ticks */}
        {tickSteps.map((s) => {
          const tx = xScale(s);
          return (
            <g key={s}>
              <line
                x1={tx} y1={PAD_TOP + n * LANE_H}
                x2={tx} y2={PAD_TOP + n * LANE_H + 5}
                stroke="var(--text-muted)"
                strokeWidth={0.5}
              />
              <text
                x={tx}
                y={PAD_TOP + n * LANE_H + 16}
                textAnchor="middle"
                fill="var(--text-muted)"
                fontFamily="var(--font-mono)"
                fontSize={10}
              >
                {s}
              </text>
            </g>
          );
        })}
        <text
          x={PAD_LEFT + chartW / 2}
          y={h - 4}
          textAnchor="middle"
          fill="var(--text-muted)"
          fontFamily="var(--font-mono)"
          fontSize={9}
          letterSpacing="0.1em"
        >
          STEP
        </text>

        {/* event dots */}
        {events.map((ev, i) => {
          const cx     = xScale(ev.step);
          const cy     = yCenter(ev.agentIndex);
          const color  = agentColor(ev.agent_id);
          const accepted = ev.accepted === true;
          return accepted ? (
            <circle
              key={i}
              cx={cx} cy={cy}
              r={DOT_R_ACCEPTED}
              fill={color}
              style={{ filter: `drop-shadow(0 0 4px ${color}80)`, cursor: 'pointer' }}
              onMouseEnter={(e) => handleEnter(e, ev)}
            />
          ) : (
            <circle
              key={i}
              cx={cx} cy={cy}
              r={DOT_R_REJECTED}
              fill="none"
              stroke={color}
              strokeWidth={1.5}
              opacity={0.45}
              style={{ cursor: 'pointer' }}
              onMouseEnter={(e) => handleEnter(e, ev)}
            />
          );
        })}
      </svg>

      {tip && <Tooltip tip={tip} />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

export interface RuleTimelineProps {
  log: ParsedLog;
}

export function RuleTimeline({ log }: RuleTimelineProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(760);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      if (entry?.contentRect.width) setWidth(entry.contentRect.width);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const events = buildFlatEvents(log);
  const stats  = computeStats(events, log.agentIds);

  const totalProposals = events.length;
  const totalAccepted  = events.filter((e) => e.accepted === true).length;

  // Dominant agent: ≥ 60 % of all accepted proposals
  let dominantId: number | null = null;
  if (totalAccepted > 0) {
    for (const [id, s] of stats) {
      if (s.accepted / totalAccepted >= 0.6) { dominantId = id; break; }
    }
  }

  const rightBadge = totalProposals > 0 ? (
    <span className={styles.headerStats}>
      <span className={styles.stat}>{totalProposals} PROPOSALS</span>
      <span className={styles.statSep}>·</span>
      <span className={styles.stat}>{totalAccepted} ACCEPTED</span>
      {dominantId !== null && (
        <>
          <span className={styles.statSep}>·</span>
          <span
            className={styles.dictatorBadge}
            style={{ '--badge-color': agentColor(dominantId) } as React.CSSProperties}
          >
            DOMINANT&nbsp;#{dominantId}
          </span>
        </>
      )}
    </span>
  ) : null;

  return (
    <Card label="RULE TIMELINE" index="08" right={rightBadge}>
      {totalProposals === 0 ? (
        <div className={styles.empty}>
          <span className={styles.emptyIcon}>⊘</span>
          <span className={styles.emptyText}>
            GOVERNANCE SILENT — NO RULE PROPOSALS THIS ROUND
          </span>
          <span className={styles.emptyHint}>
            Load the .world.json sidecar for richer proposal data
          </span>
        </div>
      ) : (
        <div ref={containerRef} className={styles.chartContainer}>
          <Chart
            events={events}
            agentIds={log.agentIds}
            maxStep={log.maxStep}
            width={width}
          />
          <div className={styles.legend}>
            <span className={styles.legendItem}>
              <svg width={14} height={14} className={styles.legendDot}>
                <circle cx={7} cy={7} r={5} fill="var(--text-dim)" />
              </svg>
              ACCEPTED
            </span>
            <span className={styles.legendItem}>
              <svg width={14} height={14} className={styles.legendDot}>
                <circle cx={7} cy={7} r={4} fill="none" stroke="var(--text-dim)" strokeWidth={1.5} />
              </svg>
              REJECTED
            </span>
            <span className={styles.legendSep} />
            {log.agentIds.map((id) => {
              const s = stats.get(id)!;
              return (
                <span key={id} className={styles.legendItem}>
                  <svg width={10} height={10} className={styles.legendDot}>
                    <circle cx={5} cy={5} r={4} fill={agentColor(id)} />
                  </svg>
                  <span style={{ color: agentColor(id) }}>#{id}</span>
                  <span className={styles.legendCount}>{s.proposals}p / {s.accepted}a</span>
                </span>
              );
            })}
          </div>
        </div>
      )}
    </Card>
  );
}
