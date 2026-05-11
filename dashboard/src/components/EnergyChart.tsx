/**
 * EnergyChart — multi-line timeline of each agent's energy across the
 * round. When an agent dies the line stops on its last alive step
 * rather than dragging through the sentinel `-1` position values.
 *
 * Tooltip lists alive agents at the hovered step sorted by energy
 * descending so the leaderboard reads naturally.
 */
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { TooltipProps } from 'recharts';
import type { NameType, ValueType } from 'recharts/types/component/DefaultTooltipContent';

import { Card } from './Card';
import { agentColor } from '../lib/agentColors';
import type { ParsedLog } from '../types';
import styles from './EnergyChart.module.css';

export interface EnergyChartProps {
  log: ParsedLog;
}

interface EnergyPoint {
  step: number;
  [key: `a${number}`]: number | null;
}

function buildSeries(log: ParsedLog): EnergyPoint[] {
  const series: EnergyPoint[] = log.steps.map((step) => ({ step }));
  const indexByStep = new Map<number, EnergyPoint>();
  series.forEach((point) => indexByStep.set(point.step, point));

  for (const agentId of log.agentIds) {
    const rows = log.byAgent.get(agentId) ?? [];
    for (const row of rows) {
      const point = indexByStep.get(row.step);
      if (!point) continue;
      // Stop the line on death: emit `null` so Recharts breaks the
      // segment. Using -1 would drag the curve off-axis.
      point[`a${agentId}`] = row.alive ? row.energy : null;
    }
  }
  return series;
}

function EnergyTooltip({
  active,
  payload,
  label,
}: TooltipProps<ValueType, NameType>) {
  if (!active || !payload || payload.length === 0) return null;

  const entries = payload
    .filter((p) => p.value != null)
    .map((p) => {
      const agentId = Number((p.dataKey as string).slice(1));
      return {
        agentId,
        value: Number(p.value),
        color: typeof p.stroke === 'string' ? p.stroke : agentColor(agentId),
      };
    })
    .sort((a, b) => b.value - a.value);

  return (
    <div className={styles.tooltip}>
      <div className={styles.tooltipHead}>
        <span className={styles.tooltipLabel}>STEP</span>
        <span className={styles.tooltipValue}>{label}</span>
      </div>
      <div className={styles.tooltipRows}>
        {entries.map((entry) => (
          <div key={entry.agentId} className={styles.tooltipRow}>
            <span
              className={styles.tooltipDot}
              style={{ background: entry.color }}
            />
            <span className={styles.tooltipAgent}>#{entry.agentId}</span>
            <span className={styles.tooltipEnergy}>{entry.value}</span>
          </div>
        ))}
        {entries.length === 0 && (
          <div className={styles.tooltipEmpty}>NO LIVE AGENTS</div>
        )}
      </div>
    </div>
  );
}

export function EnergyChart({ log }: EnergyChartProps) {
  const data = buildSeries(log);

  return (
    <Card
      label="ENERGY TIMELINE"
      index="05"
      right={<span>POINTS · {log.maxStep}</span>}
    >
      <div className={styles.chartWrap}>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={data} margin={{ top: 12, right: 12, bottom: 4, left: 0 }}>
            <CartesianGrid stroke="var(--grid-line)" strokeDasharray="2 4" vertical={false} />
            <XAxis
              dataKey="step"
              stroke="var(--text-muted)"
              tickLine={false}
              axisLine={{ stroke: 'var(--divider)' }}
              tick={{ fontSize: 10 }}
            />
            <YAxis
              stroke="var(--text-muted)"
              tickLine={false}
              axisLine={{ stroke: 'var(--divider)' }}
              tick={{ fontSize: 10 }}
              width={40}
            />
            <Tooltip
              content={<EnergyTooltip />}
              cursor={{ stroke: 'var(--border)', strokeDasharray: '3 4' }}
            />
            {log.agentIds.map((agentId) => (
              <Line
                key={agentId}
                type="monotone"
                dataKey={`a${agentId}`}
                stroke={agentColor(agentId)}
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
                connectNulls={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div className={styles.legend}>
        {log.agentIds.map((id) => (
          <span key={id} className={styles.legendItem}>
            <span
              className={styles.legendDot}
              style={{ background: agentColor(id) }}
            />
            #{id}
          </span>
        ))}
      </div>
    </Card>
  );
}
