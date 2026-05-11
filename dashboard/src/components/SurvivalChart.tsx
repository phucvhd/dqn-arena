/**
 * SurvivalChart — Kaplan-Meier-style descending step curve of how many
 * agents remain alive at each step. A pink reference line near the
 * right edge marks where the round ended.
 */
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { TooltipProps } from 'recharts';
import type { NameType, ValueType } from 'recharts/types/component/DefaultTooltipContent';

import { Card } from './Card';
import type { ParsedLog } from '../types';
import styles from './SurvivalChart.module.css';

export interface SurvivalChartProps {
  log: ParsedLog;
}

function SurvivalTooltip({ active, payload, label }: TooltipProps<ValueType, NameType>) {
  if (!active || !payload || payload.length === 0) return null;
  const value = payload[0]?.value;
  return (
    <div className={styles.tooltip}>
      <div className={styles.tipRow}>
        <span className={styles.tipKey}>STEP</span>
        <span className={styles.tipValue}>{label}</span>
      </div>
      <div className={styles.tipRow}>
        <span className={styles.tipKey}>ALIVE</span>
        <span className={styles.tipValue} style={{ color: 'var(--border)' }}>
          {value}
        </span>
      </div>
    </div>
  );
}

export function SurvivalChart({ log }: SurvivalChartProps) {
  const total = log.agentIds.length;

  return (
    <Card
      label="SURVIVAL CURVE"
      index="06"
      right={<span>{total} → {log.finalAlive.length}</span>}
    >
      <div className={styles.chartWrap}>
        <ResponsiveContainer width="100%" height={300}>
          <AreaChart
            data={log.aliveOverTime}
            margin={{ top: 12, right: 16, bottom: 4, left: 0 }}
          >
            <defs>
              <linearGradient id="survivalFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--border)" stopOpacity={0.45} />
                <stop offset="100%" stopColor="var(--border)" stopOpacity={0.05} />
              </linearGradient>
            </defs>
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
              width={32}
              allowDecimals={false}
              domain={[0, total]}
            />
            <Tooltip
              content={<SurvivalTooltip />}
              cursor={{ stroke: 'var(--border)', strokeDasharray: '3 4' }}
            />
            <Area
              type="stepAfter"
              dataKey="alive"
              stroke="var(--border)"
              strokeWidth={2}
              fill="url(#survivalFill)"
              isAnimationActive={false}
            />
            <ReferenceLine
              x={log.maxStep}
              stroke="var(--border)"
              strokeDasharray="3 3"
              label={{
                value: 'ROUND END',
                position: 'insideTopRight',
                fill: 'var(--border)',
                fontSize: 9,
                fontFamily: 'var(--font-mono)',
              }}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className={styles.footnote}>
        FINAL ALIVE&nbsp;
        <span className={styles.footnoteMono}>
          {log.finalAlive.length === 0
            ? 'EXTINCTION EVENT'
            : log.finalAlive.map((id) => `#${id}`).join(' · ')}
        </span>
      </div>
    </Card>
  );
}
