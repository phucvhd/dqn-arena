/**
 * SummaryCards — four KPI tiles summarising the loaded round.
 *
 * Each tile shares the Card visual language. The WINNER tile colours
 * its value with the survivor's agent palette colour to anchor the
 * eye; the other tiles use the default white-on-pink-border style.
 */
import { Card } from './Card';
import { agentColor } from '../lib/agentColors';
import type { ParsedLog } from '../types';
import styles from './SummaryCards.module.css';

export interface SummaryCardsProps {
  log: ParsedLog;
}

function describeWinner(finalAlive: number[]):
  | { label: string; color: string; mono?: string }
  | null {
  if (finalAlive.length === 1) {
    const id = finalAlive[0]!;
    return { label: `AGENT #${id}`, color: agentColor(id) };
  }
  if (finalAlive.length === 0) {
    return { label: 'NO SURVIVOR', color: 'var(--text-muted)', mono: 'extinction' };
  }
  return {
    label: 'TIE',
    color: 'var(--text-dim)',
    mono: `${finalAlive.length} alive`,
  };
}

export function SummaryCards({ log }: SummaryCardsProps) {
  const winner = describeWinner(log.finalAlive);
  const totalAgents = log.agentIds.length;
  const survivors = log.finalAlive.length;

  return (
    <div className={styles.grid}>
      <Card label="TOTAL STEPS" index="01">
        <div className={styles.metric}>
          <div className={styles.value}>{log.maxStep.toLocaleString()}</div>
          <div className={styles.unit}>STEPS</div>
        </div>
        <div className={styles.subline}>
          GRID&nbsp;<span className={styles.mono}>{log.gridHeight}×{log.gridWidth}</span>
        </div>
      </Card>

      <Card label="AGENTS" index="02">
        <div className={styles.metric}>
          <div className={styles.value}>
            <span style={{ color: 'var(--text)' }}>{survivors}</span>
            <span className={styles.slash}>/</span>
            <span className={styles.muted}>{totalAgents}</span>
          </div>
          <div className={styles.unit}>ALIVE / TOTAL</div>
        </div>
        <div className={styles.subline}>
          {log.agentIds.map((id) => (
            <span
              key={id}
              className={styles.agentChip}
              style={{ '--chip-color': agentColor(id) } as React.CSSProperties}
              title={`Agent #${id} ${log.finalAlive.includes(id) ? 'alive' : 'dead'}`}
              data-dead={!log.finalAlive.includes(id)}
            >
              {id}
            </span>
          ))}
        </div>
      </Card>

      <Card label="WINNER" index="03" accent={winner?.color}>
        <div className={styles.metric}>
          <div
            className={styles.value}
            style={{ color: winner?.color ?? 'var(--text-dim)' }}
          >
            {winner?.label ?? '—'}
          </div>
          <div className={styles.unit}>
            {winner?.mono ?? 'LAST AGENT STANDING'}
          </div>
        </div>
        <div className={styles.subline}>
          DETERMINED AT STEP <span className={styles.mono}>{log.maxStep}</span>
        </div>
      </Card>

      <Card label="TOTAL KILLS" index="04">
        <div className={styles.metric}>
          <div className={styles.value}>{log.totalKills}</div>
          <div className={styles.unit}>VICTIMS</div>
        </div>
        <div className={styles.subline}>
          ELIMINATIONS&nbsp;
          <span className={styles.mono}>
            {log.totalKills} / {totalAgents - survivors} DEATHS
          </span>
        </div>
      </Card>
    </div>
  );
}
