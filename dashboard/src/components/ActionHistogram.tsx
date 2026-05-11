/**
 * ActionHistogram — small-multiples panel showing how each agent
 * distributed its 7 actions across the round.
 *
 * Horizontal bars are stroked in the agent's palette colour. Each
 * panel header carries the agent dot, id, total action count, and
 * an alive/dead chip.
 */
import { Card } from './Card';
import { agentColor } from '../lib/agentColors';
import { ACTION_GLYPHS, ACTION_LABELS, N_ACTIONS } from '../lib/actionLabels';
import type { ParsedLog } from '../types';
import styles from './ActionHistogram.module.css';

export interface ActionHistogramProps {
  log: ParsedLog;
}

export function ActionHistogram({ log }: ActionHistogramProps) {
  return (
    <Card label="ACTION DISTRIBUTION" index="07" right={<span>per agent</span>}>
      <div className={styles.grid}>
        {log.agentIds.map((agentId) => {
          const counts =
            log.actionCountsByAgent.get(agentId) ?? new Array<number>(N_ACTIONS).fill(0);
          const total = counts.reduce((acc, c) => acc + c, 0);
          const max = Math.max(1, ...counts);
          const alive = log.finalAlive.includes(agentId);
          const color = agentColor(agentId);

          return (
            <div
              key={agentId}
              className={styles.panel}
              data-dead={!alive}
            >
              <div className={styles.panelHead}>
                <span
                  className={styles.dot}
                  style={{ background: alive ? color : 'var(--text-muted)' }}
                />
                <span className={styles.agentId}>#{agentId}</span>
                <span className={styles.totalLabel}>·</span>
                <span className={styles.total}>{total}</span>
                <span
                  className={styles.statusChip}
                  data-alive={alive}
                >
                  {alive ? 'ALIVE' : 'DEAD'}
                </span>
              </div>
              <ul className={styles.bars}>
                {counts.map((count, idx) => {
                  const width = (count / max) * 100;
                  return (
                    <li key={idx} className={styles.barRow}>
                      <span className={styles.barGlyph}>{ACTION_GLYPHS[idx]}</span>
                      <span className={styles.barLabel}>{ACTION_LABELS[idx]}</span>
                      <div className={styles.barTrack}>
                        <div
                          className={styles.barFill}
                          style={{
                            width: `${width}%`,
                            background: alive ? color : 'var(--text-muted)',
                          }}
                        />
                      </div>
                      <span className={styles.barCount}>{count}</span>
                    </li>
                  );
                })}
              </ul>
            </div>
          );
        })}
      </div>
    </Card>
  );
}
