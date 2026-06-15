/**
 * TrainingPanel — DQN hyperparameter readout, displayed below the round replay.
 *
 * Shows the training configuration that was in effect when the round was
 * recorded. Present only when the .world.json sidecar contains a
 * `training_config` block (written by the Trainer since Phase 3).
 *
 * Params are grouped into four logical sections: Optimiser, Replay Buffer,
 * Target Network, and Epsilon schedule — mirroring the TrainingConfig
 * dataclass layout.
 */
import { Card } from './Card';
import type { TrainingConfig } from '../types';
import styles from './TrainingPanel.module.css';

export interface TrainingPanelProps {
  config: TrainingConfig;
}

function fmtLr(v: number): string {
  // 0.0001 → "1.0e-4", preserving significant figures.
  if (v === 0) return '0';
  const exp  = Math.floor(Math.log10(Math.abs(v)));
  const mant = v / Math.pow(10, exp);
  return `${mant.toFixed(1)}e${exp}`;
}

interface ParamCell {
  label: string;
  value: string;
  dim?: boolean;
}

interface Group {
  heading: string;
  cells: ParamCell[];
}

export function TrainingPanel({ config }: TrainingPanelProps) {
  const groups: Group[] = [
    {
      heading: 'OPTIMISER',
      cells: [
        { label: 'LEARNING RATE', value: fmtLr(config.learning_rate) },
        { label: 'GAMMA  γ',      value: config.gamma.toFixed(2) },
      ],
    },
    {
      heading: 'REPLAY BUFFER',
      cells: [
        { label: 'BATCH SIZE',  value: config.batch_size.toLocaleString() },
        { label: 'CAPACITY',    value: config.buffer_capacity.toLocaleString() },
        { label: 'MIN FILL',    value: config.min_buffer.toLocaleString() },
      ],
    },
    {
      heading: 'TARGET NET',
      cells: [
        {
          label: 'SYNC INTERVAL',
          value: `${config.target_update_interval.toLocaleString()}`,
          dim:   false,
        },
      ],
    },
    {
      heading: 'EXPLORATION  ε',
      cells: [
        { label: 'ε START', value: config.epsilon_start.toFixed(2) },
        { label: 'ε MIN',   value: config.epsilon_min.toFixed(2) },
        { label: 'ε DECAY', value: `${config.epsilon_decay.toFixed(3)}×` },
      ],
    },
  ];

  return (
    <Card label="DQN TRAINING CONFIG" index="10">
      <div className={styles.groups}>
        {groups.map((group) => (
          <div key={group.heading} className={styles.group}>
            <div className={styles.groupHeading}>{group.heading}</div>
            <div className={styles.cells}>
              {group.cells.map((cell) => (
                <div key={cell.label} className={styles.cell}>
                  <span className={styles.cellLabel}>{cell.label}</span>
                  <span className={styles.cellValue}>{cell.value}</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}
