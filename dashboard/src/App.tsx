/**
 * App — top-level state machine.
 *
 * Empty state → DropZone. Loaded state → dashboard with optional round
 * selector tab strip (shown when more than one CSV was dropped).
 */
import { useState } from 'react';

import type { LogEntry } from './components/DropZone';
import { DropZone } from './components/DropZone';
import { Header } from './components/Header';
import { SummaryCards } from './components/SummaryCards';
import { EnergyChart } from './components/EnergyChart';
import { SurvivalChart } from './components/SurvivalChart';
import { ActionHistogram } from './components/ActionHistogram';
import { GridReplay } from './components/GridReplay';
import { TrainingPanel } from './components/TrainingPanel';
import { RuleTimeline } from './components/RuleTimeline';
import type { ParsedLog } from './types';

import appStyles from './App.module.css';

interface LoadedState {
  entries: LogEntry[];
  selectedIdx: number;
}

function shortName(filename: string): string {
  // "round_20240101_120000_000001.csv" → "000001"
  const m = filename.match(/_(\d+)\.csv$/i);
  if (m) return `#${m[1]}`;
  return filename.replace(/\.csv$/i, '').slice(-12);
}

export function App() {
  const [loaded, setLoaded] = useState<LoadedState | null>(null);

  if (!loaded) {
    return (
      <DropZone
        onLoad={(entries) => setLoaded({ entries, selectedIdx: 0 })}
      />
    );
  }

  const { entries, selectedIdx } = loaded;
  const current: LogEntry = entries[selectedIdx]!;
  const log: ParsedLog = current.log;

  return (
    <div className={appStyles.shell}>
      <div className={appStyles.container}>
        <Header
          filename={current.filename}
          totalRows={log.rows.length}
          totalLogs={entries.length}
          onReset={() => setLoaded(null)}
        />

        {entries.length > 1 && (
          <div className={appStyles.roundTabs}>
            <span className={appStyles.roundTabsLabel}>ROUNDS</span>
            {entries.map((entry, idx) => (
              <button
                key={entry.filename}
                type="button"
                className={appStyles.roundTab}
                data-active={idx === selectedIdx}
                onClick={() => setLoaded({ entries, selectedIdx: idx })}
                title={entry.filename}
              >
                {shortName(entry.filename)}
              </button>
            ))}
          </div>
        )}

        <div className={appStyles.stagger}>
          <div className={appStyles.row} style={{ animationDelay: '0ms' }}>
            <SummaryCards log={log} />
          </div>

          <div className={appStyles.rowSplit} style={{ animationDelay: '80ms' }}>
            <EnergyChart log={log} />
            <SurvivalChart log={log} />
          </div>

          <div className={appStyles.row} style={{ animationDelay: '160ms' }}>
            <ActionHistogram log={log} />
          </div>

          <div className={appStyles.row} style={{ animationDelay: '240ms' }}>
            <RuleTimeline log={log} />
          </div>

          <div className={appStyles.replayWrap} style={{ animationDelay: '320ms' }}>
            <GridReplay log={log} />
          </div>

          {log.trainingConfig && (
            <div className={appStyles.row} style={{ animationDelay: '400ms' }}>
              <TrainingPanel config={log.trainingConfig} />
            </div>
          )}
        </div>

        <footer className={appStyles.footer}>
          <span>DQN·ARENA · COL DOC · LOG VIEWER</span>
          <span className={appStyles.footMono}>
            {log.rows.length.toLocaleString()} samples
            {entries.length > 1 && ` · ${entries.length} rounds loaded`}
          </span>
        </footer>
      </div>
    </div>
  );
}
