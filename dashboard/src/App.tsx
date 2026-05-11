/**
 * App — top-level state machine.
 *
 * Two modes: "empty" (drop zone visible) and "loaded" (dashboard
 * visible). The loaded mode renders the staggered grid of cards plus
 * a small floating "RESET" affordance in the header.
 */
import { useState } from 'react';

import { DropZone } from './components/DropZone';
import { Header } from './components/Header';
import { SummaryCards } from './components/SummaryCards';
import { EnergyChart } from './components/EnergyChart';
import { SurvivalChart } from './components/SurvivalChart';
import { ActionHistogram } from './components/ActionHistogram';
import { GridReplay } from './components/GridReplay';
import type { ParsedLog } from './types';

import appStyles from './App.module.css';

interface LoadedState {
  log: ParsedLog;
  filename: string;
  hasWorld: boolean;
}

export function App() {
  const [loaded, setLoaded] = useState<LoadedState | null>(null);

  if (!loaded) {
    return (
      <DropZone
        onLoad={(log, filename, hasWorld) => setLoaded({ log, filename, hasWorld })}
      />
    );
  }

  const { log, filename, hasWorld } = loaded;

  return (
    <div className={appStyles.shell}>
      <div className={appStyles.container}>
        <Header
          filename={filename}
          totalRows={log.rows.length}
          hasWorld={hasWorld}
          onReset={() => setLoaded(null)}
        />

        <div className={appStyles.stagger}>
          <div className={appStyles.row} style={{ animationDelay: '0ms' }}>
            <SummaryCards log={log} />
          </div>

          <div
            className={appStyles.rowSplit}
            style={{ animationDelay: '80ms' }}
          >
            <EnergyChart log={log} />
            <SurvivalChart log={log} />
          </div>

          <div className={appStyles.row} style={{ animationDelay: '160ms' }}>
            <ActionHistogram log={log} />
          </div>

          <div
            className={appStyles.replayWrap}
            style={{ animationDelay: '240ms' }}
          >
            <GridReplay log={log} />
          </div>
        </div>

        <footer className={appStyles.footer}>
          <span>GU·ARENA · COL DOC · LOG VIEWER</span>
          <span className={appStyles.footMono}>{log.rows.length.toLocaleString()} samples loaded</span>
        </footer>
      </div>
    </div>
  );
}
