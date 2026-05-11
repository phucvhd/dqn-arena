/**
 * DropZone — landing screen rendered until a CSV is loaded.
 *
 * Accepts files via drag-and-drop OR click-to-pick. Supports multi-file
 * selection so the user can drop the `round_*.csv` together with its
 * companion `round_*.world.json` in one gesture (the world JSON unlocks
 * the walls + food + rule-event rendering inside the replay).
 *
 * Parse errors surface inline as a pink-tinted message so the user
 * understands what went wrong without opening devtools.
 */
import { useCallback, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';

import { parseFiles } from '../lib/parseLog';
import type { ParsedLog } from '../types';
import styles from './DropZone.module.css';

export interface DropZoneProps {
  onLoad: (data: ParsedLog, filename: string, hasWorld: boolean) => void;
}

export function DropZone({ onLoad }: DropZoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const handleFiles = useCallback(
    async (files: File[]) => {
      setBusy(true);
      setError(null);
      try {
        const result = await parseFiles(files);
        if (!result.ok) {
          setError(result.error);
          return;
        }
        onLoad(result.data, result.filename, result.hasWorld);
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Failed to read file.';
        setError(message);
      } finally {
        setBusy(false);
      }
    },
    [onLoad],
  );

  const onDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      setDragOver(false);
      const files = Array.from(event.dataTransfer.files ?? []);
      if (files.length === 0) return;
      void handleFiles(files);
    },
    [handleFiles],
  );

  const onChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const files = Array.from(event.target.files ?? []);
      if (files.length === 0) return;
      void handleFiles(files);
      event.target.value = '';
    },
    [handleFiles],
  );

  return (
    <div className={styles.page}>
      <div className={styles.brand}>
        <div className={styles.brandText}>GU·ARENA</div>
        <div className={styles.brandSub}>LOG VIEWER · v0.2</div>
      </div>

      <div
        className={[
          styles.dropzone,
          dragOver ? styles.dropzoneActive : '',
          busy ? styles.dropzoneBusy : '',
        ]
          .filter(Boolean)
          .join(' ')}
        onClick={() => inputRef.current?.click()}
        onDragEnter={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".csv,.json,text/csv,application/json"
          multiple
          className={styles.hiddenInput}
          onChange={onChange}
        />

        <div className={styles.bracketTL} />
        <div className={styles.bracketTR} />
        <div className={styles.bracketBL} />
        <div className={styles.bracketBR} />

        <div className={styles.tag}>// INPUT</div>
        <div className={styles.headline}>
          {dragOver ? 'RELEASE TO LOAD' : 'DROP ROUND CSV HERE'}
        </div>
        <div className={styles.subhead}>
          {busy ? 'PARSING…' : 'or click to browse'}
        </div>

        <div className={styles.schema}>
          <span className={styles.schemaLabel}>OPTIONAL — DROP TOGETHER</span>
          <div className={styles.schemaPills}>
            <code className={styles.schemaCode}>round_*.csv</code>
            <span className={styles.plus}>+</span>
            <code className={styles.schemaCode}>round_*.world.json</code>
          </div>
        </div>
      </div>

      {error && (
        <div className={styles.error}>
          <span className={styles.errorBadge}>ERR</span>
          <span className={styles.errorText}>{error}</span>
        </div>
      )}

      <div className={styles.tip}>
        CSV alone → positional-only replay. CSV + <code>.world.json</code> → walls, food, rule events.
      </div>
    </div>
  );
}
