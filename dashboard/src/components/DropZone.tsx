/**
 * DropZone — landing screen rendered until logs are loaded.
 *
 * Accepts .csv files and optional .world.json sidecars, either as individual
 * files or as a whole log folder (drag-and-drop). Files are paired by round
 * stem (`round_YYYYMMDD_HHMMSS_NNN`) and parsed together so food + wall data
 * from the sidecar is merged automatically.
 */
import { useCallback, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';

import { parseRoundFiles } from '../lib/parseLog';
import type { ParsedLog } from '../types';
import styles from './DropZone.module.css';

// ---------------------------------------------------------------------------
// Helpers for folder drag-and-drop via the FileSystem API
// ---------------------------------------------------------------------------

function fileFromEntry(entry: FileSystemFileEntry): Promise<File> {
  return new Promise((resolve, reject) => entry.file(resolve, reject));
}

function readDirFlat(dir: FileSystemDirectoryEntry): Promise<File[]> {
  return new Promise((resolve, reject) => {
    dir.createReader().readEntries(async (entries) => {
      const files: File[] = [];
      for (const e of entries) {
        if (e.isFile) files.push(await fileFromEntry(e as FileSystemFileEntry));
      }
      resolve(files);
    }, reject);
  });
}

async function collectFiles(transfer: DataTransfer): Promise<File[]> {
  const all: File[] = [];
  // Prefer the FileSystem Entry API so folders are traversed one level deep.
  if (transfer.items && transfer.items.length > 0) {
    for (const item of Array.from(transfer.items)) {
      const entry = item.webkitGetAsEntry?.();
      if (!entry) continue;
      if (entry.isFile) {
        all.push(await fileFromEntry(entry as FileSystemFileEntry));
      } else if (entry.isDirectory) {
        all.push(...await readDirFlat(entry as FileSystemDirectoryEntry));
      }
    }
    if (all.length > 0) return all;
  }
  // Fallback for browsers without webkitGetAsEntry.
  return Array.from(transfer.files ?? []);
}

export interface LogEntry {
  log: ParsedLog;
  filename: string;
}

export interface DropZoneProps {
  onLoad: (entries: LogEntry[]) => void;
}

export function DropZone({ onLoad }: DropZoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError]   = useState<string | null>(null);
  const [busy, setBusy]     = useState(false);

  const handleFiles = useCallback(
    async (files: File[]) => {
      setBusy(true);
      setError(null);
      try {
        const results = await parseRoundFiles(files);
        const failed  = results.filter((r) => !r.ok);
        const ok      = results.filter((r) => r.ok);

        if (ok.length === 0) {
          const msg = failed[0]!.ok === false ? failed[0].error : 'No valid CSV files.';
          setError(msg);
          return;
        }
        if (failed.length > 0) {
          const names = failed
            .map((r, i) => (r.ok ? '' : `file ${i + 1}: ${r.error}`))
            .filter(Boolean)
            .join(' · ');
          setError(`${failed.length} file(s) skipped — ${names}`);
        }
        onLoad(ok.map((r) => ({ log: r.data, filename: r.filename })));
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to read file.');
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
      void collectFiles(event.dataTransfer).then((files) => {
        if (files.length > 0) void handleFiles(files);
      });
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
        <div className={styles.brandText}>DQN·ARENA</div>
        <div className={styles.brandSub}>LOG VIEWER · v0.3</div>
      </div>

      <div
        className={[
          styles.dropzone,
          dragOver ? styles.dropzoneActive : '',
          busy     ? styles.dropzoneBusy  : '',
        ]
          .filter(Boolean)
          .join(' ')}
        onClick={() => inputRef.current?.click()}
        onDragEnter={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragOver={(e)  => { e.preventDefault(); setDragOver(true); }}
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
          {dragOver ? 'RELEASE TO LOAD' : 'DROP LOGS OR FOLDER HERE'}
        </div>
        <div className={styles.subhead}>
          {busy ? 'PARSING…' : 'CSV + world.json pairs · or entire logs/ folder'}
        </div>

        <div className={styles.schema}>
          <span className={styles.schemaLabel}>ACCEPTED FORMAT</span>
          <div className={styles.schemaPills}>
            <code className={styles.schemaCode}>round_*.csv</code>
            <span className={styles.plus}>+</span>
            <code className={styles.schemaCode}>round_*.world.json</code>
            <span className={styles.plus}>×N</span>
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
        Drop a folder to auto-load all rounds — CSV + world.json pairs are matched by round id.
      </div>
    </div>
  );
}
