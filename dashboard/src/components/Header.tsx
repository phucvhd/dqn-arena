/**
 * Header — top strip shown once logs are loaded.
 */
import styles from './Header.module.css';

export interface HeaderProps {
  filename: string;
  totalRows: number;
  totalLogs: number;
  onReset: () => void;
}

export function Header({ filename, totalRows, totalLogs, onReset }: HeaderProps) {
  return (
    <header className={styles.header}>
      <div className={styles.left}>
        <div className={styles.titleBlock}>
          <div className={styles.title}>DQN·ARENA</div>
          <div className={styles.sub}>// LOG VIEWER</div>
        </div>
        <div className={styles.status}>
          <span className={styles.statusDot} />
          <span className={styles.statusLabel}>LIVE</span>
        </div>
      </div>

      <div className={styles.right}>
        <div className={styles.filename}>
          <span className={styles.fileLabel}>FILE</span>
          <span className={styles.fileName}>{filename}</span>
          <span className={styles.fileRows}>{totalRows.toLocaleString()} rows</span>
          {totalLogs > 1 && (
            <span className={styles.logCount}>{totalLogs} rounds</span>
          )}
        </div>
        <button type="button" className={styles.reset} onClick={onReset}>
          LOAD ANOTHER
        </button>
      </div>
    </header>
  );
}
