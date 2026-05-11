/**
 * Header — top strip of the dashboard once a log is loaded.
 *
 * Shows the project name on the left and a filename pill + a "LOAD
 * ANOTHER" reset button on the right. A live status dot mirrors the
 * pygame "● PLAYING" pill so the dashboard reads as the same product.
 */
import styles from './Header.module.css';

export interface HeaderProps {
  filename: string;
  totalRows: number;
  hasWorld: boolean;
  onReset: () => void;
}

export function Header({ filename, totalRows, hasWorld, onReset }: HeaderProps) {
  return (
    <header className={styles.header}>
      <div className={styles.left}>
        <div className={styles.titleBlock}>
          <div className={styles.title}>GU·ARENA</div>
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
          <span
            className={styles.worldBadge}
            data-on={hasWorld}
            title={hasWorld ? 'world.json loaded — walls + food + rules visible' : 'world.json not loaded — replay is positional only'}
          >
            {hasWorld ? '+WORLD' : 'POS ONLY'}
          </span>
        </div>
        <button type="button" className={styles.reset} onClick={onReset}>
          LOAD ANOTHER
        </button>
      </div>
    </header>
  );
}
