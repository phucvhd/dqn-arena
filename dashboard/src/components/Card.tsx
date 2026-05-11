/**
 * Card — the shared "operations console" panel used by every section.
 *
 * Renders a dark panel with a pink border, an optional header band
 * carrying a mono index and a slash-prefixed UPPERCASE label, and an
 * accent dot on the right that mirrors the pygame "● PLAYING" pill.
 * Children drop into the body region with consistent padding.
 */
import type { CSSProperties, ReactNode } from 'react';

import styles from './Card.module.css';

export interface CardProps {
  label?: string;
  index?: string;
  accent?: string;
  /** Optional element rendered at the right edge of the header band. */
  right?: ReactNode;
  className?: string;
  style?: CSSProperties;
  bodyClassName?: string;
  bodyStyle?: CSSProperties;
  children: ReactNode;
}

export function Card({
  label,
  index,
  accent,
  right,
  className,
  style,
  bodyClassName,
  bodyStyle,
  children,
}: CardProps) {
  const classes = [styles.card, className].filter(Boolean).join(' ');
  const bodyClasses = [styles.body, bodyClassName].filter(Boolean).join(' ');

  return (
    <section className={classes} style={style}>
      {label && (
        <header className={styles.header}>
          <div className={styles.headLeft}>
            {accent && (
              <span
                className={styles.dot}
                style={{ background: accent }}
                aria-hidden
              />
            )}
            {index && <span className={styles.index}>{index}</span>}
            <span className={styles.label}>
              <span className={styles.slash}>//</span>
              {label}
            </span>
          </div>
          {right && <div className={styles.headRight}>{right}</div>}
        </header>
      )}
      <div className={bodyClasses} style={bodyStyle}>
        {children}
      </div>
    </section>
  );
}
