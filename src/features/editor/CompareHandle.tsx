/**
 * Before/after divider for the compare view: drag it, or focus it and use the arrow keys.
 */
import { useRef } from 'react';
import { useAppStore } from '../../app/store';
import styles from './editor.module.css';

interface Props {
  readonly stageRect: { left: number; top: number; width: number; height: number };
}

const KEY_STEP = 0.02;

export function CompareHandle({ stageRect }: Props) {
  const compare = useAppStore((s) => s.view.compare);
  const setView = useAppStore((s) => s.setView);
  const dragging = useRef(false);

  const fromEvent = (event: React.PointerEvent<HTMLElement>): void => {
    const parent = event.currentTarget.parentElement;
    if (!parent) return;
    const x = event.clientX - parent.getBoundingClientRect().left;
    setView({
      compare: Math.min(1, Math.max(0, (x - stageRect.left) / Math.max(1, stageRect.width))),
    });
  };

  const x = stageRect.left + compare * stageRect.width;
  const top = Math.max(0, stageRect.top);
  return (
    <div
      className={styles.compare}
      data-viewport-ui
      role="slider"
      tabIndex={0}
      aria-label="Before and after divider"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(compare * 100)}
      aria-valuetext={`${Math.round(compare * 100)}% cut-out, ${Math.round((1 - compare) * 100)}% original`}
      style={{
        transform: `translateX(${x}px)`,
        top,
        height: Math.max(0, stageRect.height + Math.min(0, stageRect.top)),
      }}
      onPointerDown={(e) => {
        dragging.current = true;
        e.currentTarget.setPointerCapture(e.pointerId);
        fromEvent(e);
      }}
      onPointerMove={(e) => {
        if (dragging.current) fromEvent(e);
      }}
      onPointerUp={() => {
        dragging.current = false;
      }}
      onPointerCancel={() => {
        dragging.current = false;
      }}
      onKeyDown={(e) => {
        const step = e.shiftKey ? KEY_STEP * 5 : KEY_STEP;
        if (e.key === 'ArrowLeft' || e.key === 'ArrowDown')
          setView({ compare: Math.max(0, compare - step) });
        else if (e.key === 'ArrowRight' || e.key === 'ArrowUp')
          setView({ compare: Math.min(1, compare + step) });
        else if (e.key === 'Home') setView({ compare: 0 });
        else if (e.key === 'End') setView({ compare: 1 });
        else return;
        e.preventDefault();
      }}
    >
      <span className={styles.compareLabel} data-side="left">
        After
      </span>
      <span className={styles.compareKnob} aria-hidden="true">
        <svg width="18" height="18" viewBox="0 0 18 18">
          <path
            d="M7 4 2 9l5 5M11 4l5 5-5 5"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </span>
      <span className={styles.compareLabel} data-side="right">
        Before
      </span>
    </div>
  );
}
