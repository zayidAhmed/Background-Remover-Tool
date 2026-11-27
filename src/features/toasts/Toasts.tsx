/**
 * Toast stack. Errors use an assertive live region; everything else is polite.
 * Toasts auto-dismiss (errors and toasts with actions stay longer) and pause on hover/focus.
 */
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { CircleCheck, CircleX, Info, X } from 'lucide-react';
import { useAppStore, type Toast } from '../../app/store';
import styles from './toasts.module.css';

const DURATION_MS = { short: 4500, long: 9000 } as const;

function ToastItem({ toast }: { readonly toast: Toast }) {
  const dismiss = useAppStore((s) => s.dismissToast);
  const [paused, setPaused] = useState(false);
  const remaining = useRef<number>(
    toast.kind === 'error' || toast.action ? DURATION_MS.long : DURATION_MS.short,
  );

  useEffect(() => {
    if (paused) return;
    const started = performance.now();
    const timer = window.setTimeout(() => dismiss(toast.id), remaining.current);
    return () => {
      window.clearTimeout(timer);
      remaining.current = Math.max(1500, remaining.current - (performance.now() - started));
    };
  }, [paused, dismiss, toast.id]);

  const Icon = toast.kind === 'success' ? CircleCheck : toast.kind === 'error' ? CircleX : Info;
  return (
    <li
      className={styles.toast}
      data-kind={toast.kind}
      onPointerEnter={() => setPaused(true)}
      onPointerLeave={() => setPaused(false)}
      onFocus={() => setPaused(true)}
      onBlur={() => setPaused(false)}
    >
      <Icon className={styles.icon} size={18} aria-hidden="true" />
      <div className={styles.body}>
        <p className={styles.title}>{toast.title}</p>
        {toast.message ? <p className={styles.message}>{toast.message}</p> : null}
      </div>
      {toast.action ? (
        <button
          type="button"
          className={styles.action}
          onClick={() => {
            toast.action?.run();
            dismiss(toast.id);
          }}
        >
          {toast.action.label}
        </button>
      ) : null}
      <button
        type="button"
        className={styles.close}
        aria-label="Dismiss notification"
        onClick={() => dismiss(toast.id)}
      >
        <X size={14} aria-hidden="true" />
      </button>
    </li>
  );
}

export function Toasts() {
  const toasts = useAppStore((s) => s.toasts);
  const errors = toasts.filter((t) => t.kind === 'error');
  const others = toasts.filter((t) => t.kind !== 'error');
  return createPortal(
    <div className={`${styles.region} scope-studio`} data-app-layer="">
      <ol className={styles.stack} role="status" aria-live="polite" aria-label="Notifications">
        {others.map((toast) => (
          <ToastItem key={toast.id} toast={toast} />
        ))}
      </ol>
      <ol className={styles.stack} role="alert" aria-live="assertive" aria-label="Errors">
        {errors.map((toast) => (
          <ToastItem key={toast.id} toast={toast} />
        ))}
      </ol>
    </div>,
    document.body,
  );
}
