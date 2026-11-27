/**
 * Modal built on the native <dialog> element: focus trapping, Escape and the top layer come
 * from the browser. Opens on mount; `onClose` fires for Escape, the close button or a
 * backdrop click.
 */
import { useEffect, useId, useRef, type ReactNode } from 'react';
import { X } from 'lucide-react';
import { IconButton } from './controls';
import styles from '../features/studio/studio.module.css';

export interface DialogProps {
  readonly title: string;
  readonly lede?: ReactNode;
  readonly onClose: () => void;
  readonly children: ReactNode;
  readonly wide?: boolean;
}

export function Dialog({ title, lede, onClose, children, wide }: DialogProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const pressedBackdrop = useRef(false);
  const closeRef = useRef(onClose);
  useEffect(() => {
    closeRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (!dialog.open) dialog.showModal();
    const handleClose = (): void => closeRef.current();
    dialog.addEventListener('close', handleClose);
    // No close() in cleanup: it fires an async 'close' event that a StrictMode remount would
    // mistake for the user closing. Unmounting removes the dialog from the top layer anyway.
    return () => dialog.removeEventListener('close', handleClose);
  }, []);

  return (
    <dialog
      ref={ref}
      className={`${styles.dialog} scope-studio`}
      aria-labelledby={titleId}
      style={wide ? { width: 'min(680px, calc(100vw - 32px))' } : undefined}
      onPointerDown={(e) => {
        pressedBackdrop.current = e.target === e.currentTarget;
      }}
      onClick={(e) => {
        // A click on the <dialog> element itself (not its content) is a backdrop click; require
        // the press to start there too, so a drag out of a field doesn't close the dialog.
        if (e.target === e.currentTarget && pressedBackdrop.current) ref.current?.close();
        pressedBackdrop.current = false;
      }}
    >
      <header className={styles.dialogHeader}>
        <div>
          <h2 id={titleId} className={styles.dialogTitle}>
            {title}
          </h2>
          {lede ? <p className={styles.dialogLede}>{lede}</p> : null}
        </div>
        <IconButton label="Close" icon={<X size={18} />} onClick={() => ref.current?.close()} />
      </header>
      <div className={styles.dialogBody}>{children}</div>
    </dialog>
  );
}
