/**
 * Page-wide file drop and paste: drop an image anywhere (landing or studio) or press
 * Ctrl/⌘+V to open it. Shows a full-screen overlay while files are dragged over the page.
 */
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { ImagePlus } from 'lucide-react';
import { openFiles } from '../../app/controller';
import { dragHasFiles, filesFromClipboard } from './files';
import styles from './dropzone.module.css';

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement
  );
}

export function GlobalDrop() {
  const [dragging, setDragging] = useState(false);
  const depth = useRef(0);

  useEffect(() => {
    const onEnter = (event: DragEvent): void => {
      if (!dragHasFiles(event)) return;
      depth.current += 1;
      setDragging(true);
    };
    const onOver = (event: DragEvent): void => {
      if (!dragHasFiles(event)) return;
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
    };
    const onLeave = (): void => {
      depth.current = Math.max(0, depth.current - 1);
      if (depth.current === 0) setDragging(false);
    };
    const onDrop = (event: DragEvent): void => {
      depth.current = 0;
      setDragging(false);
      if (!dragHasFiles(event)) return;
      event.preventDefault();
      if (event.dataTransfer?.files.length) openFiles(event.dataTransfer.files);
    };
    const onPaste = (event: ClipboardEvent): void => {
      if (isEditableTarget(event.target)) return;
      const files = filesFromClipboard(event.clipboardData);
      if (files.length === 0) return;
      event.preventDefault();
      openFiles(files);
    };

    window.addEventListener('dragenter', onEnter);
    window.addEventListener('dragover', onOver);
    window.addEventListener('dragleave', onLeave);
    window.addEventListener('drop', onDrop);
    window.addEventListener('paste', onPaste);
    return () => {
      window.removeEventListener('dragenter', onEnter);
      window.removeEventListener('dragover', onOver);
      window.removeEventListener('dragleave', onLeave);
      window.removeEventListener('drop', onDrop);
      window.removeEventListener('paste', onPaste);
    };
  }, []);

  if (!dragging) return null;
  return createPortal(
    <div className={styles.overlay} aria-hidden="true" data-app-layer="">
      <div className={styles.overlayCard}>
        <ImagePlus size={40} strokeWidth={1.5} />
        Drop to remove the background
      </div>
    </div>,
    document.body,
  );
}
