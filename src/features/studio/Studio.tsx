/**
 * The studio workspace (lazy-loaded). A full-screen modal over the landing page with a
 * graphite surface so photo colours read accurately.
 */
import { useEffect, useRef } from 'react';
import { useAppStore } from '../../app/store';
import { Filmstrip } from '../batch/Filmstrip';
import { BrushBar } from '../editor/BrushBar';
import { ViewBar } from '../editor/ViewBar';
import { Viewport } from '../editor/Viewport';
import { ModelManager } from '../models/ModelManager';
import { SystemCheck } from '../system/SystemCheck';
import { Inspector } from './Inspector';
import { ShortcutsDialog } from './ShortcutsDialog';
import { StudioHeader } from './StudioHeader';
import { ToolRail } from './ToolRail';
import { useShortcuts } from './useShortcuts';
import { useStudioUi } from './studioUi';
import styles from './studio.module.css';

export function Studio() {
  const rootRef = useRef<HTMLDivElement>(null);
  const multiple = useAppStore((s) => s.jobs.length > 1);
  const dialog = useStudioUi((s) => s.dialog);
  useShortcuts();

  // Make the page behind inert, move focus into the studio, and restore both on close.
  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const background = Array.from(document.body.children).filter(
      (el): el is HTMLElement =>
        el instanceof HTMLElement &&
        el.id !== 'studio-root' &&
        !el.hasAttribute('data-app-layer') &&
        !el.inert,
    );
    for (const el of background) el.inert = true;
    rootRef.current?.focus();
    return () => {
      for (const el of background) el.inert = false;
      previous?.focus();
    };
  }, []);

  return (
    <div
      ref={rootRef}
      className={`${styles.studio} scope-studio`}
      role="dialog"
      aria-modal="true"
      aria-labelledby="studio-title"
      data-studio-open="true"
      data-multiple={multiple}
      tabIndex={-1}
    >
      <StudioHeader />
      <ToolRail />
      <main className={styles.canvasArea}>
        <Viewport />
        <BrushBar />
        <ViewBar />
      </main>
      <Inspector />
      {multiple ? (
        <div className={styles.filmstrip}>
          <Filmstrip />
        </div>
      ) : null}
      {dialog === 'models' ? <ModelManager /> : null}
      {dialog === 'system' ? <SystemCheck /> : null}
      {dialog === 'shortcuts' ? <ShortcutsDialog /> : null}
    </div>
  );
}
