/**
 * Studio keyboard shortcuts. Ignored while typing in a field or while a dialog is open.
 */
import { useEffect } from 'react';
import { exportActive } from '../../app/controller';
import { useAppStore } from '../../app/store';
import { BRUSH_RADIUS_MAX, BRUSH_RADIUS_MIN } from '../editor/BrushBar';
import { ZOOM_STEP } from '../editor/viewportMath';
import { zoomBy } from '../editor/zoom';
import { useStudioUi } from './studioUi';

export interface Shortcut {
  readonly keys: string;
  readonly action: string;
}

const MOD =
  typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl';

/** Shown in the shortcuts dialog; keep in sync with the handler below. */
export const SHORTCUTS: readonly Shortcut[] = [
  { keys: 'V', action: 'Hand tool (pan)' },
  { keys: 'B', action: 'Restore brush' },
  { keys: 'E', action: 'Erase brush' },
  { keys: '[  ]', action: 'Smaller / larger brush' },
  { keys: 'Space (hold)', action: 'Pan while painting' },
  { keys: `${MOD} Z`, action: 'Undo' },
  { keys: `${MOD} Shift Z`, action: 'Redo' },
  { keys: 'C', action: 'Toggle compare view' },
  { keys: 'M', action: 'Toggle mask view' },
  { keys: '\\ (hold)', action: 'Peek at the original' },
  { keys: '+  −', action: 'Zoom in / out' },
  { keys: '0', action: 'Fit to screen' },
  { keys: `${MOD} S`, action: 'Download' },
  { keys: '?', action: 'Show shortcuts' },
];

const BRUSH_STEP = 1.2;

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (
    target.isContentEditable ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement
  )
    return true;
  return (
    target instanceof HTMLInputElement &&
    !['range', 'checkbox', 'radio', 'button'].includes(target.type)
  );
}

export function useShortcuts(): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      const ui = useStudioUi.getState();
      if (ui.dialog || isTyping(event.target)) return;
      const app = useAppStore.getState();
      const mod = event.ctrlKey || event.metaKey;
      const key = event.key;

      if (mod && key.toLowerCase() === 'z') {
        event.preventDefault();
        if (event.shiftKey) app.redoStroke();
        else app.undoStroke();
        return;
      }
      if (mod && key.toLowerCase() === 'y') {
        event.preventDefault();
        app.redoStroke();
        return;
      }
      if (mod && key.toLowerCase() === 's') {
        event.preventDefault();
        void exportActive('download');
        return;
      }
      if (mod || event.altKey) return;

      if (key === ' ') {
        // Let Space activate focused buttons; otherwise it is the temporary hand tool.
        if (
          event.target instanceof HTMLButtonElement ||
          (event.target as HTMLElement).getAttribute?.('role') === 'slider'
        )
          return;
        event.preventDefault();
        if (!ui.spaceHeld) ui.setSpaceHeld(true);
        return;
      }
      if (key === '\\') {
        if (!ui.peekOriginal) ui.setPeekOriginal(true);
        return;
      }
      if (event.repeat && !['[', ']', '+', '=', '-'].includes(key)) return;

      switch (key.toLowerCase()) {
        case 'v':
          app.setTool('move');
          break;
        case 'b':
          app.setTool('restore');
          break;
        case 'e':
          app.setTool('erase');
          break;
        case '[':
          app.setBrush({ radius: Math.max(BRUSH_RADIUS_MIN, app.brush.radius / BRUSH_STEP) });
          break;
        case ']':
          app.setBrush({ radius: Math.min(BRUSH_RADIUS_MAX, app.brush.radius * BRUSH_STEP) });
          break;
        case 'c':
          app.setView({ mode: app.view.mode === 'compare' ? 'result' : 'compare' });
          break;
        case 'm':
          app.setView({ mode: app.view.mode === 'mask' ? 'result' : 'mask' });
          break;
        case '+':
        case '=':
          zoomBy(ZOOM_STEP);
          break;
        case '-':
          zoomBy(1 / ZOOM_STEP);
          break;
        case '0':
          app.setView({ zoom: 'fit', panX: 0, panY: 0 });
          break;
        case '?':
          ui.openDialog('shortcuts');
          break;
        default:
          return;
      }
      event.preventDefault();
    };

    const onKeyUp = (event: KeyboardEvent): void => {
      const ui = useStudioUi.getState();
      if (event.key === ' ' && ui.spaceHeld) ui.setSpaceHeld(false);
      if (event.key === '\\' && ui.peekOriginal) ui.setPeekOriginal(false);
    };
    const onBlur = (): void => {
      useStudioUi.getState().setSpaceHeld(false);
      useStudioUi.getState().setPeekOriginal(false);
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, []);
}
