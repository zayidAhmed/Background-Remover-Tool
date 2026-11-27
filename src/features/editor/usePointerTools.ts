/**
 * Pointer handling for the viewport: wheel and pinch zoom, hand-tool panning and brush
 * painting. Brush strokes are previewed on an overlay canvas while drawing and committed
 * to the store (undoable) on release.
 */
import { useEffect, useLayoutEffect, useRef, type RefObject } from 'react';
import type { StrokePoint } from '../../engine/editing/brush';
import type { CanvasPlan } from '../../engine/compose/layout';
import { useAppStore } from '../../app/store';
import { useStudioUi } from '../studio/studioUi';
import {
  screenToStage,
  stageToImage,
  zoomAbout,
  type Size,
  type StageTransform,
} from './viewportMath';

/** Wheel delta → zoom factor sensitivity. */
const WHEEL_ZOOM_SPEED = 0.0016;
/** Minimum normalised distance between recorded stroke points. */
const MIN_POINT_SPACING = 0.0015;

export interface PointerToolsInput {
  readonly viewportRef: RefObject<HTMLDivElement | null>;
  readonly overlayRef: RefObject<HTMLCanvasElement | null>;
  readonly stage: Size;
  readonly viewport: Size;
  readonly transform: StageTransform;
  /** Plan mapping the source image onto the stage (null when painting is impossible). */
  readonly plan: CanvasPlan | null;
  readonly image: Size | null;
  readonly canPaint: boolean;
  readonly onHover: (point: { x: number; y: number } | null) => void;
}

type Gesture =
  | { kind: 'pan'; startX: number; startY: number; panX: number; panY: number }
  | { kind: 'paint'; points: StrokePoint[] }
  | { kind: 'pinch'; distance: number; scale: number; midX: number; midY: number };

function localPoint(
  event: { clientX: number; clientY: number },
  element: HTMLElement,
): { x: number; y: number } {
  const rect = element.getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}

export function usePointerTools(input: PointerToolsInput): void {
  const latest = useRef(input);
  useLayoutEffect(() => {
    latest.current = input;
  });
  const gesture = useRef<Gesture | null>(null);
  const pointers = useRef(new Map<number, { x: number; y: number }>());

  useEffect(() => {
    const element = input.viewportRef.current;
    if (!element) return;

    const setView = useAppStore.getState().setView;

    const clearOverlay = (): void => {
      const overlay = latest.current.overlayRef.current;
      overlay?.getContext('2d')?.clearRect(0, 0, overlay.width, overlay.height);
    };

    const drawStrokePreview = (points: readonly StrokePoint[]): void => {
      const { overlayRef, plan, image, stage } = latest.current;
      const overlay = overlayRef.current;
      if (!overlay || !plan || !image) return;
      if (overlay.width !== stage.width) overlay.width = stage.width;
      if (overlay.height !== stage.height) overlay.height = stage.height;
      const ctx = overlay.getContext('2d');
      if (!ctx) return;
      const { brush, tool } = useAppStore.getState();
      const longSide = Math.max(image.width, image.height) * plan.scale;
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = Math.max(1, brush.radius * 2 * longSide);
      ctx.strokeStyle = tool === 'erase' ? 'rgba(20, 20, 24, 0.55)' : 'rgba(255, 112, 48, 0.5)';
      ctx.beginPath();
      points.forEach((p, i) => {
        const x = plan.drawX + p.x * image.width * plan.scale;
        const y = plan.drawY + p.y * image.height * plan.scale;
        if (i === 0) {
          ctx.moveTo(x, y);
          ctx.lineTo(x + 0.01, y);
        } else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    const toImage = (event: PointerEvent): StrokePoint | null => {
      const { plan, image, transform } = latest.current;
      if (!plan || !image) return null;
      const p = stageToImage(screenToStage(localPoint(event, element), transform), plan, image);
      return event.pointerType === 'pen' && event.pressure > 0
        ? { x: p.x, y: p.y, pressure: event.pressure }
        : p;
    };

    const isPanIntent = (event: PointerEvent): boolean => {
      const { tool } = useAppStore.getState();
      return (
        event.button === 1 ||
        tool === 'move' ||
        useStudioUi.getState().spaceHeld ||
        !latest.current.canPaint
      );
    };

    const startPinch = (): void => {
      const [a, b] = Array.from(pointers.current.values());
      if (!a || !b) return;
      clearOverlay();
      gesture.current = {
        kind: 'pinch',
        distance: Math.hypot(a.x - b.x, a.y - b.y),
        scale: latest.current.transform.scale,
        midX: (a.x + b.x) / 2,
        midY: (a.y + b.y) / 2,
      };
    };

    const onDown = (event: PointerEvent): void => {
      if (event.button !== 0 && event.button !== 1) return;
      if ((event.target as HTMLElement).closest('[data-viewport-ui]')) return;
      element.setPointerCapture(event.pointerId);
      pointers.current.set(event.pointerId, localPoint(event, element));
      if (pointers.current.size === 2) return startPinch();
      if (pointers.current.size > 2) return;
      event.preventDefault();
      if (isPanIntent(event)) {
        const { view } = useAppStore.getState();
        const { transform, viewport, stage } = latest.current;
        // Freeze 'fit' into an explicit zoom so panning starts from what is on screen.
        if (view.zoom === 'fit') {
          setView({
            zoom: transform.scale,
            panX: transform.x - (viewport.width - stage.width * transform.scale) / 2,
            panY: transform.y - (viewport.height - stage.height * transform.scale) / 2,
          });
        }
        const v = useAppStore.getState().view;
        gesture.current = {
          kind: 'pan',
          startX: event.clientX,
          startY: event.clientY,
          panX: v.panX,
          panY: v.panY,
        };
        element.dataset.panning = 'true';
        return;
      }
      const point = toImage(event);
      if (!point) return;
      gesture.current = { kind: 'paint', points: [point] };
      drawStrokePreview([point]);
    };

    const onMove = (event: PointerEvent): void => {
      const local = localPoint(event, element);
      if (pointers.current.has(event.pointerId)) pointers.current.set(event.pointerId, local);
      latest.current.onHover(event.pointerType === 'touch' ? null : local);
      const g = gesture.current;
      if (!g) return;
      if (g.kind === 'pan') {
        setView({
          panX: g.panX + event.clientX - g.startX,
          panY: g.panY + event.clientY - g.startY,
        });
      } else if (g.kind === 'paint') {
        const events =
          typeof event.getCoalescedEvents === 'function' ? event.getCoalescedEvents() : [event];
        for (const e of events.length ? events : [event]) {
          const point = toImage(e);
          const last = g.points[g.points.length - 1];
          if (
            point &&
            (!last || Math.hypot(point.x - last.x, point.y - last.y) >= MIN_POINT_SPACING)
          ) {
            g.points.push(point);
          }
        }
        drawStrokePreview(g.points);
      } else if (g.kind === 'pinch' && pointers.current.size === 2) {
        const [a, b] = Array.from(pointers.current.values());
        if (!a || !b) return;
        const distance = Math.hypot(a.x - b.x, a.y - b.y);
        const { stage, viewport, transform } = latest.current;
        const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
        const next = zoomAbout(
          stage,
          viewport,
          transform,
          (g.scale * distance) / Math.max(1, g.distance),
          mid,
        );
        setView({
          zoom: next.zoom,
          panX: next.panX + mid.x - g.midX,
          panY: next.panY + mid.y - g.midY,
        });
        gesture.current = { ...g, scale: next.zoom, distance, midX: mid.x, midY: mid.y };
      }
    };

    const finish = (event: PointerEvent, commit: boolean): void => {
      pointers.current.delete(event.pointerId);
      const g = gesture.current;
      if (g?.kind === 'pinch') {
        if (pointers.current.size === 0) {
          gesture.current = null;
          delete element.dataset.panning;
        }
        return;
      }
      gesture.current = null;
      delete element.dataset.panning;
      if (g?.kind !== 'paint') return;
      const { brush, tool, commitStroke } = useAppStore.getState();
      if (!commit || g.points.length === 0 || (tool !== 'restore' && tool !== 'erase')) {
        clearOverlay();
        return;
      }
      // The overlay is cleared by the viewport once the re-rendered matte arrives.
      commitStroke({
        id: crypto.randomUUID(),
        mode: tool,
        points: g.points,
        radius: brush.radius,
        hardness: brush.hardness,
        strength: brush.strength,
        edgeAware: brush.edgeAware,
      });
    };

    const onUp = (event: PointerEvent): void => finish(event, true);
    const onCancel = (event: PointerEvent): void => finish(event, false);
    const onLeave = (): void => latest.current.onHover(null);

    const onWheel = (event: WheelEvent): void => {
      event.preventDefault();
      const { stage, viewport, transform } = latest.current;
      const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;
      const factor = Math.exp(-delta * WHEEL_ZOOM_SPEED * (event.ctrlKey ? 4 : 1));
      setView(
        zoomAbout(stage, viewport, transform, transform.scale * factor, localPoint(event, element)),
      );
    };

    element.addEventListener('pointerdown', onDown);
    element.addEventListener('pointermove', onMove);
    element.addEventListener('pointerup', onUp);
    element.addEventListener('pointercancel', onCancel);
    element.addEventListener('pointerleave', onLeave);
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      element.removeEventListener('pointerdown', onDown);
      element.removeEventListener('pointermove', onMove);
      element.removeEventListener('pointerup', onUp);
      element.removeEventListener('pointercancel', onCancel);
      element.removeEventListener('pointerleave', onLeave);
      element.removeEventListener('wheel', onWheel);
    };
  }, [input.viewportRef]);
}
