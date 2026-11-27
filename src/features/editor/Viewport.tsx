/**
 * The studio canvas. Layers (bottom → top) live on a "stage" sized in preview pixels and
 * moved with a single CSS transform, so zoom and pan never repaint the image:
 *   backdrop → original (compare / original view) → main (result, mask) → stroke overlay.
 */
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { selectActiveJob, useAppStore } from '../../app/store';
import { useStudioUi } from '../studio/studioUi';
import { BUSY_STATUSES } from '../studio/format';
import { BusyOverlay } from './BusyOverlay';
import { CompareHandle } from './CompareHandle';
import { paintBitmap, paintMask, paintPreview, previewPlan } from './preview';
import { usePointerTools } from './usePointerTools';
import { brushScreenRadius, identityPlan, stageTransform, type Size } from './viewportMath';
import styles from './editor.module.css';

function useElementSize(ref: React.RefObject<HTMLElement | null>): Size {
  const [size, setSize] = useState<Size>({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (!entry) return;
      const { width, height } = entry.contentRect;
      setSize((prev) =>
        prev.width === width && prev.height === height ? prev : { width, height },
      );
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}

export function Viewport() {
  const viewportRef = useRef<HTMLDivElement>(null);
  const mainRef = useRef<HTMLCanvasElement>(null);
  const underRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const viewportSize = useElementSize(viewportRef);
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null);

  const original = useAppStore((s) => s.original);
  const render = useAppStore((s) => s.render);
  const view = useAppStore((s) => s.view);
  const style = useAppStore((s) => s.style);
  const layout = useAppStore((s) => s.layout);
  const tool = useAppStore((s) => s.tool);
  const brush = useAppStore((s) => s.brush);
  const status = useAppStore((s) => s.status);
  const job = useAppStore(selectActiveJob);
  const spaceHeld = useStudioUi((s) => s.spaceHeld);
  const peek = useStudioUi((s) => s.peekOriginal);

  const mode = peek && original ? 'original' : view.mode;
  const busy = BUSY_STATUSES.has(status);
  const fullWidth = job?.info?.width ?? render?.width ?? 1;

  // Stage geometry: the composed canvas in result view, the image frame otherwise.
  const plan = useMemo(() => {
    if (render && mode === 'result') return previewPlan(render, layout);
    if (render) return identityPlan(render);
    if (original) return identityPlan(original);
    return null;
  }, [render, original, mode, layout]);
  const stage: Size = plan ?? { width: 1, height: 1 };
  const transform = stageTransform(stage, viewportSize, view.zoom, view.panX, view.panY);

  const setScales = useStudioUi((s) => s.setScales);
  useEffect(() => {
    setScales(transform.scale, plan?.scale ?? 1);
  }, [transform.scale, plan?.scale, setScales]);

  // Main layer, painted at most once per frame so slider drags don't queue repaints.
  useEffect(() => {
    const canvas = mainRef.current;
    if (!canvas || !plan) return;
    const frame = requestAnimationFrame(() => {
      if (render && original && (mode === 'result' || mode === 'compare')) {
        paintPreview(canvas, { render, original, style, plan, fullWidth });
      } else if (render && mode === 'mask') {
        paintMask(canvas, render);
      } else if (original) {
        paintBitmap(canvas, original.bitmap, plan);
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [render, original, style, plan, mode, fullWidth]);

  // A committed stroke stays previewed until the re-rendered matte arrives.
  useEffect(() => {
    const overlay = overlayRef.current;
    overlay?.getContext('2d')?.clearRect(0, 0, overlay.width, overlay.height);
  }, [render]);

  // Original layer under the compare slider.
  useEffect(() => {
    const canvas = underRef.current;
    if (!canvas || !original || !render || mode !== 'compare') return;
    paintBitmap(canvas, original.bitmap, render);
  }, [original, render, mode]);

  const canPaint =
    Boolean(render) && !busy && mode !== 'original' && (tool === 'restore' || tool === 'erase');
  const image: Size | null = render ? { width: render.width, height: render.height } : null;

  usePointerTools({
    viewportRef,
    overlayRef,
    stage,
    viewport: viewportSize,
    transform,
    plan: render ? plan : null,
    image,
    canPaint,
    onHover: setHover,
  });

  const stageStyle: CSSProperties = {
    width: stage.width,
    height: stage.height,
    transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.scale})`,
    ['--checker-size' as string]: `${14 / transform.scale}px`,
  };
  const stageRect = {
    left: transform.x,
    top: transform.y,
    width: stage.width * transform.scale,
    height: stage.height * transform.scale,
  };
  const cursor = spaceHeld || tool === 'move' || !canPaint ? 'grab' : 'none';
  const ringRadius =
    canPaint && plan && image ? brushScreenRadius(brush.radius, image, plan, transform) : 0;
  const pixelated = transform.scale >= 2;
  const showThumb = !original && job?.thumbUrl;

  return (
    <div
      ref={viewportRef}
      className={styles.viewport}
      data-cursor={cursor}
      data-backdrop={view.backdrop}
      aria-label="Image canvas. Scroll or pinch to zoom; hold Space and drag to pan."
      role="group"
    >
      {plan ? (
        <div
          className={`${styles.stage} ${view.backdrop === 'checker' && mode !== 'mask' ? 'checker' : ''}`}
          data-backdrop={view.backdrop}
          data-pixelated={pixelated}
          style={stageStyle}
        >
          {mode === 'compare' ? (
            <canvas
              ref={underRef}
              className={styles.layer}
              style={{ clipPath: `inset(0 0 0 ${view.compare * 100}%)` }}
              aria-hidden="true"
            />
          ) : null}
          <canvas
            ref={mainRef}
            className={styles.layer}
            style={
              mode === 'compare'
                ? { clipPath: `inset(0 ${(1 - view.compare) * 100}% 0 0)` }
                : undefined
            }
            aria-hidden="true"
          />
          <canvas
            ref={overlayRef}
            className={styles.layer}
            width={stage.width}
            height={stage.height}
            aria-hidden="true"
          />
        </div>
      ) : null}

      {showThumb ? (
        <div className={styles.thumbWrap}>
          <img className={styles.thumb} src={job.thumbUrl} alt="" decoding="async" />
        </div>
      ) : null}

      {busy && (plan || showThumb) ? (
        <div className={styles.heat} style={plan ? stageRect : undefined} aria-hidden="true" />
      ) : null}

      {mode === 'compare' && render && !busy ? <CompareHandle stageRect={stageRect} /> : null}

      {hover && ringRadius > 0 && cursor === 'none' ? (
        <div
          className={styles.ring}
          data-mode={tool}
          style={{
            width: ringRadius * 2,
            height: ringRadius * 2,
            transform: `translate(${hover.x - ringRadius}px, ${hover.y - ringRadius}px)`,
            ['--hard' as string]: `${Math.round(brush.hardness * 100)}%`,
          }}
          aria-hidden="true"
        />
      ) : null}

      <BusyOverlay />
    </div>
  );
}
