/**
 * Zoom actions shared by the view bar and keyboard shortcuts. Steps start from the scale
 * actually on screen, so zooming out from "fit" never magnifies.
 */
import { useAppStore } from '../../app/store';
import { useStudioUi } from '../studio/studioUi';
import { clampZoom } from './viewportMath';

export function zoomBy(factor: number): void {
  const { view, setView } = useAppStore.getState();
  const base = typeof view.zoom === 'number' ? view.zoom : useStudioUi.getState().stageScale;
  setView({ zoom: clampZoom(base * factor), ...(view.zoom === 'fit' ? { panX: 0, panY: 0 } : {}) });
}

/** Shows the image at 100%: one full-resolution pixel per CSS pixel. */
export function zoomToActualPixels(renderWidth: number, fullWidth: number): void {
  const { planScale } = useStudioUi.getState();
  useAppStore
    .getState()
    .setView({ zoom: clampZoom(fullWidth / (renderWidth * planScale)), panX: 0, panY: 0 });
}

/** Zoom relative to the image's full resolution (for the readout), or null in fit mode. */
export function effectiveZoom(
  stageScale: number,
  planScale: number,
  renderWidth: number,
  fullWidth: number,
): number {
  return (stageScale * planScale * renderWidth) / fullWidth;
}
