/**
 * Always-mounted root for the app layer: global file drop + paste, toasts, and the studio
 * overlay, which is code-split and only loaded when the first image arrives.
 */
import { lazy, Suspense } from 'react';
import { useAppStore } from '../../app/store';
import { GlobalDrop } from '../dropzone/GlobalDrop';
import { Toasts } from '../toasts/Toasts';

const Studio = lazy(() => import('./Studio').then((module) => ({ default: module.Studio })));

export function StudioRoot() {
  const studioOpen = useAppStore((s) => s.studioOpen);
  return (
    <>
      <GlobalDrop />
      {studioOpen ? (
        <Suspense fallback={null}>
          <Studio />
        </Suspense>
      ) : null}
      <Toasts />
    </>
  );
}
