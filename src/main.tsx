/**
 * App entry for index.html. The landing page itself is static HTML (crawlable without JS);
 * React mounts only the hero drop zone and the studio overlay. The studio code and the
 * engine worker load lazily, so the landing page stays light.
 */
import '@fontsource-variable/bricolage-grotesque';
import '@fontsource-variable/geist';
import './styles/tokens.css';
import './styles/scopes.css';
import './styles/global.css';
import './styles/landing.css';
import './landing/landing';
import { StrictMode, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { initController, prewarmIfCached } from './app/controller';
import { isTierCached } from './app/cache';
import { HeroDropZone } from './features/dropzone/HeroDropZone';
import { StudioRoot } from './features/studio/StudioRoot';

function mount(id: string, node: ReactNode): void {
  const element = document.getElementById(id);
  if (!element) return;
  element.replaceChildren();
  createRoot(element).render(<StrictMode>{node}</StrictMode>);
}

initController();
mount('dropzone-root', <HeroDropZone />);
mount('studio-root', <StudioRoot />);

// Returning visitors: warm the engine up in the background when their model is cached.
const idle = window.requestIdleCallback ?? ((cb: () => void) => window.setTimeout(cb, 1500));
idle(() => void prewarmIfCached(isTierCached));
