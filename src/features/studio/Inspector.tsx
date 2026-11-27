/**
 * Right-hand inspector with tabbed panels (bottom sheet on small screens).
 * Implements the ARIA tabs pattern with arrow-key navigation.
 */
import { useId, useRef } from 'react';
import { Crop, Download, Image as ImageIcon, SlidersHorizontal, Sparkles } from 'lucide-react';
import { useAppStore, type InspectorTab } from '../../app/store';
import { BackgroundPanel } from '../adjust/BackgroundPanel';
import { CanvasPanel } from '../adjust/CanvasPanel';
import { EffectsPanel } from '../adjust/EffectsPanel';
import { RefinePanel } from '../adjust/RefinePanel';
import { ExportPanel } from '../export/ExportPanel';
import styles from './studio.module.css';

const TABS: ReadonlyArray<{ id: InspectorTab; label: string; icon: React.ReactNode }> = [
  { id: 'refine', label: 'Refine', icon: <SlidersHorizontal size={15} /> },
  { id: 'background', label: 'Background', icon: <ImageIcon size={15} /> },
  { id: 'effects', label: 'Effects', icon: <Sparkles size={15} /> },
  { id: 'canvas', label: 'Canvas', icon: <Crop size={15} /> },
  { id: 'export', label: 'Export', icon: <Download size={15} /> },
];

function Panel({ tab }: { readonly tab: InspectorTab }) {
  switch (tab) {
    case 'refine':
      return <RefinePanel />;
    case 'background':
      return <BackgroundPanel />;
    case 'effects':
      return <EffectsPanel />;
    case 'canvas':
      return <CanvasPanel />;
    case 'export':
      return <ExportPanel />;
  }
}

export function Inspector() {
  const tab = useAppStore((s) => s.inspectorTab);
  const setTab = useAppStore((s) => s.setInspectorTab);
  const hasRender = useAppStore((s) => s.render !== null);
  const baseId = useId();
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const focusTab = (index: number): void => {
    const next = TABS[(index + TABS.length) % TABS.length];
    if (!next) return;
    setTab(next.id);
    tabRefs.current[(index + TABS.length) % TABS.length]?.focus();
  };

  return (
    <aside className={styles.inspector} aria-label="Adjustments">
      <div className={styles.tabs} role="tablist" aria-label="Adjustment panels">
        {TABS.map((t, index) => (
          <button
            key={t.id}
            ref={(el) => {
              tabRefs.current[index] = el;
            }}
            id={`${baseId}-tab-${t.id}`}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            aria-controls={`${baseId}-panel`}
            tabIndex={tab === t.id ? 0 : -1}
            className={styles.tab}
            onClick={() => setTab(t.id)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowRight' || e.key === 'ArrowDown') focusTab(index + 1);
              else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') focusTab(index - 1);
              else if (e.key === 'Home') focusTab(0);
              else if (e.key === 'End') focusTab(TABS.length - 1);
              else return;
              e.preventDefault();
            }}
          >
            {t.icon}
            <span>{t.label}</span>
          </button>
        ))}
      </div>
      <div
        id={`${baseId}-panel`}
        role="tabpanel"
        aria-labelledby={`${baseId}-tab-${tab}`}
        className={styles.panel}
        data-disabled={!hasRender}
        // Panels stay interactive before the first result so settings can be prepared.
        tabIndex={-1}
      >
        <Panel tab={tab} />
      </div>
    </aside>
  );
}
