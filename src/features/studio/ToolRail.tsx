/**
 * Vertical tool rail (horizontal on small screens): hand, restore and erase brushes, add images.
 */
import { useRef } from 'react';
import { Brush, Eraser, Hand, ImagePlus } from 'lucide-react';
import { openFiles } from '../../app/controller';
import { useAppStore, type Tool } from '../../app/store';
import { IconButton } from '../../ui/controls';
import { IMAGE_ACCEPT } from '../dropzone/files';
import styles from './studio.module.css';

const TOOLS: ReadonlyArray<{ tool: Tool; label: string; shortcut: string; icon: React.ReactNode }> =
  [
    { tool: 'move', label: 'Hand (pan and zoom)', shortcut: 'V', icon: <Hand size={18} /> },
    {
      tool: 'restore',
      label: 'Restore brush: paint back parts of the subject',
      shortcut: 'B',
      icon: <Brush size={18} />,
    },
    {
      tool: 'erase',
      label: 'Erase brush: remove leftover background',
      shortcut: 'E',
      icon: <Eraser size={18} />,
    },
  ];

export function ToolRail() {
  const tool = useAppStore((s) => s.tool);
  const setTool = useAppStore((s) => s.setTool);
  const hasRender = useAppStore((s) => s.render !== null);
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <nav className={styles.rail} aria-label="Tools">
      <div
        className={styles.railGroup}
        role="toolbar"
        aria-label="Editing tools"
        aria-orientation="vertical"
      >
        {TOOLS.map((t) => (
          <IconButton
            key={t.tool}
            label={t.label}
            shortcut={t.shortcut}
            icon={t.icon}
            pressed={tool === t.tool}
            disabled={t.tool !== 'move' && !hasRender}
            onClick={() => setTool(t.tool)}
          />
        ))}
      </div>
      <div className={styles.railGroup}>
        <IconButton
          label="Add more images"
          icon={<ImagePlus size={18} />}
          onClick={() => inputRef.current?.click()}
        />
        <input
          ref={inputRef}
          type="file"
          accept={IMAGE_ACCEPT}
          multiple
          className="visually-hidden"
          tabIndex={-1}
          aria-hidden="true"
          onChange={(e) => {
            if (e.currentTarget.files) openFiles(e.currentTarget.files);
            e.currentTarget.value = '';
          }}
        />
      </div>
    </nav>
  );
}
