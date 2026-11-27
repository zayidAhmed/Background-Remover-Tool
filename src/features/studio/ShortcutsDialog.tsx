import { Dialog } from '../../ui/Dialog';
import { Kbd } from '../../ui/controls';
import { SHORTCUTS } from './useShortcuts';
import { useStudioUi } from './studioUi';
import styles from './studio.module.css';

export function ShortcutsDialog() {
  const openDialog = useStudioUi((s) => s.openDialog);
  return (
    <Dialog title="Keyboard shortcuts" onClose={() => openDialog(null)}>
      <dl className={styles.shortcutList}>
        {SHORTCUTS.map((s) => (
          <div key={s.action} style={{ display: 'contents' }}>
            <dt>
              {s.keys.split(/\s{2}|\s(?=[A-Z⌘])/).map((k) => (
                <Kbd key={k}>{k}</Kbd>
              ))}
            </dt>
            <dd>{s.action}</dd>
          </div>
        ))}
      </dl>
    </Dialog>
  );
}
