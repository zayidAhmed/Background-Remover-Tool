/**
 * Export: format and quality, download / copy / share, mask-only and batch ZIP.
 */
import { Archive, Copy, Download, Scan, Share2 } from 'lucide-react';
import { exportActive, exportAllAsZip } from '../../app/controller';
import { useAppStore } from '../../app/store';
import type { ExportFormat } from '../../engine/compose/exportImage';
import { Button, Section, Segmented, Slider } from '../../ui/controls';
import styles from '../adjust/panels.module.css';

const FORMATS: ReadonlyArray<{ value: ExportFormat; label: string }> = [
  { value: 'png', label: 'PNG' },
  { value: 'webp', label: 'WebP' },
  { value: 'jpeg', label: 'JPG' },
];

const canCopy =
  typeof ClipboardItem !== 'undefined' && typeof navigator.clipboard?.write === 'function';
const canShare = typeof navigator.canShare === 'function';

export function ExportPanel() {
  const prefs = useAppStore((s) => s.exportPrefs);
  const setPrefs = useAppStore((s) => s.setExportPrefs);
  const transparent = useAppStore((s) => s.style.background.type === 'transparent');
  const ready = useAppStore((s) => s.render !== null && s.status !== 'exporting');
  const jobCount = useAppStore((s) => s.jobs.length);

  return (
    <>
      <Section title="Format">
        <Segmented
          label="File format"
          value={prefs.format}
          options={FORMATS}
          onChange={(format) => setPrefs({ format })}
          block
        />
        {prefs.format === 'png' ? (
          <p className={styles.note}>Lossless with transparency. Largest files.</p>
        ) : (
          <Slider
            label="Quality"
            value={prefs.quality}
            min={0.5}
            max={1}
            format={(v) => `${Math.round(v * 100)}`}
            onChange={(quality) => setPrefs({ quality })}
          />
        )}
        {prefs.format === 'jpeg' && transparent ? (
          <p className={styles.warning}>
            JPG can’t store transparency, so the background will be white.
          </p>
        ) : null}
      </Section>

      <Section title="Save">
        <div className={styles.stack}>
          <Button
            variant="primary"
            size="large"
            block
            icon={<Download size={17} />}
            disabled={!ready}
            onClick={() => void exportActive('download')}
          >
            Download {FORMATS.find((f) => f.value === prefs.format)?.label}
          </Button>
          <div className={styles.buttonRow}>
            {canCopy ? (
              <Button
                variant="outline"
                icon={<Copy size={14} />}
                disabled={!ready}
                onClick={() => void exportActive('clipboard')}
              >
                Copy
              </Button>
            ) : null}
            {canShare ? (
              <Button
                variant="outline"
                icon={<Share2 size={14} />}
                disabled={!ready}
                onClick={() => void exportActive('share')}
              >
                Share
              </Button>
            ) : null}
            <Button
              variant="outline"
              icon={<Scan size={14} />}
              disabled={!ready}
              onClick={() => void exportActive('download', true)}
            >
              Mask only
            </Button>
          </div>
          <p className={styles.note}>Saved at full resolution. Nothing leaves your device.</p>
        </div>
      </Section>

      {jobCount > 1 ? (
        <Section title="Batch">
          <Button
            variant="secondary"
            block
            icon={<Archive size={15} />}
            disabled={!ready}
            onClick={() => void exportAllAsZip()}
          >
            Download all {jobCount} as ZIP
          </Button>
          <p className={styles.note}>
            Every image is processed with the current settings and style.
          </p>
        </Section>
      ) : null}
    </>
  );
}
