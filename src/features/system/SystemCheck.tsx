/**
 * System check: what the device supports and what ImageForge is using.
 */
import { useEffect } from 'react';
import { CircleCheck, Info } from 'lucide-react';
import { startEngine } from '../../app/controller';
import { useAppStore } from '../../app/store';
import { getModel } from '../../engine/models/manifest';
import { Dialog } from '../../ui/Dialog';
import { useStudioUi } from '../studio/studioUi';
import styles from '../models/models.module.css';

interface Row {
  readonly label: string;
  readonly value: string;
  readonly ok: boolean;
  readonly hint?: string;
}

export function SystemCheck() {
  const openDialog = useStudioUi((s) => s.openDialog);
  const caps = useAppStore((s) => s.capabilities);
  const activeModel = useAppStore((s) => s.activeModel);
  const lastMs = useAppStore((s) => s.render?.ms);

  useEffect(() => {
    void startEngine().catch(() => undefined);
  }, []);

  const gpu = caps?.gpu;
  const rows: Row[] = caps
    ? [
        {
          label: 'WebGPU',
          value: gpu?.available
            ? [gpu.vendor, gpu.architecture].filter(Boolean).join(' · ') || 'Available'
            : 'Not available',
          ok: Boolean(gpu?.available && !gpu.isFallback),
          ...(gpu?.reason
            ? { hint: gpu.reason }
            : gpu?.isFallback
              ? { hint: 'Software adapter: too slow for the GPU models.' }
              : {}),
        },
        {
          label: '16-bit GPU shaders',
          value: gpu?.shaderF16 ? 'Supported' : 'Not supported',
          ok: Boolean(gpu?.shaderF16),
        },
        {
          label: 'Measured GPU speed',
          value: gpu?.gflops ? `${Math.round(gpu.gflops)} GFLOPS` : 'Not measured',
          ok: Boolean(gpu?.gflops),
        },
        {
          label: 'Multithreaded processing',
          value: caps.threads ? `${caps.hardwareConcurrency} cores` : 'Single thread',
          ok: caps.threads,
          ...(caps.threads
            ? {}
            : { hint: 'Cross-origin isolation is off, so the CPU model runs slower.' }),
        },
        {
          label: 'Device memory',
          value: caps.deviceMemoryGB ? `${caps.deviceMemoryGB} GB or more` : 'Not reported',
          ok: (caps.deviceMemoryGB ?? 8) > 4,
        },
        {
          label: 'Offline model storage',
          value: caps.opfs ? 'Available' : 'Unavailable',
          ok: caps.opfs,
          ...(caps.opfs
            ? {}
            : { hint: 'Models are kept in memory and downloaded again next visit.' }),
        },
        {
          label: 'Active model',
          value: activeModel
            ? `${getModel(activeModel.tier).label} on ${activeModel.backend === 'webgpu' ? 'GPU' : 'CPU'}`
            : 'Not loaded yet',
          ok: Boolean(activeModel),
        },
        ...(lastMs !== undefined
          ? [{ label: 'Last edge refinement', value: `${Math.round(lastMs)} ms`, ok: true }]
          : []),
      ]
    : [];

  return (
    <Dialog
      title="System check"
      lede={caps ? 'Everything runs on this device.' : 'Checking your device…'}
      onClose={() => openDialog(null)}
    >
      <ul className={styles.checks}>
        {rows.map((row) => (
          <li key={row.label} className={styles.check} data-ok={row.ok}>
            {row.ok ? (
              <CircleCheck size={16} aria-label="OK" />
            ) : (
              <Info size={16} aria-label="Limited" />
            )}
            <span className={styles.checkLabel}>
              {row.label}
              {row.hint ? <span className={styles.checkHint}>{row.hint}</span> : null}
            </span>
            <span className={styles.checkValue}>{row.value}</span>
          </li>
        ))}
      </ul>
    </Dialog>
  );
}
