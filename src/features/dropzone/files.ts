/**
 * Helpers for getting image files out of drag events, paste events and samples.
 */
import { openFiles } from '../../app/controller';
import { useAppStore } from '../../app/store';

/** `accept` attribute for image pickers. HEIC is listed by extension because MIME support varies. */
export const IMAGE_ACCEPT = 'image/*,.heic,.heif,.avif';

/** Landing-page samples that can be loaded with one click. */
export const SAMPLES: ReadonlyArray<{ readonly id: string; readonly label: string }> = [
  { id: 'portrait', label: 'Portrait with loose hair' },
  { id: 'dog', label: 'Dog on a beach' },
  { id: 'cat', label: 'Fluffy cat' },
  { id: 'car', label: 'Red sports car' },
];

export function sampleThumbUrl(id: string): string {
  return `/samples/${id}-original.webp`;
}

/** True when a drag carries files (rather than text or a link). */
export function dragHasFiles(event: DragEvent | React.DragEvent): boolean {
  return Array.from(event.dataTransfer?.types ?? []).includes('Files');
}

/** Image files from a clipboard paste (screenshots arrive as unnamed PNG blobs). */
export function filesFromClipboard(data: DataTransfer | null): File[] {
  if (!data) return [];
  const files: File[] = [];
  for (const item of Array.from(data.items)) {
    if (item.kind !== 'file') continue;
    const file = item.getAsFile();
    if (!file) continue;
    const named = file.name && file.name !== 'image.png' ? file : renamePasted(file);
    files.push(named);
  }
  return files;
}

function renamePasted(file: File): File {
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const extension = file.type.split('/')[1] ?? 'png';
  return new File([file], `pasted-${stamp}.${extension}`, {
    type: file.type,
    lastModified: Date.now(),
  });
}

/** Downloads a bundled sample and opens it in the studio. */
export async function openSample(id: string): Promise<void> {
  try {
    const response = await fetch(sampleThumbUrl(id));
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const blob = await response.blob();
    openFiles([new File([blob], `${id}.webp`, { type: blob.type || 'image/webp' })]);
  } catch {
    useAppStore.getState().pushToast({
      kind: 'error',
      title: "Couldn't load the sample",
      message: 'Check your connection, or drop one of your own images instead.',
    });
  }
}
