/**
 * The landing hero's drop target: drag-and-drop, click to browse, paste hint and
 * one-click samples. The page-wide drop/paste handling lives in GlobalDrop.
 */
import { useRef, useState } from 'react';
import { ImagePlus, ShieldCheck } from 'lucide-react';
import { openFiles } from '../../app/controller';
import { Kbd } from '../../ui/controls';
import { dragHasFiles, IMAGE_ACCEPT, openSample, sampleThumbUrl, SAMPLES } from './files';
import styles from './dropzone.module.css';

const IS_MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform);

export function HeroDropZone() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const depth = useRef(0);

  return (
    <div className={`${styles.hero} scope-paper`}>
      <div
        className={styles.target}
        data-dragging={dragging}
        onDragEnter={(e) => {
          if (!dragHasFiles(e)) return;
          e.preventDefault();
          depth.current += 1;
          setDragging(true);
        }}
        onDragOver={(e) => {
          if (!dragHasFiles(e)) return;
          e.preventDefault();
          e.dataTransfer.dropEffect = 'copy';
        }}
        onDragLeave={() => {
          depth.current = Math.max(0, depth.current - 1);
          if (depth.current === 0) setDragging(false);
        }}
        onDrop={(e) => {
          // GlobalDrop's window listener opens the files and resets the page overlay.
          e.preventDefault();
          depth.current = 0;
          setDragging(false);
        }}
      >
        <span className={styles.glow} aria-hidden="true" />
        <button type="button" className={styles.pick} onClick={() => inputRef.current?.click()}>
          <span className={styles.pickIcon} aria-hidden="true">
            <ImagePlus size={28} strokeWidth={1.6} />
          </span>
          <span className={styles.pickTitle}>Drop an image to remove its background</span>
          <span className={styles.pickSub}>
            or <span className={styles.pickLink}>browse files</span>, or paste with{' '}
            <Kbd>{IS_MAC ? '⌘' : 'Ctrl'}</Kbd>
            <Kbd>V</Kbd>
          </span>
          <span className={styles.formats}>
            JPG · PNG · WebP · AVIF · HEIC, up to 50 megapixels, several at once
          </span>
        </button>
        <input
          ref={inputRef}
          className="visually-hidden"
          type="file"
          accept={IMAGE_ACCEPT}
          multiple
          tabIndex={-1}
          aria-hidden="true"
          onChange={(e) => {
            if (e.currentTarget.files) openFiles(e.currentTarget.files);
            e.currentTarget.value = '';
          }}
        />
        <p className={styles.private}>
          <ShieldCheck size={15} aria-hidden="true" />
          Processed on your device. Nothing is uploaded.
        </p>
      </div>

      <div className={styles.samples}>
        <span className={styles.samplesLabel} id="sample-label">
          No image handy? Try one:
        </span>
        <ul className={styles.sampleList} aria-labelledby="sample-label">
          {SAMPLES.map((sample) => (
            <li key={sample.id}>
              <button
                type="button"
                className={styles.sample}
                aria-label={`Try the sample: ${sample.label}`}
                title={sample.label}
                onClick={() => void openSample(sample.id)}
              >
                <img
                  src={sampleThumbUrl(sample.id)}
                  alt=""
                  width={56}
                  height={56}
                  loading="lazy"
                  decoding="async"
                />
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
