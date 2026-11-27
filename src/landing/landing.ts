/**
 * Landing and legal page behaviour (vanilla, no framework): colour-theme toggle, the
 * before/after compare sliders, a footer year and graceful handling of missing samples.
 */

export type ThemeMode = 'system' | 'light' | 'dark';

export const THEME_STORAGE_KEY = 'imageforge:theme';
const THEME_ORDER: readonly ThemeMode[] = ['system', 'light', 'dark'];
const THEME_LABEL: Record<ThemeMode, string> = {
  system: 'system',
  light: 'light',
  dark: 'dark',
};

/** Reads the saved theme; anything unexpected (or blocked storage) means "system". */
export function readThemeMode(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    return saved === 'light' || saved === 'dark' ? saved : 'system';
  } catch {
    return 'system';
  }
}

/** Applies a theme to the document root (`data-theme`, absent for system). */
export function applyThemeMode(
  mode: ThemeMode,
  root: HTMLElement = document.documentElement,
): void {
  if (mode === 'system') delete root.dataset.theme;
  else root.dataset.theme = mode;
}

function saveThemeMode(mode: ThemeMode): void {
  try {
    if (mode === 'system') localStorage.removeItem(THEME_STORAGE_KEY);
    else localStorage.setItem(THEME_STORAGE_KEY, mode);
  } catch {
    // Storage can be blocked (private mode, policies); the theme still applies for this page.
  }
}

/** The mode after `mode` in the toggle cycle: system → light → dark → system. */
export function nextThemeMode(mode: ThemeMode): ThemeMode {
  const index = THEME_ORDER.indexOf(mode);
  return THEME_ORDER[(index + 1) % THEME_ORDER.length] ?? 'system';
}

function initThemeToggle(): void {
  const button = document.getElementById('theme-toggle');
  if (!(button instanceof HTMLButtonElement)) return;
  const render = (mode: ThemeMode): void => {
    const label = `Colour theme: ${THEME_LABEL[mode]}. Switch to ${THEME_LABEL[nextThemeMode(mode)]}`;
    button.dataset.mode = mode;
    button.setAttribute('aria-label', label);
    button.title = label;
  };
  render(readThemeMode());
  button.addEventListener('click', () => {
    const mode = nextThemeMode(readThemeMode());
    applyThemeMode(mode);
    saveThemeMode(mode);
    render(mode);
  });
}

/** Wires every `[data-compare]` figure: the range input drives the `--pos` clip. */
export function initCompareSliders(root: ParentNode = document): void {
  for (const figure of root.querySelectorAll<HTMLElement>('[data-compare]')) {
    const frame = figure.querySelector<HTMLElement>('.compare__frame');
    const range = figure.querySelector<HTMLInputElement>('.compare__range');
    if (!frame || !range) continue;
    const update = (): void => {
      const pos = Number(range.value);
      frame.style.setProperty('--pos', `${pos}%`);
      range.setAttribute('aria-valuetext', `${pos}% original, ${100 - pos}% cut-out`);
    };
    range.addEventListener('input', update);
    update();
  }
}

/** Hides broken-image glyphs (and the slider) until the sample images exist. */
function watchSampleImages(root: ParentNode = document): void {
  for (const container of root.querySelectorAll<HTMLElement>('[data-compare], .card__visual')) {
    for (const img of container.querySelectorAll('img')) {
      const markMissing = (): void => container.setAttribute('data-missing', '');
      if (img.complete && img.naturalWidth === 0 && img.currentSrc) markMissing();
      else img.addEventListener('error', markMissing, { once: true });
    }
  }
}

function fillYears(): void {
  const year = String(new Date().getFullYear());
  for (const element of document.querySelectorAll('[data-year]')) element.textContent = year;
}

function init(): void {
  document.documentElement.classList.add('js');
  initThemeToggle();
  initCompareSliders();
  watchSampleImages();
  fillYears();
}

// Apply the saved theme immediately to minimise a flash of the wrong theme.
applyThemeMode(readThemeMode());
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init, { once: true });
} else {
  init();
}
