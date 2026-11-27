/**
 * Ephemeral studio UI state that nothing outside the studio needs (open dialog, held keys).
 * Kept apart from the app store so it is never persisted.
 */
import { create } from 'zustand';

export type StudioDialog = 'models' | 'system' | 'shortcuts' | null;

interface StudioUiState {
  readonly dialog: StudioDialog;
  /** Space held: temporary hand tool. */
  readonly spaceHeld: boolean;
  /** Show the original while held (backslash key / press-and-hold button). */
  readonly peekOriginal: boolean;
  /** On-screen scale of the stage as last laid out (resolves 'fit'). */
  readonly stageScale: number;
  /** Plan scale: source preview pixels per stage pixel (≠ 1 for fixed presets / crops). */
  readonly planScale: number;
  openDialog(dialog: StudioDialog): void;
  setSpaceHeld(held: boolean): void;
  setPeekOriginal(peek: boolean): void;
  setScales(stageScale: number, planScale: number): void;
}

export const useStudioUi = create<StudioUiState>()((set) => ({
  dialog: null,
  spaceHeld: false,
  peekOriginal: false,
  stageScale: 1,
  planScale: 1,
  openDialog: (dialog) => set({ dialog }),
  setSpaceHeld: (spaceHeld) => set({ spaceHeld }),
  setPeekOriginal: (peekOriginal) => set({ peekOriginal }),
  setScales: (stageScale, planScale) =>
    set((s) =>
      s.stageScale === stageScale && s.planScale === planScale ? s : { stageScale, planScale },
    ),
}));
