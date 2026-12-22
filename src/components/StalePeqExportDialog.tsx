import { createSignal, Show, For } from "solid-js";
import PeqChangeList from "./PeqChangeList";
import type { BandState } from "../stores/bands";
import Modal from "./Modal";
import { L } from "../lib/i18n";

interface PendingState {
  bands: BandState[];
  resolve: (proceed: boolean) => void;
}

const [_pending, setPending] = createSignal<PendingState | null>(null);

/** Open the modal; resolves true if user clicks "Экспортировать всё равно". */
export function showStaleConfirmDialog(bands: BandState[]): Promise<boolean> {
  if (_pending()) {
    // Resolve any in-flight prompt with cancel before replacing.
    const prev = _pending();
    setPending(null);
    prev?.resolve(false);
  }
  return new Promise((resolve) => {
    setPending({ bands, resolve });
  });
}

function resolveAndClose(value: boolean) {
  const p = _pending();
  setPending(null);
  p?.resolve(value);
}

export default function StalePeqExportDialog() {
  return (
    <Show when={_pending()}>
      {(p) => (
        <Modal
          overlayClass="pn-overlay"
          dialogClass="pn-dialog"
          dialogStyle={{ "min-width": "440px", "max-width": "560px" }}
          titleId="stale-dlg-title"
          onEnter={() => resolveAndClose(true)}
          onEscape={() => resolveAndClose(false)}
        >
          <div class="pn-title" id="stale-dlg-title">
            {L("Проверить PEQ перед экспортом", "Review PEQ before export")}
          </div>
          <div class="peq-confirm">
            <For each={p().bands}>{(b) => <PeqChangeList band={b} named expanded />}</For>
          </div>
          <p>
            {L(
              "В WAV попадут текущие фильтры. Подбор заново не запускается.",
              "WAVs will use the current filters without refitting.",
            )}
          </p>
          <div class="pn-buttons">
            <button class="dlg-btn" onClick={() => resolveAndClose(false)}>
              {L("Отмена", "Cancel")}
            </button>
            <button class="dlg-btn dlg-btn-primary" onClick={() => resolveAndClose(true)}>
              {L("Экспортировать всё равно", "Export anyway")}
            </button>
          </div>
        </Modal>
      )}
    </Show>
  );
}
