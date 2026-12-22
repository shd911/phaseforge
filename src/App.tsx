import "./App.css";
import "./Studio.css";
import { Junction, junction } from "./components/Junction";
import StudioDialogs from "./components/StudioDialogs";
import McpDialog,{McpButton} from "./components/McpDialog";
import { acquiring, resetStudio, setupStep, startSetup } from "./stores/studio";
import { createSignal, createEffect, onCleanup, Show } from "solid-js";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

import {
  appState,
  activeBand,
  isSum,
  isDirty,
  exportHybridPhase,

  exportSampleRate,
  exportTaps,
} from "./stores/bands";

import { L } from "./lib/i18n";
import { APP_VERSION } from "./lib/version";
import {
  saveProject,
  saveProjectAs,
  loadProject,
  newProject,
  currentProjectPath,
  projectName,
  projectDir,
  confirmIfDirty, flushWizard, projectPreparing,
  pathBaseName,
} from "./lib/project-io";
import { anyModalOpen } from "./lib/dialog-keys";
import { undo, redo, canUndo, canRedo, lastUndoLabel, lastRedoLabel, localizeHistoryLabel } from "./stores/history";
import { peqDragging } from "./stores/bands";
import FileMenu from "./components/FileMenu";
import FrequencyPlot from "./components/FrequencyPlot";
import ControlPanel from "./components/ControlPanel";
import ComplementWarning from "./components/ComplementWarning";
import BandTabs from "./components/BandTabs";
import ProjectNameDialog from "./components/ProjectNameDialog";
import UnsavedChangesDialog from "./components/UnsavedChangesDialog";
import VersionsDialog, { openVersionsDialog } from "./components/VersionsDialog";
import MeasurementAnalysisDialog from "./components/MeasurementAnalysisDialog";
import StalePeqExportDialog from "./components/StalePeqExportDialog";
import HighQWarningPopup from "./components/HighQWarningPopup";
import Toasts from "./components/Toasts";
import { showToast } from "./lib/toast";
import WelcomeDialog from "./components/WelcomeDialog";
import FirSettingsDialog from "./components/FirSettingsDialog";
import { openFirSettings } from "./components/FirSettingsDialog";
import ConvolverSummaryDialog, { openConvolverSummary } from "./components/ConvolverSummaryDialog";
import MergeDialog from "./components/MergeDialog";
import { showMergeDialog, setShowMergeDialog, handleMergeComplete } from "./lib/measurement-actions";


function App() {
  const PANEL_W_MIN = 290;
  const PANEL_W_MAX = 480;
  const readPanelWidth = (): number => {
    try {
      const raw = Number(localStorage.getItem("studio.rightPanelWidth"));
      if (Number.isFinite(raw) && raw >= PANEL_W_MIN && raw <= PANEL_W_MAX) return Math.round(raw);
    } catch (_) { /* ignore */ }
    return 364;
  };
  const [rightPanelWidth, setRightPanelWidth] = createSignal(readPanelWidth());
  const [resizingPanel, setResizingPanel] = createSignal(false);

  function startPanelResize(e: PointerEvent) {
    e.preventDefault();
    const startX = e.clientX;
    const startW = rightPanelWidth();
    setResizingPanel(true);
    const onMove = (ev: PointerEvent) => {
      const next = Math.max(PANEL_W_MIN, Math.min(PANEL_W_MAX, Math.round(startW + (startX - ev.clientX))));
      if (next !== rightPanelWidth()) {
        setRightPanelWidth(next);
        window.dispatchEvent(new Event("resize"));
      }
    };
    const onUp = () => {
      setResizingPanel(false);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      try { localStorage.setItem("studio.rightPanelWidth", String(rightPanelWidth())); } catch (_) { /* ignore */ }
      window.dispatchEvent(new Event("resize"));
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  }
  // Centralized global shortcuts (Cmd on macOS, Ctrl elsewhere). Suspended
  // when focus is in a text-editing surface or any modal dialog is open.
  const isEditableTarget = (t: EventTarget | null): boolean => {
    if (!(t instanceof HTMLElement)) return false;
    const tag = t.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
    return t.isContentEditable;
  };
  // b141.105: every modal registers in one stack (lib/dialog-keys.ts) —
  // the hand-kept list here missed FIR settings, Crossover, Merge, Baffle
  // and Welcome, so ⌘Z/⌘O/⌘N ran underneath them.
  const isModalOpen = anyModalOpen;

  const handleKeys = (e: KeyboardEvent) => {
    if (!(e.metaKey || e.ctrlKey)) return;
    if (isEditableTarget(e.target)) return;
    if (isModalOpen()) return;
    const k = e.key.toLowerCase();
    if (k === "z") {
      if (peqDragging()) return; // mid-drag — let the gesture finish first
      e.preventDefault();
      if (e.shiftKey) redo();
      else undo();
      return;
    }
    if (e.shiftKey && k === "v") {
      e.preventDefault();
      if (projectDir() !== null) openVersionsDialog();
      else showToast(L("Сохраните проект через «Сохранить как…», чтобы создавать версии", "Save the project with “Save As…” to create versions"), "info");
      return;
    }
    if (k === "s") {
      e.preventDefault();
      if (e.shiftKey) saveProjectAs();
      else saveProject();
    } else if (k === "o") {
      e.preventDefault();
      loadProject();
    } else if (k === "n") {
      e.preventDefault();
      newProject();
    }
  };
  window.addEventListener("keydown", handleKeys);
  onCleanup(() => window.removeEventListener("keydown", handleKeys));

  // Window close confirmation: backend prevents close, emits this event;
  // we delegate to confirmIfDirty (same flow as New/Open), then ack the close.
  // b141.143: Dock Quit / ⌘Q come here too — a second request while the
  // question is open must not stack a second dialog.
  let closeAsking = false;
  const unlistenClose = listen("request-close-confirm", async () => {
    if (acquiring()) {
      showToast(L("Остановите замер перед закрытием Studio.","Stop the measurement before closing Studio."),"info");
      return;
    }
    if (closeAsking) return;
    closeAsking = true;
    try {
      if (!projectPreparing() && await flushWizard() && await confirmIfDirty()) {
        await invoke("close_window_now").catch((e) => console.error("close_window_now:", e));
      }
    } finally { closeAsking = false; }
  });
  onCleanup(() => { unlistenClose.then((u) => u()).catch(() => {}); });

  createEffect(() => {
    const pName = projectName();
    const path = currentProjectPath();
    const dirty = isDirty();
    const name = pName ?? (path ? pathBaseName(path) : L("Без названия", "Untitled"));
    document.title = `PhaseForge Studio — ${name}${dirty ? " •" : ""} (${APP_VERSION})`;
  });

  // Plot split removed — all modes now in FrequencyPlot tabs

  createEffect(()=>resetStudio(currentProjectPath()));
  const firBadgeLabel = () => {
    const khz = exportSampleRate() / 1000;
    const srStr = `${Number.isInteger(khz) ? khz : khz.toFixed(1)} ${L("кГц", "kHz")}`;
    const t = exportTaps();
    const tStr = t >= 1024 ? `${t / 1024}K` : String(t);
    return `FIR · ${exportHybridPhase()?L("Гибрид","Hybrid"):L("Обычный","Standard")} · ${srStr} · ${tStr}`;
  };

  // All plot modes now handled by FrequencyPlot tabs (freq/ir/step/gd/export)

  return (
    <div class="app">
      {/* Top Bar */}
      <div class="top-bar">
        <img src="/logo-icon.png" class="top-logo-icon" alt="" />
        <span class="top-logo">PhaseForge Studio</span>
        <div class="top-sep" />
        <FileMenu />
        <button
          class="tb-btn"
          onClick={() => undo()}
          disabled={!canUndo()}
          aria-label={L("Откатить", "Undo")}
          title={canUndo() ? L(`Откатить: ${localizeHistoryLabel(lastUndoLabel()!)}`, `Undo: ${lastUndoLabel()}`) : L("Откатить (нет действий)", "Undo (nothing to undo)")}
        >↶</button>
        <button
          class="tb-btn"
          onClick={() => redo()}
          disabled={!canRedo()}
          aria-label={L("Повторить", "Redo")}
          title={canRedo() ? L(`Повторить: ${localizeHistoryLabel(lastRedoLabel()!)}`, `Redo: ${lastRedoLabel()}`) : L("Повторить (нет действий)", "Redo (nothing to redo)")}
        >↷</button>
        <span class="top-project-name" title={currentProjectPath() ?? L("Без названия", "Untitled")}>
          {projectName() ?? (currentProjectPath()
            ? pathBaseName(currentProjectPath()!)
            : L("Без названия", "Untitled"))}
        </span>
        <span
          class="top-project-dirty-dot"
          style={{ visibility: isDirty() ? "visible" : "hidden" }}
          title={L("Есть несохранённые изменения", "Unsaved changes")}
          aria-hidden={!isDirty()}
        >•</span>
        <div class="top-sep" />
        <div class="studio-grow" />
        <Show when={currentProjectPath()}>
          <button class="tb-btn setup-trigger" onClick={()=>startSetup(setupStep())}
            title={L("Пошаговая настройка","Guided setup")}>{L("Шаги","Steps")}{setupStep()?" · "+setupStep()+"/10":""}</button>
        </Show>
        <McpButton/>
        <button
          class="tb-btn top-fir-btn"
          onClick={openFirSettings}
          title={L("Настройки FIR и контроля (частота дискретизации, длина фильтра, окно, WLS, пик SPL)", "FIR and monitoring settings (sample rate, taps, window, WLS, peak SPL)")}
        >{firBadgeLabel()}</button>
        <button class="tb-btn studio-export" onClick={()=>openConvolverSummary(!!activeBand())}>{L("Экспорт…","Export…")}</button>
      </div>

      {/* Band Tabs */}
      <BandTabs />
      <ComplementWarning />

      {/* Main content row: plots on the left, right panel on the right */}
      <div class="main-content-row">
        <div class="main-content-col">
          {/* Plot area */}
          <main class="plot-area">
            <div class="freq-plot-area" style={{ flex: "1" }}>
              <FrequencyPlot />
            </div>
          </main>

          {/* Bottom panel removed (b126) — controls moved to plot toolbar */}
        </div>

        {/* Right panel: Target + PEQ of the active band. b141.146: none in the
            Σ view — its editing surface is the strip under the plot. */}
        <Show when={isSum()&&junction()}><aside class="right-panel studio-side"><Junction/></aside></Show>
        <Show when={!isSum()}>
          <div
            class={`right-panel-resizer ${resizingPanel() ? "active" : ""}`}
            onPointerDown={startPanelResize}
            title={L("Потяните, чтобы изменить ширину панели", "Drag to resize panel")}
          />
          <div class="right-panel" style={{ width: `${rightPanelWidth()}px` }}>
            <ControlPanel rightPanel={true} />
          </div>
        </Show>
      </div>

      {/* Modal dialogs */}
      <WelcomeDialog />
      <ProjectNameDialog />
      <UnsavedChangesDialog />
      <VersionsDialog />
      <MeasurementAnalysisDialog />
      <Show when={showMergeDialog()}>
        <MergeDialog
          initialSource={activeBand()?.settings?.mergeSource ?? null}
          onClose={() => setShowMergeDialog(false)}
          onMerge={(measurement, source) => {
            void handleMergeComplete(measurement, source);
            setShowMergeDialog(false);
          }}
        />
      </Show>
      <ConvolverSummaryDialog />
      <StudioDialogs />
      <McpDialog/>
      <StalePeqExportDialog />
      <HighQWarningPopup />
      <FirSettingsDialog />
      <Toasts />
    </div>
  );
}

export default App;
