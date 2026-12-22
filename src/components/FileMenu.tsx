import { createSignal, onMount, onCleanup, Show, For } from "solid-js";
import { invoke } from "@tauri-apps/api/core";
import {
  saveProject,
  saveProjectAs,
  loadProject,
  loadProjectFromPath,
  newProject,
  projectDir,
} from "../lib/project-io";
import { openVersionsDialog } from "./VersionsDialog";
import { showToast } from "../lib/toast";
import { L, lang, setLang } from "../lib/i18n";
import { exportHybridPhase, setExportHybridPhase, appState } from "../stores/bands";
import { computing } from "../stores/peq-optimize";
import { openRoom, openMatrixWizard,startSetup, setupStep, openFit, openGeometry, openRew } from "../stores/studio";

export default function FileMenu() {
  const [isOpen, setIsOpen] = createSignal(false);
  const [recentPaths, setRecentPaths] = createSignal<string[]>([]);
  const [showRecent, setShowRecent] = createSignal(false);

  let menuRef: HTMLDivElement | undefined;

  // Load recent projects list when menu opens
  async function loadRecent() {
    try {
      const paths = await invoke<string[]>("load_recent_projects");
      setRecentPaths(paths);
    } catch (e) {
      console.warn("Failed to load recent projects:", e);
      setRecentPaths([]);
    }
  }

  function toggleMenu() {
    const opening = !isOpen();
    setIsOpen(opening);
    setShowRecent(false);
    if (opening) loadRecent();
  }

  // Close on click outside
  function handleClickOutside(e: MouseEvent) {
    if (menuRef && !menuRef.contains(e.target as Node)) {
      setIsOpen(false);
      setShowRecent(false);
    }
  }
  onMount(() => document.addEventListener("mousedown", handleClickOutside));
  onCleanup(() => document.removeEventListener("mousedown", handleClickOutside));

  function closeMenu() {
    setIsOpen(false);
    setShowRecent(false);
  }

  async function handleNew() {
    closeMenu();
    await newProject();
  }

  async function handleOpen() {
    closeMenu();
    await loadProject();
  }

  async function handleSave() {
    closeMenu();
    await saveProject();
  }

  async function handleSaveAs() {
    closeMenu();
    await saveProjectAs();
  }

  async function handleOpenRecent(path: string) {
    closeMenu();
    try {
      await loadProjectFromPath(path);
    } catch (e) {
      console.error("Failed to open recent project:", e);
    }
  }

  async function handleClearRecent() {
    try {
      await invoke("clear_recent_projects");
      setRecentPaths([]);
    } catch (e) {
      console.warn("Failed to clear recent:", e);
    }
    setShowRecent(false);
  }

  const shortPath = (path: string) => {
    const parts = path.split(/[\\/]/);
    if (parts.length <= 3) return path;
    return ".../" + parts.slice(-2).join("/");
  };

  // Debounce for submenu hover
  let recentTimer: number | undefined;

  function onRecentEnter() {
    clearTimeout(recentTimer);
    setShowRecent(true);
  }

  function onRecentLeave() {
    recentTimer = window.setTimeout(() => setShowRecent(false), 150);
  }

  return (
    <div class="file-menu-dropdown" ref={menuRef}>
      <button
        class={`tb-btn file-menu-trigger ${isOpen() ? "active" : ""}`}
        onClick={toggleMenu}
      >
        {L("Проект", "Project")}
      </button>

      <Show when={isOpen()}>
        <div class="file-menu">
          <button class="file-menu-item" onClick={handleNew}>
            <span class="file-menu-label">{L("Новый проект", "New project")}</span>
            <span class="file-menu-shortcut">{"\u2318"}N</span>
          </button>

          <button class="file-menu-item" onClick={handleOpen}>
            <span class="file-menu-label">{L("Открыть…", "Open…")}</span>
            <span class="file-menu-shortcut">{"\u2318"}O</span>
          </button>

          {/* Recent Projects submenu */}
          <div
            class="file-menu-item file-menu-submenu-trigger"
            onMouseEnter={onRecentEnter}
            onMouseLeave={onRecentLeave}
            // b141.38: hover was the only way in. Focus/Enter/→ open it, and
            // it closes once focus leaves the trigger and its submenu.
            role="button"
            tabIndex={0}
            aria-haspopup="menu"
            aria-expanded={showRecent()}
            onFocus={onRecentEnter}
            onFocusOut={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) onRecentLeave();
            }}
            onKeyDown={(e) => {
              if (e.target !== e.currentTarget) return;
              if (e.key === "Enter" || e.key === " " || e.key === "ArrowRight") {
                e.preventDefault();
                onRecentEnter();
                const first = e.currentTarget.querySelector<HTMLElement>(".file-submenu button");
                first?.focus();
              }
            }}
          >
            <span class="file-menu-label">{L("Недавние проекты", "Recent projects")}</span>
            <span class="file-menu-arrow">{"\u25B6"}</span>

            <Show when={showRecent()}>
              <div
                class="file-submenu"
                onMouseEnter={onRecentEnter}
                onMouseLeave={onRecentLeave}
              >
                <Show when={recentPaths().length > 0} fallback={
                  <span class="file-menu-item file-menu-disabled">{L("Нет недавних проектов", "No recent projects")}</span>
                }>
                  <For each={recentPaths()}>
                    {(path) => (
                      <button
                        class="file-menu-item"
                        onClick={() => handleOpenRecent(path)}
                        title={path}
                      >
                        {shortPath(path)}
                      </button>
                    )}
                  </For>
                  <div class="file-menu-sep" />
                  <button class="file-menu-item" onClick={handleClearRecent}>
                    {L("Очистить список", "Clear list")}
                  </button>
                </Show>
              </div>
            </Show>
          </div>

          <div class="file-menu-sep" />

          <button
            class="file-menu-item"
            onClick={handleSave}
            title={L("Сохранить проект (⌘S)", "Save project (⌘S)")}
          >
            <span class="file-menu-label">{L("Сохранить", "Save")}</span>
            <span class="file-menu-shortcut">{"\u2318"}S</span>
          </button>

          <button
            class="file-menu-item"
            onClick={handleSaveAs}
            title={L("Сохранить проект под новым именем (⇧⌘S)", "Save project under a new name (⇧⌘S)")}
          >
            <span class="file-menu-label">{L("Сохранить как…", "Save As…")}</span>
            <span class="file-menu-shortcut">{"\u21E7\u2318"}S</span>
          </button>

          <div class="file-menu-sep" />

          <button class="file-menu-item" disabled={computing()||!appState.bands.length}
            onClick={()=>{closeMenu();startSetup(setupStep())}}>
            {L("Пошаговая настройка…","Guided setup…")}</button>
          <button class="file-menu-item" disabled={computing()||!appState.bands.length}
            onClick={()=>{closeMenu();openGeometry(true)}}>
            {L("Геометрия АС…","Speaker geometry…")}</button>
          <button class="file-menu-item" disabled={computing()||!appState.bands.length}
            onClick={()=>{closeMenu();openRoom(true)}}>
            {L("Комната и замеры · FDTD…","Room and measurements · FDTD…")}</button>
          <button class="file-menu-item" disabled={computing()||!appState.bands.length}
            onClick={()=>{closeMenu();openMatrixWizard(true)}}>
            {L("HQPlayer · каналы и защита…","HQPlayer · routing and protection…")}</button>
          <button class="file-menu-item" disabled={computing()||!appState.bands.length}
            onClick={()=>{closeMenu();openRew(appState.bands.find(b=>b.id===appState.activeBandId)?.id??appState.bands[0].id)}}>
            {L("Замеры из REW…","REW measurements…")}</button>
          <button class="file-menu-item" disabled={computing()||!appState.bands.some(b=>b.measurement)}
            onClick={()=>{closeMenu();openFit({})}}>{L("Подобрать PEQ для всех полос…","Fit PEQ for all bands…")}</button>
          <button class="file-menu-item" disabled={computing()||appState.bands.length<2}
            onClick={()=>{closeMenu();openFit({joint:true})}}>{L("Подобрать PEQ и фазу для всех полос…","Fit PEQ and phase for all bands…")}</button>
          <button class="file-menu-item" disabled={computing()} onClick={()=>{
            closeMenu();setExportHybridPhase(!exportHybridPhase());
            showToast(L("Режим подбора изменён. Существующие PEQ сохранены.","Fit mode changed. Existing PEQ kept."),"info");
          }}>{exportHybridPhase()?L("Обычный режим · оставить PEQ","Standard mode · keep PEQ"):L("Гибридный режим · оставить PEQ","Hybrid mode · keep PEQ")}</button>
          <button class="file-menu-item" onClick={()=>{closeMenu();setLang(lang()==="ru"?"en":"ru")}}>{lang()==="ru"?"Язык · English":"Language · Русский"}</button>
          <div class="file-menu-sep" />
          <button
            class="file-menu-item"
            onClick={() => { closeMenu(); openVersionsDialog(); }}
            disabled={projectDir() === null}
            title={projectDir() === null
              ? L("Сохраните проект через «Сохранить как…», чтобы создавать версии", "Use “Save As…” first to create versions")
              : L("Управление именованными версиями проекта (⇧⌘V)", "Manage named project versions (⇧⌘V)")}
          >
            <span class="file-menu-label">{L("Версии…", "Versions…")}</span>
            <span class="file-menu-shortcut">{"\u21E7\u2318"}V</span>
          </button>

          <div class="file-menu-sep" />

          <button
            class="file-menu-item"
            title={L("Журнал работы программы: ошибки, предупреждения, диагностика", "App log: errors, warnings, diagnostics")}
            onClick={async () => {
              closeMenu();
              try { await invoke("reveal_log_file"); }
              catch (e) { showToast(L(`Не удалось открыть журнал: ${e}`, `Could not open the log: ${e}`), "warn"); }
            }}
          >
            <span class="file-menu-label">{L("Показать журнал…", "Show log…")}</span>
          </button>
        </div>
      </Show>
    </div>
  );
}
