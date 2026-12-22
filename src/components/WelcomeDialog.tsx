import { createEffect, createSignal, Show, For, onMount } from "solid-js";
import { invoke } from "@tauri-apps/api/core";
import Modal from "./Modal";
import {McpButton} from "./McpDialog";
import { L } from "../lib/i18n";
import { currentProjectPath, newProject, loadProject, loadProjectFromPath, pathBaseName } from "../lib/project-io";

interface RecentProject {
  path: string;
  name: string;
}

export default function WelcomeDialog() {
  const [recentProjects, setRecentProjects] = createSignal<RecentProject[]>([]);

  let first=true;
  createEffect(()=>{
    if(currentProjectPath()!==null)return;
    if(first){first=false;return}
    void refresh(false);
  });
  onMount(()=>void refresh(true));
  async function refresh(startup:boolean) {
    try {
      const paths = await invoke<string[]>("load_recent_projects");
      const projects: RecentProject[] = paths.map((p) => {
        const filename = pathBaseName(p) || "project.pfproj";
        return { path: p, name: filename.replace(/\.pfproj$/, "") };
      });
      setRecentProjects(projects);
      if(!startup)return;
      const requested = await invoke<string | null>("startup_recent_project");
      if (requested && paths.includes(requested) && currentProjectPath() === null) {
        await loadProjectFromPath(requested);
      }
    } catch (e) {
      console.warn("Failed to load recent projects:", e);
    }
  }

  return (
    <Show when={currentProjectPath() === null}>
      <Modal overlayClass="welcome-overlay" dialogClass="welcome-dialog" titleId="welcome-dlg-title"
        onBackdrop={false}>
          <img src="/logo.png" class="welcome-logo-img" alt="ClearWave Systems" />
          <div class="welcome-logo" id="welcome-dlg-title">PhaseForge Studio</div>
          <div class="welcome-subtitle">{L("DSP-коррекция АС и помещения", "Speaker and room DSP correction")}</div>

          <div class="welcome-actions">
            <McpButton/>
            <button class="dlg-btn dlg-btn-lg dlg-btn-primary" onClick={() => newProject()}>
              {L("Новый проект", "New project")}
            </button>
            <button class="dlg-btn dlg-btn-lg" onClick={() => loadProject()}>
              {L("Открыть проект", "Open project")}
            </button>
          </div>

          <Show when={recentProjects().length > 0}>
            <div class="welcome-recent">
              <div class="welcome-recent-title">{L("Недавние проекты", "Recent projects")}</div>
              <For each={recentProjects()}>
                {(proj) => (
                  <button
                    class="welcome-recent-item"
                    onClick={() => loadProjectFromPath(proj.path)}
                    title={proj.path}
                  >
                    <span class="welcome-recent-name">{proj.name}</span>
                    <span class="welcome-recent-path">{proj.path}</span>
                  </button>
                )}
              </For>
            </div>
          </Show>
      </Modal>
    </Show>
  );
}
