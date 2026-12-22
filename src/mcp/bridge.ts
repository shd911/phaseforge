import {drafts} from "../lib/editor-snapshot";
import {summary} from "../lib/rew";
import {capabilities,diagnostics,workflowCommand,workflow,checkedRouting,registryNames} from "./workflow";
import {allowed,register,roleOf} from "./clients";
import {recordStudioEvent,studioEvents,publicMessage} from "../lib/studio-events";
import {acquiring,showSetup,rewBand} from "../stores/studio";
import {series,runningSeries} from "../lib/measurement-series";
import {plotControl,type PlotCommand} from "../lib/plot-controls";
import {filesReport,sourcePreview,savedMeasurements,storeSource} from "./assets";
import {capturePanel,importPanel} from "../lib/capture-controls";
import {referenceMismatch} from "../lib/rew-capture";
import {loadSweep,observedSweep,verifySweep} from "../lib/measurement-sweep";
import {complementIssues,repairMessage,repairComplements,geometryStamp,removalMessage,removalPlan,exportSampleRate,appState} from "../stores/bands";
import {hasDriverData} from "../lib/geometry";
import {preset} from "../lib/hqp";
import {autoPlayerBlock,localPlayer,playerTarget} from "../lib/player-link";
import { createSignal } from "solid-js";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { ask } from "@tauri-apps/plugin-dialog";
import { access, band, revision, busy, setBusy, project, selected, title } from "./model";
import { validate, requireThat as guard, type Args } from "./schema";
import { analyze } from "./analysis";
import { edit } from "./edit";
import {assignedRoom,previewRoom} from "../lib/fdtd";
import {listRew} from "../lib/rew";
import {blockers,checkCapture} from "../lib/rew-capture";
import {openRew} from "../stores/studio";
import { preview, pendingPreview } from "./preview";
import * as IO from "../lib/project-io";
import { APP_VERSION } from "../lib/version";
import { createSnapshotForCurrentProject, restoreSnapshot, type SnapshotEntry } from "../lib/snapshots";
import { handleImportMeasurement, toggleBandMeasurementDelay } from "../lib/measurement-actions";
import { historyEpoch, separateHistoryEdits } from "../stores/history";
import { peqDragging, isDirty } from "../stores/bands";
import { computing, peqStale, peqWarning } from "../stores/peq-optimize";
import { anyModalOpen } from "../lib/dialog-keys";
import { exportAllBandsWav } from "../lib/fir-export";
import { showToast } from "../lib/toast";

export interface Request {
  name: string;
  args: Args;
  ticket: number;
  deadline: number;
  client: string;
  peer?:string;
}
export const [info, setInfo] = createSignal<{ command?: string; error?: string }>();
export const [activity, setActivity] = createSignal<string[]>([]);
export const [showMcp, openMcp] = createSignal(false);
const recents = new Map<string, string>();
const paths = () => invoke<string[]>("load_recent_projects");
const versions = () => invoke<SnapshotEntry[]>("list_snapshots", { projectDir: IO.projectDir() });
const cleanVersion = ({ id, ts, description, app_version }: SnapshotEntry) => ({
  id,
  ts,
  description,
  app_version,
});
const problem = (e: unknown) =>
  String(e)
    .replace(/\/Users\/[^/]+\//g, "~/")
    .slice(0, 1000);
const status = () => ({
  online: true,
  version: APP_VERSION,
  access: access(),
  revision: revision(),
  project: access() === "off" ? undefined : title(),
  busy: busy() || null,
});

async function read(name: string, a: Args) {
  switch (name) {
    case "editor_get":return {drafts:drafts()};
    case "speaker_photo_preview":return preview(name,a);
    case "rew_trace_read":{
      const t=a.source==="capture"?capturePanel()?.trace?.():a.source==="selection"?
        importPanel()?.traces?.().find(r=>r.uuid===a.uuid):
        appState.bands.find(b=>b.id===a.band_id)?.rew?.find(r=>r.uuid===a.uuid);
      guard(t&&t.uuid===a.uuid&&t.info.uuid===a.uuid,"Trace unavailable for this source");
      const m=t.measurement,total=m.freq.length,end=Math.min(total,a.offset+a.length);
      guard(a.offset<total&&m.magnitude.length===total&&(!m.phase||m.phase.length===total),"Invalid trace range");
      return {source:a.source,trace:summary(t),total,offset:a.offset,next:end<total?end:null,
        hz:m.freq.slice(a.offset,end),db:m.magnitude.slice(a.offset,end),degrees:m.phase?.slice(a.offset,end)??null};
    }
    case "plot_get":return {plot:plotControl()?.get()??null};
    case "baffle_preview":return invoke<Record<string,unknown>>("preview_baffle_step",{config:a.config});
    case "measurement_file_preview":case "merge_preview":return preview(name,a);
    case "hqp_files":return filesReport();
    case "hqp_source_preview":return sourcePreview(a);
    case "rew_series_get":{
      const last=series();
      return {series:last??null,remaining:last?.plan.band_ids.slice(last.completed.length)??[],
        resumable:!!capturePanel()?.canResume?.()};
    }
    case "rew_saved":return savedMeasurements();
    case "project_files":case "project_file_info":case "project_file_read":
      guard(IO.projectDir(),"Open a folder project");
      return invoke<Record<string,unknown>>("project_files",{projectPath:IO.currentProjectPath(),fileId:a.file_id??null,sha:a.sha256??null,offset:a.offset??0,length:a.length??0});
    case "rew_selection_get":return {last:capturePanel()?.trace?.()?summary(capturePanel()!.trace!()!):null,selection:importPanel()?.snapshot?.()??null,capture:diagnostics("").measurement.panel};
    case "hqp_recovery_get":return {recovery:diagnostics("").recovery,observed:diagnostics("").player.at};
    case "guide_get":{const d=diagnostics("");return {guide:d.guide,actions:d.actions,measurement:d.measurement}}
    case "studio_events":return studioEvents(a.since);
    case "hqp_registry":return registryNames();
    case "hqp_routing_preview":return checkedRouting(a.routing);
    case "rew_capture_check": {
      const config=await checkCapture(a.port??4735,a.route,a.mode);
      const issues=blockers(config,a.route,a.mode);
      if(a.route==="hqp"&&a.mode==="auto"&&!localPlayer()&&playerTarget()!=="remote")issues.unshift(autoPlayerBlock());
      if(a.route==="hqp"&&!project().hqp)issues.push("HQPlayer · нет схемы защиты и опоры");
      if(a.route==="hqp"){
        const q=appState.hqp;
        try{await verifySweep(IO.currentProjectPath(),config,exportSampleRate(),q?.sweep)}
        catch(e){if(!referenceMismatch(config))issues.push(publicMessage(e))}
        if(playerTarget()==="remote"&&a.mode==="auto"){if(isDirty()||!config.player?.matched)issues.push("Verify package and save routing");}
        else if(!localPlayer()||a.mode!=="auto")issues.push("Проверьте фактический профиль, коммутацию и защиту перед замером в Studio.");
        else if(isDirty()||!q?.rows.some(b=>preset(IO.projectName()??"",b)===config.player?.matrix))
          issues.push("Сохраните проект и подтвердите профиль выбранной полосы.");
      }
      return {route:a.route,mode:a.mode,player_target:a.route==="hqp"?playerTarget():undefined,settings:{...config,wav:config.wav?.split(/[\\/]/).pop()},
        blockers:issues,local_start_required:true};
    }
    case "rew_list":return listRew(a.port);
    case "project_get":
      return {...project(), complement_issues:complementIssues()};
    case "project_recent": {
      const list = await paths();
      for (const [id, p] of recents) if (!list.includes(p)) recents.delete(id);
      return {
        recent: list.map((path) => {
          let recent_id = Array.from(recents).find((r) => r[1] === path)?.[0];
          if (!recent_id) {
            recent_id = Array.from(crypto.getRandomValues(new Uint32Array(3)), (n) => n.toString(36)).join(
              "-",
            );
            recents.set(recent_id, path);
          }
          return { name: IO.pathBaseName(path), recent_id };
        }),
      };
    }
    case "versions_list":
      guard(IO.projectDir(), "No project folder");
      return { versions: (await versions()).map(cleanVersion) };
    case "fdtd_preview":{
      const room=a.room??project().room;
      guard(room,"Supply room or save a room in Studio");
      const pos=assignedRoom(room,a.band_id);
      guard(!room.links?.length||pos.plan,"Enter source coordinates for this band in Studio or supply room explicitly");
      const saved=a.trace_a||a.trace_b||a.repeat_a ? undefined : pos.plan;
      return previewRoom(pos.room,band(a.band_id),a.trace_a??(saved?saved.a??"":undefined),a.trace_b??saved?.b,
        a.threshold_db??pos.plan?.threshold_db??1,a.repeat_a??saved?.repeat);
    }
    case "speaker_preview":case "room_preview":case "bem_import_preview":case "bem_remove_preview":
    case "geometry_preview":
    case "rew_preview":
    case "peq_preview":
    case "phase_preview":
    case "alignment_preview":
      return preview(name, a);
    default:
      return analyze(name, a);
  }
}
async function change(req: Request) {
  const { args: a, name, ticket } = req;
  const check = async () => {
    guard(
      (await invoke<boolean>("mcp_pending", { ticket })) && Date.now() < req.deadline,
      "Request expired",
    );
    guard(
      access() === "edit" && (!req.peer||allowed(req.peer,name,false)) && revision() === a.revision,
      "Write disabled or stale project revision. Refresh project_get.",
    );
    // A paused series may have returned to the selection dialog. A stop
    // never edits history. Keep ticket, grant and revision checks above.
    if(name==="rew_series_stop"||name==="rew_capture_stop"||name==="rew_watch_stop")return;
    guard(
      !computing() &&
        !peqDragging() &&
        !showMcp() && !runningSeries() && !acquiring() &&
        (!IO.currentProjectPath() || !anyModalOpen() ||
          showSetup()&&!rewBand()&&(workflowCommand(name)||name==="rew_capture_open"||name==="project_save") ||
          rewBand()&&workflowCommand(name)&&!!(capturePanel()||name.startsWith("rew_selection_")||name==="rew_capture_next")) &&
        separateHistoryEdits(),
      "Finish active Studio dialog or edit first.",
    );
  };
  const confirm = async (message: string) => {
    guard(
      await ask(message, { title: "PhaseForge Studio · MCP · " + name, kind: "warning" }),
      "User declined",
    );
    await check();
  };
  await check();
  if(workflowCommand(name)&&name!=="hqp_source_import")return workflow(name,a,req.peer??"",check,confirm,{ticket,deadline:req.deadline});
  const oldPath = IO.currentProjectPath(),
    oldEpoch = historyEpoch();
  switch (name) {
    case "rew_capture_open": {
      const id=band(a.band_id).id;
      guard(!a.clear_distance||a.distance_cm===undefined,"Choose distance_cm or clear_distance");
      guard(!a.sum||a.mode==="manual","Sum is manual only");
      openRew(id,{sum:!!a.sum,route:a.route,mode:a.mode,port:a.port??4735,role:a.role,distance_cm:a.distance_cm,...(a.clear_distance?{clear_distance:true}:{})});
      return {band_id:id,route:a.route,mode:a.mode,sum:!!a.sum,local_start_required:true,started:false};
    }
    case "project_open": {
      if (a.recent_id) {
        const path = recents.get(a.recent_id);
        guard(path && (await paths()).includes(path), "Refresh project_recent");
        await confirm("Открыть проект в Studio?\n" + path);
        await IO.loadProjectFromPath(path);
      } else await IO.loadProject();
      guard(oldEpoch !== historyEpoch(), "Open cancelled or failed");
      break;
    }
    case "hqp_source_import":{
      const source=await sourcePreview(a);
      await confirm("Сохранить исходный XML в проекте? "+source.outputs+" · "+source.name);
      return storeSource(a,check);
    }
    case "plot_edit":{
      const plot=plotControl();
      guard(plot&&plot.get().band===a.band_id&&plot.get().tab===a.tab,"Refresh plot_get");
      plot.apply(a as PlotCommand);return {plot:plot.get()};
    }
    case "project_create":{
      const dir=IO.projectDir();
      guard(dir&&!isDirty()&&!IO.wizardSession()&&!/[\\/:]/.test(a.name)&&!a.name.startsWith(".")&&a.name.trim()===a.name,"Save current folder project and choose a plain name");
      guard(!a.labels||a.labels.length===a.band_count,"Need one name per band");
      const parent=dir.slice(0,dir.lastIndexOf("/"));
      guard(parent.length>1,"Choose parent locally");
      await confirm("Создать проект рядом с текущим? "+parent+"/"+a.name+" · "+a.band_count);
      guard(dir===IO.projectDir()&&!isDirty(),"Project changed");
      await IO.createNewProjectAt({name:a.name,bandCount:a.band_count,labels:a.labels,direct:a.route==="direct"},parent);
      guard(IO.currentProjectPath()!==oldPath&&!isDirty(),"Creation failed");
      break;
    }
    case "project_new":
      await IO.newProject();
      guard(oldEpoch !== historyEpoch() && !isDirty(), "Creation cancelled or failed");
      break;
    case "project_save":
      if (a.save_as) {
        await IO.saveProjectAsInner();
        guard(IO.currentProjectPath() !== oldPath, "Save As cancelled");
      } else {
        await confirm(
          "Сохранить изменения в файле проекта?\n" +
            oldPath +
            (hasDriverData(appState.geometry)?"\nФото и модели сохраняются в формате Studio v11.":project().geometry?.side || project().geometry?.datum || project().geometry?.in_wall ? "\nГеометрия АС сохраняется в формате Studio v10." : project().room?.links?.length ? "\nПозиции и привязки FDTD сохраняются в формате Studio v9." : project().room ? "\nКомната сохраняется в проекте Studio v8." : project().hqp ? "\nСхема HQPlayer будет сохранена в формате Studio v7." : project().attachments_v6 ? "\nПроект с фото или BEM будет сохранён в формате Studio v6." : project().geometry ? "\nГеометрия сохраняется в формате Studio v5." : project().rew_format_v4 ? "\nЗамеры REW сохраняются в формате Studio v4." : project().phase_format_v3 ? "\nФормат v3 требует Studio." : ""),
        );
        await IO.saveProjectInner();
      }
      guard(!isDirty(), "Project still has unsaved changes");
      break;
    case "version_create":
      return { version: cleanVersion(await createSnapshotForCurrentProject(a.description)) };
    case "version_restore": {
      guard(IO.projectDir(), "No project folder");
      const v = (await versions()).find((v) => v.id === a.version_id);
      guard(v, "Unknown version");
      await confirm("Создать резервную версию и восстановить «" + v.description + "» в окне Studio?");
      await restoreSnapshot(v.id, true, "Before MCP restore · " + new Date().toISOString());
      break;
    }
    case "measurement_import": {
      const b = band(a.band_id),
        prev = b.measurement;
      await handleImportMeasurement(b.id);
      guard(b.measurement && b.measurement !== prev, "Measurement import cancelled or failed");
      break;
    }
    case "measurement_timing": {
      const b = band(a.band_id);
      guard(b.measurement?.phase?.length, "Measurement phase required");
      if (!!b.settings?.delay_removed !== a.remove) {
        await confirm(
          b.name + " · " + (a.remove ? "Вычесть время пролёта?" : "Вернуть исходную фазу замера?"),
        );
        await toggleBandMeasurementDelay(b.id);
        guard(!!b.settings?.delay_removed === a.remove, "Timing change failed");
      }
      break;
    }
    case "export_target_txt": {
      const b=band(a.band_id),dir=IO.projectDir();
      guard(dir,"Project folder required");
      const [freq,response]=await invoke<[number[],{magnitude:number[]}]>("evaluate_target_standalone",
        {target:b.target,nPoints:512,fMin:10,fMax:24000});
      guard(freq.length===512&&response.magnitude.length===freq.length&&
        freq.every((x,i)=>Number.isFinite(x)&&x>0&&(!i||x>freq[i-1]))&&response.magnitude.every(Number.isFinite),"Invalid target data");
      await confirm("Экспортировать цель "+b.name+" в REW TXT · 512 точек · от 10 до 24000 Гц?");
      const folder=await invoke<string>("mcp_export_dir",{projectDir:dir});
      await check();
      await invoke("export_target_txt",{path:folder+"/target.txt",freq,magnitude:response.magnitude});
      return {relative:"export/"+IO.pathBaseName(folder)+"/target.txt",band_id:b.id,points:freq.length,revision_at_export:a.revision};
    }
    case "export_wav": {
      const bs = selected(a.band_ids),
        dir = IO.projectDir();
      guard(dir, "Project folder required");
      const active = bs.filter((b) => b.targetEnabled);
      guard(active.length, "All targets disabled");
      const stale = active.filter(peqStale).map((b) => b.name+" · "+peqWarning(b));
      guard(!stale.length || a.allow_stale, "Review stale PEQ first. Use allow_stale only after review.");
      await confirm(
        "Экспортировать WAV в новую подпапку export?\n" +
          active.map((b) => b.name).join(", ") +
          (stale.length ? "\nПроверьте PEQ · " + stale.join("\n") : ""),
      );
      const targetDir = await invoke<string>("mcp_export_dir", { projectDir: dir });
      await check();
      const result = await exportAllBandsWav(bs, { targetDir, beforeWrite:check, staleOf: peqWarning });
      guard(result, "Export cancelled");
      const folder = "export/" + IO.pathBaseName(targetDir);
      const rows = result.summary.rows.map((row) => ({ ...row, savedPath: folder + "/" + row.fileName }));
      return { folder, summary: { ...result.summary, rows }, revision_at_export: a.revision };
    }
    case "preview_apply": {
      const p = pendingPreview(a);
      if (p.message) await confirm(p.message + "\nПрименить изменения?");
      p.commit();
      break;
    }
    case "crossover_repair": {
      guard(complementIssues().length, "No incompatible 1 − H sections");
      const stamp = geometryStamp();
      await confirm(repairMessage());
      guard(repairComplements(stamp), "Stale or busy project");
      break;
    }
    default:
      if (name === "band_remove") {
        const plan = removalPlan(a.band_id);
        if (plan && !plan.valid) throw Error(plan.note);
        await confirm(removalMessage(a.band_id, band(a.band_id).name));
      }
      if (name === "settings_edit")
        await confirm(
          "Изменить настройки проекта? Они вне истории отмены.\n" +
            Object.entries(a)
              .filter(([k]) => k !== "revision")
              .map(([k, v]) => k + " = " + v)
              .join("\n"),
        );
      edit(name, a);
  }
  return project();
}
export async function execute(req: Request) {
  const { name, args } = req;
  const readOnly = validate(name, args);
  const peer=req.peer??"";
  if(peer)register(peer,req.client);
  if(name==="studio_status"){
    if(peer&&roleOf(peer)==="blocked")return {online:true,access:"off",role:"blocked"};
    return {...status(),api:1,peer,role:peer?roleOf(peer):access()};
  }
  guard(access() !== "off", "MCP is disabled in Studio");
  guard(peer||!["project_file_read","hqp_volume","rew_capture_start","rew_series_start","rew_series_resume"].includes(name),"Local client permission required");
  guard(!peer||allowed(peer,name,readOnly),"Access denied for this client");
  guard(!busy(), "Studio is processing another call");
  guard(readOnly || access() === "edit", "MCP is read-only. Enable editing locally in Studio.");
  guard(
    IO.currentProjectPath() || ["studio_capabilities","studio_diagnostics","studio_events","project_new", "project_open", "project_recent", "rew_list", "rew_capture_check"].includes(name),
    "Open a Studio project first.",
  );
  const start = revision();
  guard(readOnly || args.revision === start, "Stale revision. Refresh project_get.");
  setBusy(name);
  try {
    const current=IO.currentProjectPath();
    if(name==="studio_diagnostics"&&current&&observedSweep(current)===undefined)
      await loadSweep(current).catch(()=>null);
    const data = name==="studio_capabilities"?capabilities(peer):name==="studio_diagnostics"?diagnostics(peer):
      readOnly ? await read(name, args) : await change(req);
    guard(peer||!["project_file_read","hqp_volume","rew_capture_start","rew_series_start","rew_series_resume"].includes(name),"Local client permission required");
  guard(!peer||allowed(peer,name,readOnly),"Access revoked");
    if (readOnly)
      guard(
        start === revision() && access() !== "off",
        "Project or access changed during computation. Retry.",
      );
    if (!readOnly && name !== "studio_view") showToast("MCP · " + name, "info", 3000);
    // Serialize before giving control back to the webview so no Solid proxy
    // or later UI edit can change a value after its revision was checked.
    return JSON.parse(JSON.stringify({ revision: revision(), ...data }));
  } finally {
    if (!readOnly) separateHistoryEdits();
    setBusy("");
  }
}
export async function startBridge() {
  const unlisten = await listen<Request>("studio-mcp", async ({ payload }) => {
    let reply;
    try {
      guard(payload.peer&&payload.peer!=="unidentified","OS client identity required");
      reply = { data: await execute(payload) };
    } catch (e) {
      reply = { error: publicMessage(problem(e)) };
    }
    if(!["studio_events","studio_diagnostics","studio_status"].includes(payload.name))
      recordStudioEvent(payload.name,reply.error);
    const line = [
      new Date().toLocaleTimeString(),
      publicMessage(payload.client),
      payload.name,
      reply.error ? "×" : "✓",
    ].join("  ·  ");
    setActivity((old) => [line, ...old].slice(0, 12));
    await invoke("mcp_reply", { ticket: payload.ticket, reply }).catch(() => {});
  });
  try {
    setInfo(await invoke("mcp_info"));
  } catch (e) {
    setInfo({ error: problem(e) });
  }
  return unlisten;
}
