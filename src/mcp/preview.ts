import {readFace,calibration} from "../lib/face-photo";
import {invoke} from "@tauri-apps/api/core";
import {applyRoom,applyBem,setBandMeasurement,setNeedAutoFit} from "../stores/bands";
import {parseBem,bemInfo} from "../lib/bem";
import {currentProjectPath,projectDir} from "../lib/project-io";
import {timingWarnings,applyRew,describePlan,prepareRew} from "../lib/rew";
import {jointPreview} from "../lib/joint-preview";
import type { PeqField, PeqReference } from "../lib/peq-assessment";
import { previewPeq, applyPeqPreview } from "../stores/peq-optimize";
import { modernGeometry, geometryReport, geometryPublic, validateGeometry, type Geometry } from "../lib/geometry";
import { exportSampleRate, appState, applyGeometry } from "../stores/bands";
import { computeAutoAlign } from "../lib/auto-align";
import { applyEdits, asEdit, phasePreview, editStamp } from "../lib/phase-preview";
import { selected, revision } from "./model";
import { requireThat as guard, type Args } from "./schema";

type Commit = { message?: string; run: () => boolean };
type Candidate = { key: string; until: number; select: (variant?: number) => Commit };
const previews = new Map<string, Candidate>();
function remember(key: string, select: Candidate["select"]) {
  guard(key === revision(), "Project changed while computing");
  for (const [id, c] of previews) if (c.key !== key || c.until < Date.now()) previews.delete(id);
  while (previews.size >= 8) previews.delete(previews.keys().next().value!);
  const id = Array.from(crypto.getRandomValues(new Uint32Array(4)), (v) => v.toString(36)).join("-");
  previews.set(id, { key, until: Date.now() + 600000, select });
  return id;
}
export function pendingPreview(a: Args) {
  const item = previews.get(a.preview_id);
  guard(
    item && item.key === revision() && item.until > Date.now(),
    "Preview expired or stale. Recalculate.",
  );
  const c = item.select(a.variant);
  return {
    message: c.message,
    commit: () => {
      guard(item.until > Date.now() && item.key === revision() && c.run(), "Preview expired or stale");
      previews.clear();
    },
  };
}
const timing =
  "Проверьте общую временную опору и уровни замеров. Раздельное вычитание времени пролёта может изменить взаимную задержку.";
export async function preview(name: string, a: Args) {
  const key = revision(),
    stamp = editStamp();
  if(name==="measurement_file_preview"||name==="merge_preview"){
    const b=selected([a.band_id])[0],merge=name==="merge_preview";
    guard(projectDir(),"Open folder project");
    const {measurement,...details}=await invoke<import("../lib/types").MergeResult>("project_measurement",{
      projectPath:currentProjectPath(),first:a.first,second:a.second??null,config:a.config??null});
    guard(measurement.freq.length>0,"No data");
    const preview_id=remember(key,v=>{guard(v===undefined,"No file variant");return {
      message:b.name+" · "+measurement.name+" · "+measurement.freq.length+" · "+(merge?"NF + FF":"inbox")+"\n"+(details.warnings??[]).join("\n")+"\nЗаменить замер и сохранить исходную временную привязку?",
      run:()=>{setBandMeasurement(b.id,measurement);setNeedAutoFit(true);return true}
    }});
    return {preview_id,points:measurement.freq.length,phase:!!measurement.phase?.length,name:measurement.name,...details};
  }
  if(name==="room_preview"){
    const room=structuredClone(a.room);
    await invoke("validate_room",{room,ids:appState.bands.map(b=>b.id)});
    const preview_id=remember(key,v=>{guard(v===undefined,"No room variant");return {message:"Помещение · м · "+JSON.stringify(room),run:()=>applyRoom(room,stamp)}});
    return {preview_id,room,before:appState.room??null};
  }
  if(name==="bem_import_preview"||name==="bem_remove_preview"){
    const b=selected([a.band_id])[0];
    let model=null as import("../lib/bem").Bem|null;
    if(name==="bem_import_preview"){
      guard(projectDir(),"Open folder project");
      const request={projectPath:currentProjectPath(),fileId:a.file_id,sha:a.sha256,offset:0,length:0};
      const meta=await invoke<{relative:string;bytes:number}>("project_files",request);
      guard(/^BEM\/.+\.csv$/i.test(meta.relative)&&meta.bytes<=16*1024*1024,"Select project BEM CSV up to 16 MiB");
      const text=await invoke<string>("project_text",{projectPath:currentProjectPath(),fileId:a.file_id,sha:a.sha256});
      const csv=parseBem(text,meta.relative.split("/").pop()!);
      if(!a.series)return {series:csv.series};
      model=csv.model(a.series);
    }
    const preview_id=remember(key,v=>{guard(v===undefined,"No BEM variant");return {message:b.name+" · BEM · "+(model?a.series:"удалить"),run:()=>applyBem(b.id,model,stamp)}});
    return {preview_id,model:model?bemInfo(model):null};
  }
  if(name==="speaker_photo_preview"){
    guard(appState.geometry&&projectDir(),"Save speaker geometry in a folder project first");
    const g=JSON.parse(JSON.stringify(appState.geometry)) as Geometry;
    const side=[g,g.other].find(x=>x&&(x.side??"R")===a.side);
    guard(side,"Select a configured side");
    const calibrated=a.kind==="calibrated";
    if(calibrated){guard(a.corners&&side.width_mm&&side.height_mm,"Enter measured width, height and corners");calibration(a.corners)}
    else guard(!a.corners,"No calibration for a reference image");
    const data=await invoke<string>("project_image",{projectPath:currentProjectPath(),fileId:a.file_id,sha:a.sha256});
    const jpeg=await readFace(new File([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],"photo"));
    if(calibrated)side.photo={jpeg,corners:structuredClone(a.corners)};
    else side.reference_jpeg=jpeg;
    validateGeometry(g,appState.bands.map(b=>b.id));
    const preview_id=remember(key,v=>{guard(v===undefined,"No photo variant");return {
      message:"Фото АС "+a.side+" · "+a.kind+" · "+a.sha256+" · "+JSON.stringify(a.corners??[])+" · размеры останутся прежними",
      run:()=>applyGeometry(g,stamp)}});
    return {preview_id,sha256:a.sha256,kind:a.kind,side:a.side,corners:a.corners??null,geometry:geometryPublic(g)};
  }
  if(name==="speaker_preview"){
    const g=structuredClone(a.geometry) as Geometry,old=appState.geometry;
    const remove=a.remove_photo;
    if(remove){
      const before=[old,old?.other].find(x=>x&&(x.side??"R")===remove.side);
      guard(before&&(remove.kind==="reference"?before.reference_jpeg:before.photo),"Photo not present");
    }
    for(const side of [old,old?.other]){
      if(!side)continue;
      const target=[g,g.other].find(x=>x&&(x.side??"R")===(side.side??"R"));
      if(side.photo||side.reference_jpeg){
        const drop=remove?.side===(side.side??"R")?remove.kind:null;
        if(!target&&drop&&!(drop==="reference"?side.photo:side.reference_jpeg))continue;
        guard(target,"Keep both sides to retain photos");
        if(side.photo&&drop!=="calibrated"){guard(target.width_mm===side.width_mm&&target.height_mm===side.height_mm,"Recalibrate photo in Studio");target.photo=side.photo}
        if(side.reference_jpeg&&drop!=="reference")target.reference_jpeg=side.reference_jpeg;
      }
    }
    validateGeometry(g,appState.bands.map(b=>b.id));
    const preview_id=remember(key,v=>{guard(v===undefined,"No speaker variant");return {message:(remove?"Удалить фото "+remove.side+" · "+remove.kind+" · ":"")+"Геометрия АС · мм · "+JSON.stringify(geometryPublic(g)),run:()=>applyGeometry(g,stamp)}});
    return {preview_id,before:geometryPublic(old),geometry:geometryPublic(g),geometry_report:geometryReport(g)};
  }
  if(name==="geometry_preview"){
    guard(!modernGeometry(appState.geometry),"Edit wall or tweeter-relative geometry locally in Studio to preserve both sides.");
    const geometry:Geometry|null=structuredClone(a.geometry);
    if(geometry) validateGeometry(geometry,appState.bands.map(b=>b.id));
    const photo=appState.geometry?.photo;
    if(photo&&geometry){
      guard(geometry.width_mm&&geometry.height_mm,"Keep width and height for the calibrated photo");
      geometry.photo=photo;
    }
    const report=geometry?geometryReport(geometry):null;
    const summary=(g?:Geometry|null)=>g?
      [g.width_mm??"—",g.height_mm??"—",g.depth_mm??"—"].join(" × ")+" мм · динамиков "+g.drivers.length:"—";
    const message=(geometry?(photo?"Геометрия АС · фото останется. Сверьте отметки центров.":"Геометрия АС"):(photo?"Удалить геометрию и фото АС?":"Удалить геометрию АС?"))+"\n"+
      summary(appState.geometry)+" → "+summary(geometry)+
      (geometry?"\n"+geometry.drivers.slice(0,8).map((d,i)=>`№${i+1} · ${appState.bands.find(b=>b.id===d.band_id)?.name} · XYZ ${d.x_mm} / ${d.y_mm} / ${d.z_mm} мм`).join("\n"):"")+
      (geometry && geometry.drivers.length>8?"\n…":"")+
      (geometry?.mic?`\nМикрофон · XYZ ${geometry.mic.x_mm} / ${geometry.mic.y_mm} / ${geometry.mic.z_mm} мм`:"")+
      "\nФаза, задержки и замеры сохранятся.";
    const preview_id=remember(key,variant=>{
      guard(variant===undefined,"No geometry variant");
      return {message,run:()=>applyGeometry(geometry,stamp)};
    });
    return {preview_id,before:geometryPublic(appState.geometry),geometry:geometryPublic(geometry),photo_retained:!!geometry?.photo,geometry_report:report};
  }
  if(name==="rew_preview"){
    const plan=await prepareRew(a.assignments,a.port);
    const assignments=describePlan(plan);
    const message="REW · замеры проекта и временная привязка\n"+assignments.map(row=>
      row.name+" · "+(row.replace_primary?(row.previous_primary??"—")+" → "+row.traces.find(t=>t.role==="primary")?.info.title:"сохранить основной")+
      " · всего "+row.traces.length+" · убрать "+row.removed).join("\n")+
      (plan.warnings.length?"\n"+plan.warnings.join("\n"):"");
    const preview_id=remember(key,v=>{
      guard(v===undefined,"No REW variant");
      return {message,run:()=>applyRew(plan)};
    });
    return {preview_id,assignments,timing_warnings:plan.warnings};
  }
  if (name === "phase_preview") {
    const d = await phasePreview(a.lower_band_id);
    const start=appState.bands.findIndex(b=>b.id===a.lower_band_id);
    const warnings=timingWarnings(appState.bands.slice(start,start+2));
    const preview_id = d.limit
      ? null
      : remember(key, (i) => {
          guard(i && d.items[i], "Choose a nonzero variant from this preview");
          const v = d.items[i];
          return {
            message:
              [...warnings,timing].join("\n") +
              "\n" +
              Math.round(d.hz) +
              " Hz · " +
              v.label +
              "\n" +
              (v.warning ?? "") +
              (v.edits.some((e) => e.trims.length)
                ? "\nСохранение фазовой коррекции требует формата Studio v3."
                : ""),
            run: () => applyEdits(v.edits, d.key),
          };
        });
    return {
      preview_id,
      timing_warnings:warnings,
      hz: d.hz,
      delay_limit: d.limit,
      errors: d.errors,
      flight_time_removed: d.removed,
      note: "Δt = upper minus lower. Verify common timing and levels. Pre-floor in dB for lower, upper, pair beyond two periods. GD and sum at crossover.",
      frequencies_hz: a.include_curves ? d.frequencies : undefined,
      variants: d.items.map(({ label, report: r, edits, warning }, variant) => ({
        variant,
        label,
        warning,
        delay_ms: edits.map((e) => 1000 * e.delay),
        delta_us: Math.round((edits[1].delay - edits[0].delay) * 1e6),
        trims: edits.map((e) => e.trims),
        phase_rms_deg: r.rms,
        loss_db: r.loss,
        gd_ms: r.gd,
        sum_db: r.sum,
        pre_floor_db: r.pre,
        neighbor_loss_increase_db: r.neighbor,
        neighbor_check_incomplete: r.unknown,
        sum_curve_db: a.include_curves ? r.curves : undefined,
      })),
    };
  }
  const bs = selected(a.band_ids).filter(
    (b) => b.measurement && (name === "peq_preview" || (b.measurement.phase?.length && b.targetEnabled)),
  );
  guard(bs.length && (!a.band_ids || bs.length === a.band_ids.length), "Missing eligible measurements");
  if (name === "peq_preview") {
    const field: PeqField | undefined = a.mode === "assessed" || a.mode === "joint" ? new Map() : undefined;
    for (const {band_id, ...ref} of (a.references ?? []) as (PeqReference & {band_id:string})[]) {
      guard(field && bs.some(b => b.id === band_id), "References require assessed or joint mode and a selected band");
      guard(ref.kind !== "axis" || ref.distance_cm, "Missing axis distance");
      guard(ref.freq.length === ref.magnitude.length && ref.low < ref.high, "Invalid reference");
      field.set(band_id, [...(field.get(band_id) ?? []), ref]);
    }
    if(a.mode==="joint") return jointPreview(bs,field!);
    const { rows, errors } = await previewPeq(bs, field);
    return {
      preview_id: rows.length && !a.references?.length && !errors.length
        ? remember(key, (i) => {
            guard(i === undefined, "Variant is only used for phase");
            return { run: () => applyPeqPreview(rows) };
          })
        : null,
      errors,
      items: rows.map((r) => ({
        band_id: r.id,
        before: r.old,
        after: r.bands,
        max_error_db: r.result.max_error_db,
        iterations: r.result.iterations,
        assessment: r.assessment,
      })),
    };
  }
  guard(bs.length >= 2, "At least two bands with phase required");
  guard(
    bs.every((b) => !!b.settings?.delay_removed === !!bs[0].settings?.delay_removed),
    "Mixed flight-time compensation",
  );
  const warnings=timingWarnings(bs);
  const { delays } = await computeAutoAlign(bs, exportSampleRate());
  const edits = bs.map((b) => ({ ...asEdit(b), delay: delays[b.id] }));
  guard(
    edits.every((e) => Number.isFinite(e.delay)),
    "Auto alignment did not cover the selected bands",
  );
  const items = edits.map((e, i) => ({
    band_id: e.id,
    before_ms: 1000 * bs[i].alignmentDelay,
    after_ms: e.delay * 1000,
  }));
  return {
    items,
    timing_warnings:warnings,
    flight_time_removed: !!bs[0].settings?.delay_removed,
    preview_id: remember(key, (i) => {
      guard(i === undefined, "Variant is only used for phase");
      return {
        message:
          [...warnings,timing].join("\n") +
          "\n" +
          items.map((r, j) => bs[j].name + " → " + r.after_ms.toFixed(3) + " ms").join("\n"),
        run: () => applyEdits(edits, stamp),
      };
    }),
  };
}
