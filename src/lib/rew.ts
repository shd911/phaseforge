import {trustFloor} from "./hqp";
import {invoke} from "@tauri-apps/api/core";
import {batch} from "solid-js";
import {unwrap} from "solid-js/store";
import {appState,dirtyGeneration,setBandRew,type BandState} from "../stores/bands";
import {historyEpoch,historyGroup,separateHistoryEdits} from "../stores/history";
import {L} from "./i18n";
import type {Measurement} from "./types";
import type {PeqReference} from "./peq-assessment";

export interface RewInfo {
  studioCapture?:import("./rew-capture").CaptureSource;
  uuid:string;title:string;index?:number;groupName?:string;date?:string;
  startFreq?:number;endFreq?:number;sampleRate?:number;timingReference?:string;
  cumulativeIRShiftSeconds?:number;timeOfIRStartSeconds?:number;timeOfIRPeakSeconds?:number;
  timingOffset?:number;delay?:number;clockAdjustmentPPM?:number;smoothing?:string;
}
export interface RewChoice {
  uuid:string; role:"primary"|"support"|"stored";
  low?:number|null; high?:number|null; distance_cm?:number|null; refresh?:boolean;
}
export interface RewTrace extends RewChoice {
  info:RewInfo;
  ir:{available:boolean;startTime?:number;sampleRate?:number;timingReference?:string;
    timingOffset?:number;delay?:number;timingRefTime?:number;sampleInterval?:number};
  measurement:Measurement;
}
export interface RewAssignment {band_id:string;traces:RewChoice[]}
export interface RewList {port:number;version:string;measurements:RewInfo[]}
export const listRew=(port=4735)=>invoke<RewList>("rew_list",{port});
export const rewStamp=()=>historyEpoch()+":"+dirtyGeneration();
export const primary=(b:BandState)=>b.rew?.find(t=>t.role==="primary");
export const protectionFloor=(b:BandState)=>trustFloor(primary(b)?.info.studioCapture?.protection);
export const reference=(t:RewTrace)=>{
  const ref=t.ir?.timingReference||t.info.timingReference;
  return typeof ref==="string"?ref.trim():"";
};
export const unknownTiming=(t:RewTrace)=>!reference(t)||/^(no |none|unknown|not set)/i.test(reference(t));
export const summary=(t:RewTrace)=>({
  uuid:t.uuid,role:t.role,low:t.low,high:t.high,distance_cm:t.distance_cm,
  info:t.info,ir:t.ir,points:t.measurement.freq.length,has_phase:!!t.measurement.phase?.length,
  sample_rate:t.measurement.sample_rate,reference_unknown:unknownTiming(t),
});
export function timingKind(t?:RewTrace, file?:Measurement|null){
  const raw=t?reference(t):file?.metadata?.timing_reference;
  if(!raw||/^(no |none|unknown|not set)/i.test(raw))return null;
  if(/acoustic/i.test(raw))return "Acoustic";
  if(/loopback/i.test(raw))return "Loopback";
  return raw==="Conflict"?"Conflict":null;
}
export const bandTiming=(b:BandState)=>timingKind(primary(b),b.measurement);
export function timingWarnings(bands:BandState[]){
  const warnings=checkTiming(bands.map(primary));
  const rows=bands.filter(b=>b.measurement||primary(b)).map(b=>({name:b.name,ref:bandTiming(b),file:!primary(b)}));
  const types=new Set(rows.map(x=>x.ref).filter(Boolean));
  if(types.size>1||types.has("Conflict")){
    warnings.unshift(L("Разная временная опора. Переснимите с общим референсом до согласования фазы.","Timing references differ. Remeasure with one reference before phase alignment.")+" "+
      rows.map(x=>x.name+" — "+(x.ref??"?")).join(" · "));
  }else if(rows.some(x=>x.file)&&!warnings.length){
    warnings.push(L("Общая опора файлов не подтверждена. Сверьте референс и положение микрофона.","Files do not establish a common reference. Check reference and mic positions."));
  }
  return warnings;
}
function checkTiming(inputs:(RewTrace|undefined)[]){
  const ts=inputs.filter((x):x is RewTrace=>!!x);
  if(!ts.length)return [];
  const list:string[]=[];
  if(ts.some(unknownTiming)||ts.length!==inputs.length||new Set(ts.map(reference)).size!==1||
     new Set(ts.map(t=>t.ir?.timingOffset??t.info.timingOffset??0)).size>1)
    list.push(L("Общая временная опора REW не подтверждена. Проверьте синхронизацию до применения фазы.",
      "A shared REW time reference is unverified. Check timing before applying phase."));
  const sources=ts.map(t=>t.info.studioCapture);
  if(sources.some(Boolean)&&new Set(sources.map(s=>s&&JSON.stringify([s.route,s.reference,s.offset,s.input,s.mic,s.rate,s.output,s.refChannel,s.stimulus,s.level,s.protection?.reference,s.protection?.input,s.protection?.side,s.protection?.ref_hp,s.protection?.ref_slope,s.protection?.gain]))).size>1)
    list.push(L("Основные замеры получены разными трактами или часть настроек неизвестна. Проверьте опору, канал и уровни перед подбором фазы.",
      "Primary routes differ or settings are missing. Verify reference, channel and gain before fitting phase."));
  if(ts.some(t=>t.info.cumulativeIRShiftSeconds))
    list.push(L("В REW уже есть сдвиг импульса. Повторно он не добавлялся.","An IR shift in REW was not added a second time."));
  return list;
}
export function rewReferences(b:BandState):PeqReference[]{
  return (b.rew??[]).filter(t=>t.role==="support").map(t=>{
    const m=unwrap(t.measurement);
    return {name:m.name,kind:t.distance_cm?"axis":"repeat",distance_cm:t.distance_cm??undefined,
      low:Math.max(t.low??m.freq[0],trustFloor(t.info.studioCapture?.protection)),high:t.high??m.freq.at(-1)!,freq:m.freq,magnitude:m.magnitude} as PeqReference;
  }).filter(t=>t.low<t.high);
}
export function asChoice(t:RewTrace):RewChoice{
  return {uuid:t.uuid,role:t.role,low:t.low,high:t.high,distance_cm:t.distance_cm};
}
function checkNumber(n:number|null|undefined,max:number){
  if(n!=null&&(!Number.isFinite(n)||n<=0||n>max))throw Error(L("Проверьте расстояние и диапазон.","Check distance and frequency limits."));
}

// Stage every source first. A missing UUID, changed project, or expired prompt
// must leave all bands untouched. A saved trace needs no running REW.
export async function prepareRew(assignments:RewAssignment[],port=4735,captured?:ReadonlyMap<string,RewTrace>){
  const stamp=rewStamp(),seen=new Set<string>(),cache=new Map<string,RewTrace>();
  if(!assignments.length||assignments.length>32)throw Error("REW: 1–32 bands");
  function ready(){
    if(stamp!==rewStamp())throw Error(L("Проект изменился. Повторите импорт.","Project changed. Retry import."));
  }
  const changes:{id:string;name:string;traces:RewTrace[];replace:boolean;before:string|null;removed:number}[]=[];
  for(const {band_id:id,traces:choices} of assignments){
    ready();
    const b=appState.bands.find(v=>v.id===id);
    if(!b||seen.has(id))throw Error("Unknown or repeated band");
    seen.add(id);
    const old=unwrap(b.rew??[]),prev=primary(b);
    if(choices.length>9||new Set(choices.map(t=>t.uuid)).size!==choices.length||
      choices.filter(t=>t.role==="support").length>8)throw Error(L("Не более 9 разных замеров и 8 дополнительных АЧХ.","Limit 9 distinct traces and 8 supporting responses."));
    const base=choices.filter(t=>t.role==="primary");
    if(base.length>1||(!base.length&&(prev||!b.measurement)))
      throw Error(L("Выберите основной замер для полосы.","Choose one primary measurement for the band."));
    const traces:RewTrace[]=[];
    for(const c of choices){
      let source=c.refresh?undefined:(captured?.get(c.uuid)??old.find(t=>t.uuid===c.uuid));
      if(!source){
        if(!cache.has(c.uuid)){
          const loaded=await invoke<RewTrace>("rew_trace",{port,uuid:c.uuid});
          ready();
          if(loaded.uuid!==c.uuid||loaded.info.uuid!==c.uuid)throw Error("REW UUID mismatch");
          cache.set(c.uuid,loaded);
        }
        source=cache.get(c.uuid)!;
      }
      const f=source.measurement.freq;
      checkNumber(c.low,1e7);checkNumber(c.high,1e7);checkNumber(c.distance_cm,10000);
      if(Math.max(c.low??0,f[0])>=Math.min(c.high??Infinity,f.at(-1)!))
        throw Error(L("Диапазон вне замера","Range outside measurement")+" · "+source.measurement.name);
      traces.push({...source,role:c.role,distance_cm:c.distance_cm??null,low:c.low??null,high:c.high??null});
    }
    const replace=!!base.length&&(prev?.uuid!==base[0].uuid||!!base[0].refresh);
    changes.push({id,name:b.name,traces,replace,before:b.measurement?.name??null,
      removed:old.filter(t=>!choices.some(v=>v.uuid===t.uuid)).length});
  }
  const warnings=timingWarnings(appState.bands.map(b=>{
    const row=changes.find(item=>item.id===b.id);
    return row?{...b,rew:row.traces}:b;
  }));
  if(new Set(appState.bands.filter(b=>b.measurement||changes.some(c=>c.id===b.id&&c.replace))
      .map(b=>!changes.some(c=>c.id===b.id&&c.replace)&&!!b.settings?.delay_removed)).size>1)
    warnings.push(L("Компенсация времени пролёта включена лишь у части полос. Для подбора фазы нужен одинаковый режим.",
      "Bands use mixed flight-time compensation. Match the settings before fitting phase."));
  return {stamp,changes,warnings};
}
export type RewPlan=Awaited<ReturnType<typeof prepareRew>>;
export function applyRew(plan:RewPlan){
  if(plan.stamp!==rewStamp()||!plan.changes.length||!separateHistoryEdits())return false;
  historyGroup("REW measurements",()=>batch(()=>{
    for(const x of plan.changes)setBandRew(x.id,x.traces,x.replace);
  }));
  return true;
}
export const describePlan=(p:RewPlan)=>p.changes.map(x=>({
  band_id:x.id,name:x.name,previous_primary:x.before,replace_primary:x.replace,
  removed:x.removed,traces:x.traces.map(summary),
}));

