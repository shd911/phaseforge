import {createSignal} from "solid-js";
import {invoke} from "@tauri-apps/api/core";
import {L} from "./i18n";
import type {Side} from "./hqp";
import type {CaptureConfig} from "./rew-capture";

export type Sweep={name:string;sha:string;rate:number;sweep:Side};
const [current,update]=createSignal<{project:string;file:Sweep|null}>();
export function observedSweep(project:string){
  const s=current();
  return s?.project===project?s.file:undefined;
}
export async function loadSweep(projectPath:string){
  try{
    const file=await invoke<Sweep|null>("measurement_asset",{projectPath,kind:"sweep"});
    update({project:projectPath,file});
    return file;
  }catch(e){update({project:projectPath,file:null});throw e}
}
export const inspectSweep=(path:string)=>invoke<Omit<Sweep,"sweep">&{sweep?:Side|null}>("inspect_sweep",{path});
export const sweepRelative=(s:Sweep)=>"plan/hqplayer/sweep-"+s.sha+".wav";
export const hint=(name:string):Side|undefined=>/L[_ -]?ref[_ -]?R/i.test(name)?"L":/R[_ -]?ref[_ -]?L/i.test(name)?"R":undefined;
export function sweepIssue(s:Sweep,rate:number,input?:Side){
  if(s.rate!==rate)return L("Разная частота WAV и проекта","WAV / project rate mismatch")+" · "+s.rate+" / "+rate+" Hz";
  if(input&&s.sweep!==input)return L("Канал свипа в WAV и схеме различается","WAV / routing sweep mismatch")+" · "+s.sweep+" / "+input;
  return "";
}
export async function verifySweep(project:string|null,c:CaptureConfig,rate:number,input?:Side){
  if(!project)throw Error(L("Сохраните проект и выберите WAV.","Save the project and choose a WAV."));
  const s=await loadSweep(project);
  if(!s)throw Error(L("Выберите WAV свипа и подтвердите его каналы.","Choose a sweep WAV and confirm the channels."));
  const problem=sweepIssue(s,rate,input);
  if(problem)throw Error(problem);
  if(c.rate!==s.rate)throw Error(L("Частота входа REW отличается от WAV","REW input rate differs from WAV")+" · "+c.rate+" / "+s.rate+" Hz");
  if(!c.wav||c.playback!=="From file"||c.reference!=="Acoustic")throw Error("REW · From file · Acoustic");
  const live=await inspectSweep(c.wav);
  if(live.sweep&&live.sweep!==s.sweep)throw Error(L("Каналы свипа и опоры отличаются от подтверждённого WAV.","Sweep/reference channels differ from the confirmed WAV."));
  if(live.sha!==s.sha||live.rate!==s.rate)throw Error(L("В REW другой WAV. Выберите файл из проекта и обновите проверку.","REW uses a different WAV. Select the project file and refresh."));
  return s;
}
