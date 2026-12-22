import {verifiedPackage,currentPackage} from "./measurement-package";
import {localPlayer,reportedVolume,playerTarget} from "./player-link";
import {invoke} from "@tauri-apps/api/core";
import {L} from "./i18n";
import type {RewList,RewTrace} from "./rew";

export type Route="direct"|"hqp";
export type Mode="manual"|"auto";
export interface CaptureOptions {
  route:Route; mode:Mode; port?:number; sum?:boolean;
  role?:"primary"|"support"|"stored"; distance_cm?:number; clear_distance?:boolean;
}
export interface CaptureConfig{
  version:string; playback:string; reference:string; offset:number; driver:string;
  audio:{enabled:boolean;ready:boolean};input:string;mic:number;output:string;channel:string;
  refOut:string;refIn:number;rate:number;wav:string|null;
  player:{matched:boolean;offline?:boolean;tracks?:string;volume?:string;matrix?:string}|null;
  level:{value:number;unit:string}; sweep:{startFrequency:number;endFrequency:number;length:string};
  protection:{clippingAbort:boolean;splLimitAbort:boolean;dBSPLLimit:number};
  single:boolean;commands:boolean;blocking:boolean;delay:number;
}
export interface CaptureSource {
  protection?: import("./hqp").Protection;
  direct_hp_hz?:number;side?:"L"|"R";mic_mm?:import("./geometry").Point;stimulus_sha256?:string;
  route:Route;mode:Mode;reference:string;offset:number;input:string;mic:number;
  output:string;channel:string;refChannel:string;rate:number;stimulus?:string;
  level?:string;matrix?:string;
}
import {recordStudioEvent} from "./studio-events";
import {createSignal} from "solid-js";
import {currentProjectPath} from "./project-io";
import {editStamp} from "./phase-preview";
export const [rewObservation,observe]=createSignal<{port:number;route:Route;mode:Mode;at:number;project:string|null;stamp:string;config?:CaptureConfig;error?:string}>();
export async function checkCapture(port:number,route:Route,mode:Mode){
  const stamp=editStamp(),project=currentProjectPath();
  try{
  const config=await invoke<CaptureConfig>("rew_capture_check",{port,external:route==="hqp",automatic:mode==="auto"&&(route==="direct"||localPlayer()),localPlayer:route==="hqp"&&localPlayer()});
  if(route==="hqp"&&mode==="auto"&&playerTarget()==="remote"){
    const r=verifiedPackage(),p=currentPackage(),db=reportedVolume(r);
    config.player={matrix:r?.active,volume:db?.toString(),matched:!!(p&&r?.active&&p.names.slice(1).includes(r.active)&&p.sweepSha&&db!==undefined&&db<0)};
  }
  observe({port,route,mode,stamp,project,at:Date.now(),config});
  recordStudioEvent("rew.check");
  return config;
  }catch(e){observe({port,route,mode,stamp,project,at:Date.now(),error:String(e)});recordStudioEvent("rew.check",String(e));throw e}
}
export const referenceMismatch=(c:CaptureConfig)=>c.playback==="From file"&&c.reference==="Loopback";
export const referenceHint=()=>L("REW API сообщает Loopback. В Measure выберите From REW → Acoustic, верните From file и нажмите «Обновить». До подтверждения Acoustic замер заблокирован.",
  "REW API reports Loopback. In Measure choose From REW → Acoustic, return to From file and refresh. Waiting for Acoustic confirmation.");

export function blockers(c:CaptureConfig,route:Route,mode:Mode,sum=false){
  const out:string[]=[];
  const external=route==="hqp";
  if(c.playback!==(external?"From file":"From REW"))
    out.push(L("В REW выберите","In REW select")+" Measure → Playback → "+(external?"From file":"From REW")+".");
  if(c.reference!=="Acoustic"&&(external||c.reference!=="Loopback"))
    out.push(external&&referenceMismatch(c)?referenceHint():external?L("Для HQPlayer нужна опора Acoustic.","Select Acoustic timing for HQPlayer."):
      L("В REW выберите Acoustic или Loopback.","In REW select Acoustic or Loopback timing."));
  if(external&&!c.wav?.toLowerCase().endsWith(".wav"))
    out.push(L("Укажите WAV свипа с акустическим референсом в REW.","Set the acoustic reference sweep WAV in REW."));
  if(!c.audio.ready||!c.audio.enabled)out.push(L("Аудиовход REW не готов.","REW audio is not ready."));
  if(!c.single)out.push(L("Выберите Single и один свип.","Select Single and one sweep."));
  if(mode==="manual")return out;
  if(!c.commands||c.blocking)out.push(L("Проверьте команды SPL и Cancel, отключите Blocking в API REW.","Check SPL and Cancel commands and disable REW API blocking."));
  if(!c.protection.clippingAbort)out.push(L("Включите остановку при перегрузке в REW.","Enable clipping abort in REW."));
  if(c.driver!=="Java"||!Number.isInteger(c.mic))out.push(L("Для автозапуска нужен доступный вход Java в REW.","Auto requires a Java input in REW."));
  if(external){
    if(c.delay!==0)out.push(L("Поставьте Start delay в REW на 0 с.","Set REW start delay to zero."));
    if(!c.player?.matched&&playerTarget()==="remote")out.push(L("Проверьте пакет с привязанным WAV, активную полосу и общую громкость.","Check the package with a bound WAV, active band and volume."));
    else if(!c.player?.matched)out.push(c.player?.offline?
      L("Включите сетевое управление локальным HQPlayer на порту 4321.","Enable local HQPlayer control on port 4321."):
      L("Остановите HQPlayer, отключите повтор и перемешивание. Оставьте в очереди только тот же локальный WAV. Если путь недоступен, выберите полуавтомат.","Stop HQPlayer. Disable repeat and shuffle. Queue only the same local WAV. Use manual start if its path is unavailable."));
  }else{
    if(!c.output||c.output.startsWith("Default")||!c.channel||c.channel.startsWith("Default")||(!sum&&c.channel.includes("+")))
      out.push(L("В REW укажите конкретное устройство и выход измеряемой полосы.","Select an explicit device and the measured output channel in REW."));
    if(c.reference==="Loopback"&&(!Number.isInteger(c.refIn)||c.refIn===c.mic))
      out.push(L("Проверьте отдельный вход петли.","Check the separate loopback input."));
    if(c.reference==="Acoustic"&&(!c.refOut||c.refOut.startsWith("Default")))
      out.push(L("Выберите канал акустического референса.","Select the acoustic reference channel."));
  }
  return out;
}
export function provenance(c:CaptureConfig,route:Route,mode:Mode):CaptureSource{
  const file=route==="hqp";
  return {route,mode,reference:c.reference,offset:c.offset,input:c.input,mic:c.mic,rate:c.rate,
    output:file?"HQPlayer":c.output,channel:file?"WAV":c.channel,
    refChannel:file?"WAV":c.reference==="Acoustic"?c.refOut:String(c.refIn),
    stimulus:file?c.wav?.split(/[\\/]/).pop():undefined,
    level:file?c.player?.volume:c.level.value+" "+c.level.unit,matrix:c.player?.matrix??undefined};
}
export function addedMeasurement(before:string[],after:RewList){
  const ids=new Set(before);
  const next=after.measurements.filter(t=>!ids.has(t.uuid));
  if(next.length>1||after.measurements.length!==before.length+next.length)
    throw Error(L("Список изменился неоднозначно. Выберите результат вручную в списке REW.","REW list changed ambiguously. Select the result manually."));
  return next[0]?.uuid;
}
export function attachCapture(t:RewTrace,c:CaptureConfig,route:Route,mode:Mode):RewTrace{
  return {...t,info:{...t.info,studioCapture:provenance(c,route,mode)}};
}
