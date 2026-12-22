import {createSignal} from "solid-js";
import {invoke} from "@tauri-apps/api/core";
import {editStamp} from "./phase-preview";
import {recordStudioEvent} from "./studio-events";
import {L} from "./i18n";

export type PlayerTarget="external"|"local"|"remote";
export interface AgentReport {
  comparison?:{equivalent:boolean;identical:boolean;original:boolean;before?:number;after?:number};comparisonIssue?:string;
  transport?:"stopped"|"level"|"playAcknowledged";
  sampledAt?:string;playlistAt?:string;queueProblem?:string;queuePlan?:{token:string;remove:number[];add:boolean};
  playlist?:{index:number;name:string;rateHz?:number}[];
  lastPlayback?:{historical:true;startedLocal:string;stoppedLocal?:string;volumeDb?:number;gainsDb:Record<string,number>;filters:Record<string,string>;format?:{rateHz:number;bits:number;channels:number;encoding:string}};
  schema:1;build:string;home?:string;
  canApply?:string;canMute?:boolean;refreshRequired?:boolean;loaded?:boolean;restored?:boolean;sweepHash?:string;
  backup?:{path:string;sha:string;matrix:string;folder:string};
  synced?:boolean;verified?:boolean;active?:string;problem?:string;folder?:string;
  GetInfo?:{product?:string;version?:string};
  Status?:{state?:string;volume?:string;active_channels?:string;active_rate?:string;tracks_total?:string;repeat?:string;random?:string;queued?:string};
  State?:{volume?:string;matrix_profile?:string;state?:string};
  MatrixGetProfile?:{value?:string};
  saved?:{matrix:string;channels:string;enabled:boolean;unprocessed:number[]};
}
export interface MacSnapshot {
  edit?:string;checkedAt?:number;name:string;user:string;cpu:string;os:string;token:string;report:AgentReport|null;
}
const [target,choose]=createSignal<PlayerTarget>("external");
export type RegisteredMac={name:string;host:string;ip:string;user:string;alias:string|null;reason:string|null};
export type Registry={stamp:string;rows:RegisteredMac[]};
const [registryMac,chooseMac]=createSignal<RegisteredMac>();
export {registryMac};
const [alias,change]=createSignal("");
const [previous,remember]=createSignal<MacSnapshot>();
export {previous as lastMacSnapshot};
const [snapshot,show]=createSignal<MacSnapshot>();
const [busy,setBusy]=createSignal(false);
const [error,fail]=createSignal("");
const [time,stamp]=createSignal("");
export {target as playerTarget,alias as sshHost,snapshot as playerMac,busy as agentBusy,error as agentError,time as agentTime};
let generation=0;
function clear(){generation++;remember(undefined);show(undefined);fail("");stamp("");}
export function selectPlayer(t:PlayerTarget){if(!busy()){clear();choose(t)}}
export function setSshHost(value:string){if(!busy()){clear();chooseMac(undefined);change(value)}}
export function pickRegisteredMac(mac?:RegisteredMac){
  if(busy())return;
  clear();chooseMac(mac);change(mac?.alias??"");
}
export function resetPlayer(){clear();choose("external");chooseMac(undefined);change("")}
export const hostValid=()=>alias().trim().length<=180&&/^(?:[A-Za-z0-9][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9._-]*$/.test(alias().trim());
export const localPlayer=()=>target()==="local";
export const autoPlayerBlock=()=>L("Автозапуск HQPlayer доступен только при явном выборе «Этот Mac».","Automatic HQPlayer playback requires selecting This Mac.");
// A volume reading is a snapshot. Never infer master volume from a matrix gain.
export function reportedVolume(r?:AgentReport|null):number|undefined{
  const read=(s?:string)=>typeof s==="string" && /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(s.trim()) ? Number(s) : undefined;
  const status=read(r?.Status?.volume),state=read(r?.State?.volume);
  return status===state && Number.isFinite(status) ? status : undefined;
}
export function liveProfile(r:AgentReport){
  const a=r.State?.matrix_profile?.trim(), b=r.MatrixGetProfile?.value?.trim();
  return r.Status&&a&&a===b ? a : "";
}
export async function inspectMac(install=false,request?:{receipt:import("./measurement-package").Receipt;action?:"sweep"|"volume"|"stop";level?:number;expectedLevel?:number;select?:number;previous?:string;apply?:string;sweepHash?:string;sweepRate?:number;sweepChannel?:number;queueCommit?:string}|{token:string;restore:string;receipt?:import("./measurement-package").Receipt}){
  const last=snapshot();
  if(target()!=="remote"||busy()||!hostValid()||install&&(!last||last.report))return;
  if(request&&(install||!last?.report||last.token!==("restore" in request?request.token:request.receipt.token)))return;
  const host=alias().trim(),expected=last?.token??null;
  if(request){generation++;fail("");stamp("")}else{generation++;show(undefined);fail("");stamp("")}
  const edit=editStamp(),id=generation;setBusy(true);
  const op=install?"agent.install":!request?"agent.check":"restore" in request?"package.restore":request.action?"player."+request.action:request.apply?"package.apply":request.sweepHash?request.queueCommit?"playlist.commit":"playlist.check":request.select!=null?"profile.select":"package.check";
  try{
    const result=await invoke<MacSnapshot>("hqp_agent",{host,expected,install,...(request?{request}:{})});
    if(generation!==id)return;
    const selected=registryMac();
    if(selected){
      // A Tailscale duplicate suffix may be absent from the local Bonjour name.
      const actual=result.name.toLowerCase(), registered=selected.host.toLowerCase();
      const same=registered===actual || (registered.startsWith(actual+"-") && /^\d+$/.test(registered.slice(actual.length+1)));
      if(selected.user!==result.user||!same||selected.alias!==host)
        throw Error(L("Имя или пользователь Mac отличаются от реестра. Сверьте подключение.","Mac identity differs from registry. Check the connection.")+" "+result.name+" · "+result.user);
    }
    if(expected&&result.token!==expected||(install||request)&&!result.report)
      throw Error(L("Проверьте Mac заново.","Check the Mac again."));
    if(request&&request.receipt&&result.report?.verified&&result.report.folder!==request.receipt.folder)
      throw Error(L("Агент ответил для другого пакета.","Wrong package in the agent reply."));
    recordStudioEvent(op,result.report?.problem||result.report?.queueProblem);
    show({...result,edit,checkedAt:Date.now()});remember(snapshot());stamp(new Date().toLocaleTimeString());
  }catch(e){if(generation===id){recordStudioEvent(op,String(e));show(undefined);fail(String(e))}}
  finally{setBusy(false)}
}
