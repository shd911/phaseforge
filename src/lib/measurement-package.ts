import {editStamp} from "./phase-preview";
import {modelStamp} from "./driver-model";
import {createSignal} from "solid-js";
import {appState,exportSampleRate} from "../stores/bands";
import {currentProjectPath} from "./project-io";
import {playerMac,playerTarget,inspectMac,agentBusy} from "./player-link";
import {observedSweep} from "./measurement-sweep";
import type {Routing} from "./hqp";

export interface Receipt {
  wavTiming?:import("./hqp-timing").WavTiming;
  token:string;folder:string;names:string[];hashes:Record<string,string>;
  sweepSha?:string;outputs:number;channels:number[][];opposite:number[][];defaults:number[];reference:number;sweep:number;gain:number;
}
type RecordEntry={stamp:string;receipt:Receipt};
// Keep b164 receipts for MUTE and restore. A receipt identifies files,
// never a live authorization. The new agent still has to check them on this Mac.
const [entries,update]=createSignal(new Map<string,RecordEntry>());
const key=(project:string,token:string)=>"pf.measurement.164/"+token+"/"+project.normalize("NFC");
const stamp=(q:Routing,rate:number)=>JSON.stringify([rate,q.outputs,q.side,q.sweep,q.gain,
  q.reference,q.reference_hp,q.reference_slope,q.rows.map(r=>[r.id,r.label,r.left,r.right,r.hp,r.slope])])+modelStamp(appState.geometry);
export function rememberPackage(project:string,q:Routing,rate:number,receipt:Receipt){
  const k=key(project,receipt.token), entry={stamp:stamp(q,rate),receipt};
  update(m=>new Map(m).set(k,entry));
  try{localStorage.setItem(k,JSON.stringify(entry))}catch{/* retained for this session */}
}
export function forgetPackage(project:string){
  const mac=playerMac();if(!mac)return;
  const k=key(project,mac.token);
  update(m=>{const n=new Map(m);n.delete(k);return n});
  try{localStorage.removeItem(k)}catch{/* no persistent storage */}
}
export function currentPackage(){
  const path=currentProjectPath(),mac=playerMac(),q=appState.hqp;
  if(playerTarget()!=="remote"||!path||!mac?.report?.home||!q)return;
  const k=key(path,mac.token);
  try{
    const e:RecordEntry=entries().get(k)??JSON.parse(localStorage.getItem(k)??"null");
    const wav=observedSweep(path);
    if(e?.receipt?.sweepSha && (!wav||wav.sha!==e.receipt.sweepSha||wav.sweep!==q.sweep||wav.rate!==exportSampleRate()))return;
    if(e?.stamp===stamp(q,exportSampleRate())&&e.receipt.token===mac.token&&
        e.receipt.names.length===q.rows.length+1&&e.receipt.folder.startsWith(mac.report.home+"/")&&
        q.rows.length===appState.bands.length&&q.rows.every((r,i)=>appState.bands[i].id===r.id))
      return e.receipt;
  }catch{/* corrupt or inaccessible storage is never an authorization */}
}
function checkedMac(){
  const p=currentPackage(),r=playerMac()?.report;
  if(!agentBusy()&&playerMac()?.edit===editStamp()&&p&&r?.synced&&r.loaded&&!r.problem&&!r.refreshRequired&&r.folder===p.folder&&
      (!r.backup||r.backup.folder===p.folder)&&
      r.State?.state==="0"&&r.Status?.state==="0")return {p,r};
}
export function verifiedPackage(){
  const c=checkedMac();if(!c)return;
  const {r,p}=c;
  if(r.verified&&!r.canMute&&r.active&&p.names.includes(r.active)&&
      r.MatrixGetProfile?.value===r.active&&r.State?.matrix_profile===r.active)return r;
}
export function canRecoverMute(){
  const r=checkedMac()?.r;
  return !!(r?.canMute&&!r.verified&&r.MatrixGetProfile?.value===""&&r.State?.matrix_profile==="");
}
export function remoteProfile(id:string){
  const index=appState.hqp?.rows.findIndex(r=>r.id===id)??-1;
  return index<0?undefined:currentPackage()?.names[index+1];
}
export function remoteSelected(id:string){
  const profile=remoteProfile(id);
  return !!profile&&verifiedPackage()?.active===profile;
}
export async function checkPackage(select?:number,sweepHash?:string,queueCommit?:string){
  const receipt=currentPackage(),r=verifiedPackage();
  if(!receipt||agentBusy())return false;
  if(select!=null&&(!Number.isInteger(select)||!receipt.names[select]||sweepHash||
      (!r&&!(select===0&&canRecoverMute()))))return false;
  const wav=observedSweep(currentProjectPath()??"");
  if(sweepHash&&(!wav||wav.sha!==sweepHash||wav.rate!==exportSampleRate()||wav.sweep!==appState.hqp?.sweep||
      receipt.sweep!==(wav.sweep==="R"?1:0)))return false;
  if(queueCommit&&(!sweepHash||r?.active!==receipt.names[0]||r.queuePlan?.token!==queueCommit))return false;
  await inspectMac(false,{receipt,select,previous:r?.active,...(sweepHash?{sweepHash,sweepRate:exportSampleRate(),sweepChannel:receipt.sweep,queueCommit}:{})});
  const checked=verifiedPackage();
  return !!checked&&(!sweepHash||!checked.queueProblem&&checked.sweepHash===sweepHash)&&checked.folder===receipt.folder&&(select==null||checked.active===receipt.names[select]);
}
