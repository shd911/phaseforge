import {invoke} from "@tauri-apps/api/core";
import {unwrap} from "solid-js/store";
import type {BandState} from "../stores/bands";
import type {Measurement} from "./types";
import type {Point} from "./geometry";
import {trustFloor} from "./hqp";
import {timingKind,type RewTrace} from "./rew";
import {L} from "./i18n";

export type XYZ=[number,number,number];
export interface Assignment{
  band_id:string;source:XYZ;mic:XYZ;second?:XYZ;
  a?:string;b?:string;repeat?:string;threshold_db:number;
}
export interface Room {
  links?:Assignment[];
  size: XYZ; source: XYZ; mic: XYZ; second?: XYZ;
  alpha: [number,number,number,number,number,number];
  limit_hz: number;
}
export interface Prediction {
  grid:XYZ; step_m:XYZ; dt_us:number; seconds:number;
  freq:number[]; a:number[]; b:number[]|null;
}
export function micFromBaffle(source:XYZ,driver:Point,mic:Point):XYZ {
  return [source[0]+(mic.x_mm-driver.x_mm)/1000,source[1]+(mic.z_mm-driver.z_mm)/1000,
    source[2]+(driver.y_mm-mic.y_mm)/1000].map(x=>Math.round(x*1e6)/1e6) as XYZ;
}
export function firstReflections(r:Room,mic:XYZ) {
  const dist=(s:XYZ)=>Math.hypot(...s.map((v,i)=>v-mic[i]));
  const direct=dist(r.source);
  return r.alpha.flatMap((a,i)=>{
    if(a===1)return [];
    const axis=i>>1,image:XYZ=[...r.source];
    image[axis]=(i%2?2*r.size[axis]:0)-image[axis];
    const delta=dist(image)-direct;
    return delta>1e-6?[{face:i,ms:delta/343*1000,first_hz:343/(2*delta)}]:[];
  }).sort((a,b)=>a.ms-b.ms);
}
export interface Trace {rew?:RewTrace;key:string;label:string;data:Measurement;low:number;high:number;distance?:number|null}
export function traces(b:BandState):Trace[]{
  const rows:Trace[]=(b.rew??[]).map(t=>({
    rew:t,key:t.uuid,label:t.info.title||t.measurement.name,data:unwrap(t.measurement),distance:t.distance_cm,
    low:Math.max(t.low??0,trustFloor(t.info.studioCapture?.protection)),high:t.high??Infinity
  }));
  const main=b.rew?.findIndex(t=>t.role==="primary")??-1;
  if(main>=0)rows.unshift(...rows.splice(main,1));
  else if(b.measurement)rows.unshift({key:"file",label:b.measurement.name,data:unwrap(b.measurement),low:0,high:Infinity});
  return rows;
}
type Column=(number|null)[];
// Log-frequency interpolation. Never extrapolate, fill wide gaps or use
// frequencies rejected by a trace's range or known protective high-pass.
export function resample(t:Trace|undefined,grid:number[]):Column{
  let j=0;
  return grid.map(f=>{
    if(!t||f<t.low||f>t.high)return null;
    const {freq:x,magnitude:y}=t.data;
    while(j<x.length&&x[j]<f)j++;
    if(j===x.length)return null;
    if(x[j]===f)return Number.isFinite(y[j])?y[j]:null;
    if(!j||!(x[j-1]>0)||x[j]-x[j-1]>Math.max(3,f*.1))return null;
    const v=y[j-1]+(y[j]-y[j-1])*Math.log(f/x[j-1])/Math.log(x[j]/x[j-1]);
    return Number.isFinite(v)?v:null;
  });
}
function centre(v:Column,mask:Column):number {
  const q=v.filter((x,i):x is number=>x!=null&&mask[i]!=null).sort((a,b)=>a-b);
  return q.length?(q[q.length>>1]+q[(q.length-1)>>1])/2:0;
}
// Three separate operations: identify extrema from the actual samples,
// check repeatability at the same position, then compare against the room.
// Varying the FDTD mesh must not move the measured peaks.
export const sensitivities=[.5,1,2,3];
type Feature={hz:number;kind:"peak"|"dip";prominence_db:number};
const span=(x:number)=>Math.max(7,x*.085);
const tolerance=(x:number)=>Math.max(3.125,.03*x);
function extrema(f:number[],v:Column,cut:number) {
  const list:Feature[]=[];
  for(let i=1;i<v.length-1;i++){
    const x=v[i],p=v[i-1],q=v[i+1];
    if(x==null||p==null||q==null)continue;
    const sign=x>p&&x>=q?1:x<p&&x<=q?-1:0;
    if(!sign)continue;
    function shoulder(dir:number){
      let depth=0;
      for(let j=i+dir;v[j]!=null&&Math.abs(f[j]-f[i])<=span(f[i]);j+=dir){
        if(Math.abs(f[j]-f[j-dir])>Math.max(3,f[j]*.1))break;
        const d=sign*(x!-v[j]!);
        if(d<0)break;
        depth=Math.max(depth,d);
      }
      return depth;
    }
    const db=Math.min(shoulder(-1),shoulder(1));
    if(db>=cut)list.push({hz:f[i],kind:sign>0?"peak":"dip",prominence_db:db});
  }
  return list.sort((a,b)=>b.prominence_db-a.prominence_db);
}
function match(real:Feature[],other:Feature[],tol:(x:number)=>number){
  const pairs:{p:Feature;q:Feature;distance:number}[]=[];
  for(const p of real)for(const q of other){
    const distance=Math.abs(p.hz-q.hz);
    if(p.kind===q.kind&&distance<=tol(p.hz))pairs.push({p,q,distance});
  }
  const result=new Map<Feature,Feature>(),used=new Set<Feature>();
  for(const {p,q} of pairs.sort((a,b)=>a.distance-b.distance)){
    if(result.has(p)||used.has(q))continue;
    result.set(p,q);used.add(q);
  }
  return result;
}
function native(t:Trace,limit:number,cut:number){
  const x:number[]=[]; // keep original frequency sampling
  const db:Column=[];
  const lo=Math.max(20,t.low),hi=Math.min(limit,t.high);
  for(let i=0;i<t.data.freq.length;i++){
    const f=t.data.freq[i];if(f<lo)continue;if(f>hi)break;
    x.push(f);db.push(Number.isFinite(t.data.magnitude[i])?t.data.magnitude[i]:null);
  }
  return extrema(x,db,cut);
}
function contiguous(f:number[],v:Column){
  let start=-1;
  for(let i=0;i<f.length;i++){
    if(v[i]==null){start=-1;continue}
    if(start<0||f[i]-f[i-1]>Math.max(3,f[i]*.1))start=i;
    if(i-start>=2&&f[i]-f[start]>=6)return true;
  }
  return false;
}
interface Analysis {
  threshold?:number;trace?:Trace;limit?:number;
  repeat?:{trace:Trace;values:Column};
}
export function comparison(f:number[],model:number[],measured:Column,opts:Analysis={}){
  const threshold=opts.threshold??1;
  const ok=contiguous(f,measured);
  const md=centre(model,ok?measured:model),mm=centre(measured,measured);
  const m:Column=ok?measured.map(x=>x==null?null:x-mm):measured.map(()=>null);
  const found=!ok?[]:opts.trace?native(opts.trace,opts.limit??f.at(-1)!,threshold):extrema(f,m,threshold);
  const predicted=extrema(f,model,3);
  const matched=match(found,predicted,tolerance);
  const reverse=new Map([...matched].map(([p,q])=>[q,p]));
  const features=predicted.slice(0,8).map(p=>({...p,measured_hz:reverse.get(p)?.hz??null}));
  const repeat=opts.repeat;
  const repeated=match(found,repeat?native(repeat.trace,opts.limit??f.at(-1)!,threshold):[],hz=>Math.max(1,hz*.015));
  const diff=repeat?.values.map((v,i)=>v==null||measured[i]==null?null:v-measured[i]!)??[];
  const shift=centre(diff,diff);
  const points=found.map(p=>{
    const q=matched.get(p);
    // Repeat at A: ignore a constant gain offset, then bound local
    // differences by their 90th percentile. This is a diagnostic gate,
    // not a probability estimate or a PEQ weight.
    const values:number[]=[];
    let full=!!repeat;
    if(repeat){
      for(let i=0;i<f.length;i++){
        if(Math.abs(f[i]-p.hz)>span(p.hz))continue;
        const d=diff[i];
        if(d==null){if(measured[i]!=null)full=false;continue}
        values.push(Math.abs(d-shift));
      }
    }
    const disagreement=full&&values.length>=5?values.sort((a,b)=>a-b)[Math.ceil(.9*values.length)-1]:null;
    const floor=disagreement==null?threshold:Math.max(threshold,2*disagreement);
    const status=!repeat?"single":disagreement==null?"insufficient":
      repeated.has(p)&&p.prominence_db>=floor&&repeated.get(p)!.prominence_db>=floor?"repeated":"unstable";
    return {...p,model_hz:q?.hz??null,repeat_hz:repeated.get(p)?.hz??null,
      disagreement_db:disagreement,local_threshold_db:floor,status};
  });
  const errors=m.map((x,i)=>x==null?null:Math.abs(x-(model[i]-md)));
  return {model:model.map(x=>x-md),measured:m,overlap:ok,features,
    median_abs_error_db:ok?centre(errors,errors):null,
    points,threshold_db:threshold,model_count:predicted.length,repeat_offset_db:repeat&&contiguous(f,diff)?shift:null};
}
export function assignedRoom(input:Room,id:string){
  const {links,...base}=structuredClone(unwrap(input));
  const plan=links?.find(l=>l.band_id===id);
  return {room:plan?{...base,source:plan.source,mic:plan.mic,second:plan.second}:base,plan};
}
export function withAssignment(r:Room,previous:Room|undefined,id:string,a:string|undefined,b:string|undefined,
  repeat:string|undefined,threshold:number):Room{
  const links=structuredClone(unwrap(previous?.links??[])).filter(x=>x.band_id!==id);
  const {source,mic,second}=r;
  links.push({band_id:id,source,mic,second,a:a||undefined,b:b||undefined,repeat:repeat||undefined,threshold_db:threshold});
  return {...r,links:links.length?links:undefined};
}
function sameChain(first:Trace,other:Trace){
  const x=first.rew?.info.studioCapture,y=other.rew?.info.studioCapture;
  if(!x||!y)return null;
  const key=(v:typeof x)=>[v.route,v.mic,v.input,v.output,v.channel,v.rate,v.stimulus,v.matrix,
    v.protection?.hp,v.protection?.slope,v.protection?.side,v.protection?.input,v.protection?.rate,v.protection?.outputs,v.protection?.gain];
  return JSON.stringify(key(x))===JSON.stringify(key(y));
}
export const traceRef=(t?:Trace)=>t?timingKind(t.rew,t.data):null;
export async function previewRoom(input:Room,band:BandState,keyA?:string,keyB?:string,
    threshold=1,keyRepeat?:string){
  if(!sensitivities.includes(threshold))throw Error("FDTD · 0.5 / 1 / 2 / 3 dB");
  const {links,...room}=structuredClone(unwrap(input)),list=traces(band);
  const trace=(key:string)=>{
    const t=list.find(x=>x.key===key);
    if(!t)throw Error(L("Замер не найден в полосе. Выберите запись заново.","Trace not found. Select a recording again."));
    return t;
  };
  const a=keyA===""?undefined:keyA?trace(keyA):list[0],b=keyB?trace(keyB):undefined,rep=keyRepeat?trace(keyRepeat):undefined;
  const keys=[a?.key,b?.key,rep?.key].filter(Boolean);
  if(new Set(keys).size!==keys.length||b&&!room.second||((b||rep)&&!a))
    throw Error(L("Выберите разные записи A, A′ и B. Для B нужна вторая точка.","Choose distinct A, A′ and B traces. B requires another position."));
  if(rep?.distance&&a?.distance&&Math.abs(a.distance-rep.distance)>Math.max(1,.02*a.distance))
    throw Error(L("A и A′ сняты на разных расстояниях. Для другой позиции выберите B.","A and A′ have different distances. Use B for a different position."));
  const warnings:string[]=[];
  const refs=[...new Set([a,b,rep].filter(Boolean).map(t=>traceRef(t)))];
  if(refs.filter(Boolean).length>1||refs.includes("Conflict"))warnings.push(L("Разные временные опоры. Сравнение только по уровню.","Different references. Compare magnitude only."));
  if(refs.includes(null))warnings.push(L("Временная опора части записей неизвестна.","Some timing references are unknown."));
  if(room.source[1]===0)warnings.push(L("Источник на стене. Отражение за АС совпадает с прямым звуком, отдельной задержки нет.","Flush mount. The rear wall adds no separate arrival."));
  for(const [name,t,pos] of [["A",a,room.mic],["A′",rep,room.mic],["B",b,room.second]] as const){
    if(!pos||!t?.distance)continue;
    const r=Math.hypot(...pos.map((v,i)=>v-room.source[i]))*100;
    if(Math.abs(t.distance-r)>Math.max(2,.05*r))warnings.push(name+L(" · в записи "," · recorded ")+t.distance+L(" см, по координатам "," cm, geometry ")+r.toFixed(1)+" cm");
  }
  for(const [label,t] of [["A′",rep],["B",b]] as const){
    if(!t||!a)continue;
    const same=(v:Trace)=>v.data.freq.length===t.data.freq.length&&
      v.data.freq.every((f,i)=>f===t.data.freq[i]&&v.data.magnitude[i]===t.data.magnitude[i]);
    if(same(a)||(t===b&&rep&&same(rep)))
      throw Error(label+L(" · полная копия другой АЧХ. Нужна независимая запись."," · identical response. Select an independent measurement."));
    const chain=sameChain(a,t);
    if(chain===false)throw Error(label+L(" · тракт или защита отличаются от A. Выберите сопоставимые записи."," · signal chain or protection differs from A. Select comparable traces."));
    if(chain==null||!a.rew?.info.studioCapture?.stimulus)warnings.push(label+L(" · проверьте одинаковые тракт, свип, уровень и ФВЧ с A."," · confirm same path, sweep, level and HP as A."));
    if(a.rew?.info.studioCapture?.level!==t.rew?.info.studioCapture?.level)
      warnings.push(label+L(" · уровни записи различаются."," · recording levels differ."));
  }
  const prior=links?.filter(x=>x.band_id!==band.id);
  const {a:pa,b:pb,freq,...grid}=await invoke<Prediction>("fdtd_simulate",{room:prior?.length?{...room,links:prior}:room});
  const ma=resample(a,freq),mb=resample(b,freq);
  const diff=mb.map((x,i)=>x==null||ma[i]==null?null:x-ma[i]!);
  const limit=room.limit_hz;
  const ca=comparison(freq,pa,ma,{threshold,trace:a,limit,repeat:rep?{trace:rep,values:resample(rep,freq)}:undefined});
  if(rep&&ca.repeat_offset_db==null)warnings.push(L("Для повтора A′ нет общего непрерывного диапазона.","No common continuous range with A′."));
  return {room,grid,freq,trace_a:a?.key??null,trace_b:b?.key??null,repeat_a:rep?.key??null,threshold_db:threshold,
    timing:{a:traceRef(a),b:traceRef(b),repeat_a:traceRef(rep)},warnings,units:"relative dB, median removed per curve",
    a:ca,b:pb?comparison(freq,pb,mb,{threshold,trace:b,limit}):null,
    delta:pb?comparison(freq,pb.map((x,i)=>x-pa[i]),diff,{threshold}):null,
    reflections_a:firstReflections(room,room.mic),reflections_b:room.second?firstReflections(room,room.second):null};
}
export type Result=Awaited<ReturnType<typeof previewRoom>>;
