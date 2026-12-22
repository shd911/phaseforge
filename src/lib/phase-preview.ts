import {protectionFloor} from "./rew";
import {invoke} from "@tauri-apps/api/core";
import {appState, exportSampleRate, dirtyGeneration, setAlignmentDelay,setPhaseTrims,type BandState} from "../stores/bands";
import {historyEpoch,historyGroup} from "../stores/history";
import {batch} from "solid-js";
import {L} from "./i18n";
import {firExportRequest} from "./fir-export";
import {buildLogGrid,interpOnGrid,interpPhaseOnGrid} from "./band-evaluator/grid";
import {analyzePreRing} from "./export-metrics";
import {fitPhase,metrics,wrap,scaledTrim,type PhaseTrim} from "./phase-fit";

type Part={magnitude:number[];phase:number[];delay:number;sign:number};
type Edit={id:string;delay:number;trims:PhaseTrim[]};
type Report={rms:number;loss:number;gd:number;sum:number;pre:(number|null)[];curves:number[];neighbor:number;unknown:boolean};
export type Choice={label:string;edits:Edit[];report:Report;warning?:string};
export type Comparison={items:Choice[];hz:number;key:string;limit:boolean;errors:string[];frequencies:number[];removed:boolean};
export const editStamp=()=>historyEpoch()+":"+dirtyGeneration();
export const edgeKey=(a:BandState,b:BandState)=>JSON.stringify([a.id,b.id]);
export const asEdit=(b:BandState):Edit=>({id:b.id,delay:b.alignmentDelay??0,trims:b.phaseTrims?.map(t=>({...t}))??[]});

export function applyEdits(edits:Edit[],key:string){
  if(editStamp()!==key||edits.some(e=>!appState.bands.some(b=>b.id===e.id)||!Number.isFinite(e.delay)||Math.abs(e.delay)>10))return false;
  historyGroup("Phase alignment",()=>batch(()=>{
    for(const e of edits){
      const b=appState.bands.find(b=>b.id===e.id)!;
      if(e.delay!==b.alignmentDelay)setAlignmentDelay(b.id,e.delay);
      if(JSON.stringify(e.trims)!==JSON.stringify(b.phaseTrims??[]))setPhaseTrims(b.id,e.trims);
    }
  }));
  return true;
}

export function checkReference(bands:BandState[],hz:number){
  if(bands.length!==2||!(hz>0)||bands.some(b=>!b.targetEnabled||!b.measurement?.phase?.length||
      b.measurement.phase.length!==b.measurement.freq.length||b.measurement.freq.filter(f=>f>=hz*.72&&f<=hz*1.36).length<8))
    throw Error(L("Нужны две активные полосы с фазой и замерами вокруг раздела.","Two enabled, phase-referenced measurements must cover the crossover."));
  if(bands.some(b=>protectionFloor(b)>hz*.72))
    throw Error(L("Защитный ФВЧ влияет на область раздела. Автоподбор фазы здесь недостоверен.","Protection affects the crossover region. Phase fitting is unreliable."));
  if(!!bands[0].settings?.delay_removed!==!!bands[1].settings?.delay_removed)
    throw Error(L("У полос разная компенсация времени пролёта. Проверьте замеры.","Mixed time-of-flight compensation. Check the measurements."));
}

export async function phasePreview(id:string):Promise<Comparison>{
  const key=editStamp(), all=appState.bands as BandState[],i=all.findIndex(b=>b.id===id);
  const lo=all[i],hi=all[i+1],hz=Math.sqrt((lo?.target.low_pass?.freq_hz??0)*(hi?.target.high_pass?.freq_hz??0));
  if(!lo||!hi||!hz||!Number.isFinite(hz))throw Error(L("Укажите оба среза раздела.","Set both crossover frequencies."));
  checkReference([lo,hi],hz);
  const edge=edgeKey(lo,hi), sr=exportSampleRate(),cfg=firExportRequest(lo).fir!;
  const freq=[...new Set([...buildLogGrid(2048,5,sr*.4999),hz])].sort((a,b)=>a-b);
  const center=freq.indexOf(hz);
  if(hz>=sr*.45||center<3||center>=freq.length-3)throw Error(L("Раздел вне диапазона FIR","Crossover outside FIR range"));
  const ready=()=>{if(editStamp()!==key)throw Error(L("Проект изменился. Повторите расчёт.","Project changed. Recalculate."))};
  const cache=new Map<string,Part>();
  async function response(b:BandState,e:Edit):Promise<Part>{
    ready();
    const tag=JSON.stringify([b.id,e.trims]);
    if(cache.has(tag))return {...cache.get(tag)!,delay:e.delay};
    const m=b.measurement!;
    // Evaluate the same WAV as export, subtract actual file latency. Host
    // compensation then brings every file to common N/2. Do not add PEQ twice.
    const h=await invoke<{realized_mag:number[];realized_phase:number[];warnings:string[]}>("generate_band_fir",{
      target:b.target,peq:b.peqBands.filter(p=>p.enabled),phaseTrims:e.trims,inspectAt:freq,
      settings:{taps:cfg.taps,sample_rate:sr,window:cfg.window,max_boost_db:cfg.maxBoostDb,noise_floor_db:cfg.noiseFloorDb,
        iterations:cfg.iterations,freq_weighting:cfg.freqWeighting,narrowband_limit:cfg.narrowbandLimit,
        nb_smoothing_oct:cfg.nbSmoothingOct,nb_max_excess_db:cfg.nbMaxExcessDb}});
    if(h.warnings.length)throw Error(h.warnings.join(" · "));
    const mag=interpOnGrid(m.freq,m.magnitude,freq,{logSpace:true,outside:-220}) as number[];
    const phase=interpPhaseOnGrid(m.freq,m.phase!,freq,{logSpace:true,outside:0,mag:m.magnitude}) as number[];
    const p={magnitude:mag.map((v,j)=>v+h.realized_mag[j]+b.target.reference_level_db),
      phase:phase.map((v,j)=>v+h.realized_phase[j]),delay:e.delay,sign:b.inverted?-1:1};
    cache.set(tag,p);return p;
  }
  const deg=(p:Part,k:number)=>p.phase[k]+(p.sign<0?180:0)-360*freq[k]*p.delay;
  function samples(a:Part,b:Part){
    return freq.map((f,k)=>({f,low:a.magnitude[k],high:b.magnitude[k],delta:wrap(deg(a,k)-deg(b,k))})).filter(p=>p.low>-130&&p.high>-130);
  }
  function summed(a:Part,b:Part,k:number){
    const z=(p:Part,fn:(a:number)=>number)=>10**(p.magnitude[k]/20)*fn(deg(p,k)*Math.PI/180);
    const re=z(a,Math.cos)+z(b,Math.cos),im=z(a,Math.sin)+z(b,Math.sin);
    return {mag:20*Math.log10(Math.max(1e-10,Math.hypot(re,im))),ph:Math.atan2(im,re)*180/Math.PI};
  }
  async function before(parts:Part[]){
    const common=Math.min(...parts.map(p=>p.delay));
    const ir=await invoke<{impulse:number[]}>("compute_sum_impulse",{freq,parts:parts.map(p=>({...p,delay:p.delay-common})),sampleRate:sr});
    return analyzePreRing(ir.impulse,sr,2000/hz).floorDb;
  }
  const originals=[asEdit(lo),asEdit(hi)];
  const base=[await response(lo,originals[0]),await response(hi,originals[1])];
  const clean=originals.map(e=>({...e,trims:e.trims.filter(t=>t.edge!==edge)}));
  const raw=[await response(lo,clean[0]),await response(hi,clean[1])];
  const fit=fitPhase(samples(raw[0],raw[1]),hz,edge);
  const neighbors:{p:Part;side:number;hz:number;loss:number}[]=[];
  let unknown=false;
  for(const side of [0,1]){
    const other=all[i+(side?2:-1)];
    if(!other)continue;
    const cut=(side?hi.target.low_pass:lo.target.high_pass)?.freq_hz;
    if(!cut||!other.targetEnabled||!other.measurement?.phase?.length){unknown=true;continue}
    try{
      checkReference([side?hi:lo,other],cut);
      const p=await response(other,asEdit(other));
      neighbors.push({p,side,hz:cut,loss:metrics(samples(base[side],p),cut).loss});
    }catch{unknown=true}
  }
  const indices=freq.map((_,k)=>k).filter(k=>Math.abs(Math.log2(freq[k]/hz))<=.55);
  const items:Choice[]=[],errors:string[]=[];
  async function assess(label:string,edits:Edit[]){
    const a=await response(lo,edits[0]),b=await response(hi,edits[1]);
    let neighbor=0;
    for(const n of neighbors)neighbor=Math.max(neighbor,metrics(samples(n.side?b:a,n.p),n.hz).loss-n.loss);
    const k=center,gd=-1000*wrap(summed(a,b,k+2).ph-summed(a,b,k-2).ph)/(360*(freq[k+2]-freq[k-2]));
    const report={...metrics(samples(a,b),hz),gd,sum:summed(a,b,k).mag,pre:[await before([a]),await before([b]),await before([a,b])],
      curves:indices.map(j=>summed(a,b,j).mag),neighbor,unknown};
    ready();
    let warning="";
    if(items.length){
      const old=items[0].report;
      if(neighbor>.12)warning=L("Потери соседнего стыка выросли","Adjacent crossover degraded");
      else if(report.pre.some((v,j)=>v!==null&&old.pre[j]!==null&&v>old.pre[j]!+3&&v> -65))warning=L("Вырос фон до пика","Higher pre-peak floor");
      else if(old.loss-report.loss<.03)warning=L("Малый выигрыш относительно исходного","Marginal gain over original");
      else if(items.length>1&&items[1].report.loss-report.loss<.03)
        warning=L("Относительно одной задержки выигрыш менее 0,03 дБ. Сначала сравните вариант «Задержка».","Less than 0.03 dB additional gain. Compare delay alone first.");
    }
    items.push({label,edits,report,warning});
  }
  await assess(L("Исходный","Current"),originals);
  const shifted=clean.map(e=>({...e}));
  shifted[1].delay=Math.round(shifted[1].delay*1e6+fit.us)/1e6;
  if(shifted[1].delay<0){shifted[0].delay-=shifted[1].delay;shifted[1].delay=0}
  await assess(L("Задержка","Delay"),shifted);
  for(const [name,share] of [[L("Фаза верхней","Upper phase"),1],[L("Фаза нижней","Lower phase"),0],[L("Обе поровну","Split phase"),.5]] as const){
    try{
      const edits=shifted.map((e,k)=>({...e,trims:scaledTrim(e.trims,fit.trim,k?share:share-1)}));
      await assess(name,edits);
    }catch(e){ready();errors.push(String(e))}
  }
  return {items,hz,key,limit:fit.limit,errors:[...new Set(errors)],frequencies:indices.map(k=>freq[k]),removed:!!lo.settings?.delay_removed};
}
