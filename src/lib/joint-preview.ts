import {invoke} from "@tauri-apps/api/core";
import {appState, type BandState} from "../stores/bands";
import {previewPeq, setComputing} from "../stores/peq-optimize";
import {checkReference,edgeKey,editStamp} from "./phase-preview";
import {firExportRequest} from "./fir-export";
import {buildLogGrid,interpOnGrid,interpPhaseOnGrid} from "./band-evaluator/grid";
import {wrap,type PhaseTrim} from "./phase-fit";
import {searchRobust,timingRisk,timingUs} from "./robust-fit";
import {acoustic,edits,report,samples,type Channel,type Inspection} from "./joint-fit";
import type {PeqAudit,PeqField} from "./peq-assessment";
import {timingWarnings} from "./rew";
import {L} from "./i18n";

export async function jointPreview(bands:BandState[],field:PeqField){
  const key=editStamp();
  const ready=()=>{
    if(key!==editStamp())throw Error(L("Проект изменился. Повторите подбор.","Project changed. Recalculate."));
  };
  if(bands.length<2||appState.bands.length!==bands.length||bands.some((b,i)=>b.id!==appState.bands[i].id))
    throw Error(L("Нужны все соседние полосы проекта с замерами.","Include all project bands in their original order."));
  const cfg=firExportRequest(bands[0]).fir!;
  const settings={taps:cfg.taps,sample_rate:cfg.sampleRate,window:cfg.window,max_boost_db:cfg.maxBoostDb,
    noise_floor_db:cfg.noiseFloorDb,iterations:cfg.iterations,freq_weighting:cfg.freqWeighting,
    narrowband_limit:cfg.narrowbandLimit,nb_smoothing_oct:cfg.nbSmoothingOct,nb_max_excess_db:cfg.nbMaxExcessDb};
  const edges=bands.slice(1).map((b,i)=>{
    const a=bands[i];
    const hz=Math.sqrt((a.target.low_pass?.freq_hz??0)*(b.target.high_pass?.freq_hz??0));
    checkReference([a,b],hz);
    if(hz>=cfg.sampleRate*.45)throw Error(L("Раздел вне диапазона FIR","Crossover outside FIR range"));
    return {edge:edgeKey(a,b),hz};
  });
  if(edges.some((e,i)=>i>0&&e.hz<=edges[i-1].hz))throw Error(L("Проверьте порядок полос","Check band order"));
  const {rows,errors}=await previewPeq(bands,field,true);
  ready();
  if(errors.length||rows.length!==bands.length)throw Error(errors.join(" · ")||"Incomplete PEQ fit");
  setComputing(true);
  try{
    const lo=rows[0].assessment!.passband[0],hi=Math.min(cfg.sampleRate*.49,rows.at(-1)!.assessment!.passband[1]);
    if(!(hi>lo)||edges.some(e=>e.hz<=lo||e.hz>=hi))throw Error(L("Раздел вне диапазона подбора","Crossover outside fit range"));
    const grid=[...new Set([...buildLogGrid(1500,lo,hi),...edges.map(e=>e.hz),
      ...[50,100,300,800,2000,6000,10000,16500].filter(f=>f>lo&&f<hi)])].sort((a,b)=>a-b);
    const cache=new Map<string,Promise<Inspection>>();
    const channels:Channel[]=[];
    const skipped:string[]=timingWarnings(bands);
    const inspect=async(i:number,a:PeqAudit,trims:PhaseTrim[])=>{
      ready();
      const peq=a.points.map(p=>p.band);
      const tag=JSON.stringify([i,peq,trims]);
      if(!cache.has(tag))cache.set(tag,invoke<Inspection>("joint_fir",{
        target:bands[i].target,settings,peq,trims,freq:grid,zoneMs:channels[i].zone,
      }));
      const h=await cache.get(tag)!;
      ready();
      return h;
    };
    for(const [i,b] of bands.entries()){
      ready();
      const m=b.measurement!,p=rows[i].pool!;
      const mag=interpOnGrid(m.freq,m.magnitude,grid,{logSpace:true,outside:-220}) as number[];
      const phase=interpPhaseOnGrid(m.freq,m.phase!,grid,{logSpace:true,outside:0,mag:m.magnitude}) as number[];
      const weights=interpOnGrid(m.freq,p.confidence,grid,{logSpace:true,outside:0}) as number[];
      // Local phase roughness after removing a linear trend. A pure delay
      // must not by itself reduce measurement confidence.
      const confidence=weights.map((w,j)=>{
        if(j<5||j+5>=grid.length)return w;
        const left=wrap(phase[j]-phase[j-5])/(grid[j]-grid[j-5]);
        const right=wrap(phase[j+5]-phase[j])/(grid[j+5]-grid[j]);
        const rough=(left-right)*(grid[j+5]-grid[j-5])/4;
        return w/(1+(rough/15)**2);
      });
      const zone=4000/Math.min(edges[i-1]?.hz??Infinity,edges[i]?.hz??Infinity);
      const channel:Channel={id:b.id,name:b.name,delay:b.alignmentDelay??0,zone,
        trims:b.phaseTrims?.map(v=>({...v}))??[],confidence,
        mag:mag.map(x=>x+b.target.reference_level_db),phase:phase.map(x=>x+(b.inverted?180:0)),options:[]};
      channels.push(channel);
      for(const audit of [p.assessment.selected,...p.alternatives]){
        try{channel.options.push({audit,fir:await inspect(i,audit,channel.trims)});}
        catch(e){ready();if(!channel.options.length)throw e;skipped.push(String(e))}
      }
    }
    const result=await searchRobust(grid,channels,edges,(i,k,t)=>inspect(i,channels[i].options[k].audit,t));
    ready();
    // Measure the actual project separately. Never let its PEQ enter the
    // approved search pool or treat the nominal refit as the user's settings.
    const measureCurrent=async()=>{
      const current:Channel[]=[];
      for(const [i,b] of channels.entries()){
        const audit=rows[i].assessment!.current;
        current.push({...b,options:[{audit,fir:await inspect(i,audit,b.trims)}]});
      }
      const plan={indices:current.map(()=>0),moves:edges.map(()=>({us:0})),cost:0};
      const h=current.map(c=>c.options[0].fir);
      const actual=report(grid,current,edges,plan,edits(current,plan,1),h);
      const parts=current.map((c,i)=>acoustic(c,h[i],grid,c.delay));
      const data=edges.map((e,i)=>samples(parts[i],parts[i+1],grid,e.hz));
      return {...actual,timing:{
        joints:data.map((d,i)=>timingRisk(d,edges[i].hz)),
        independent:data.map((d,i)=>timingRisk(d,edges[i].hz,timingUs*2)),
      }};
    };
    const current=await measureCurrent().catch(e=>{ready();skipped.push(String(e));return null});
    ready();
    return {...result,current,issues:[...new Set([...skipped,...result.issues])],firCount:cache.size,
      temporary:rows.map(r=>r.temporary?r.assessment!.references:[]),
      removed:!!bands[0].settings?.delay_removed, references:rows.map(r=>r.assessment!.references),
      preview_id:null};
  }finally{setComputing(false)}
}
export type JointPreview=Awaited<ReturnType<typeof jointPreview>>;
