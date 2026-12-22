import {createSignal} from "solid-js";
import {publicMessage,recordStudioEvent} from "./studio-events";

export type SeriesPoint={
  side:"L"|"R";mic_mm:{x_mm:number;y_mm:number;z_mm:number};
  direct?:{device:string;reference:string;outputs:{channel:string;hp_hz:number}[]};
};
export interface SeriesPlan {
  band_ids:string[];master_db:number;distance_cm:number;points?:SeriesPoint[];
}
export function itinerary(input:SeriesPlan,direct:boolean):SeriesPlan{
  const {points,band_ids}=input;
  if(!band_ids.length||new Set(band_ids).size!==band_ids.length)throw Error("Check bands");
  if(!points&&!direct)return input;
  if(!points?.length||points.length>9||Math.abs(input.distance_cm-points[0].mic_mm.z_mm/10)>1e-8)throw Error("Review positions and first distance");
  for(const p of points){
    const d=p.direct;
    if(!(p.mic_mm.z_mm>0)||!["R","L"].includes(p.side)||!!d!==direct)throw Error("Review side, microphone and route");
    if(d&&(!d.device.trim()||!d.reference.trim()||d.outputs.length!==band_ids.length||
       d.outputs.some(o=>!o.channel.trim()||o.channel.includes("+")||o.channel===d.reference||!(o.hp_hz>=5&&o.hp_hz<=40000))))
      throw Error("Review Direct outputs, reference and protection");
  }
  return structuredClone({...input,band_ids:points.flatMap(()=>band_ids)});
}
export function location(plan:SeriesPlan,index:number){
  const width=plan.band_ids.length/(plan.points?.length??1);
  const point_index=Math.floor(index/width),point=plan.points?.[point_index];
  return {point_index,point,output:point?.direct?.outputs[index%width]};
}
export function needsPause(plan:SeriesPlan,index:number){
  if(!plan.points||index<=0)return false;
  const now=location(plan,index),last=location(plan,index-1);
  return now.point_index!==last.point_index||!!now.point?.direct;
}
export type SeriesControl={
  permit:()=>boolean;
  evidence?:(id:string)=>Record<string,unknown>;
  select:(id:string,live:()=>boolean)=>Promise<void>;
  start:(permit:()=>boolean)=>Promise<void>;
  state:()=>{active:boolean;result:string|null;error:string};
  retain:()=>void;
  cancelFinish?:()=>void;
  stop:()=>Promise<void>;
  mute:()=>Promise<void>;
};
type Series={state:"paused"|"running"|"stopping"|"failed"|"complete"|"cancelled";plan:SeriesPlan;
  current:string|null;completed:{band_id:string;uuid:string;point_index?:number;evidence?:Record<string,unknown>}[];error?:string};
const [series,show]=createSignal<Series>();
export {series};
export function clearSeries(){if(!runningSeries())show(undefined)}
export const runningSeries=()=>["running","stopping"].includes(series()?.state??"");
let interrupt:(()=>void)|undefined;
export function stopSeries(){
  const s=series();
  if(s?.state==="paused"){
    show({...s,state:"cancelled"});recordStudioEvent("series.cancelled");
  }else interrupt?.();
}
export function startSeries(plan:SeriesPlan,control:SeriesControl,resume=false){
  const previous=resume?series():undefined;
  if(resume&&(!previous||!["paused","cancelled","failed"].includes(previous.state)||previous.plan!==plan||
    previous.completed.length>=plan.band_ids.length))throw Error("No resumable series");
  if(runningSeries()||!plan.band_ids.length||!plan.points&&new Set(plan.band_ids).size!==plan.band_ids.length||!control.permit())throw Error("Review session and band list");
  let cancelled=false;
  const live=()=>!cancelled&&control.permit();
  const guard=()=>{if(!live())throw Error("Series cancelled or permission revoked")};
  const completed:Series["completed"]=[...(previous?.completed??[])];
  const update=(state:Series["state"],current:string|null,error?:string)=>show({plan,state,current,completed:[...completed],error});
  interrupt=()=>{if(cancelled)return;cancelled=true;control.cancelFinish?.();update("stopping",series()?.current??null)};
  recordStudioEvent("series.start");
  update("running",null);
  return (async()=>{
    let band:string|null=null;
    try{
      for(const id of plan.band_ids.slice(completed.length)){
        band=id;guard();
        if(completed.length>(previous?.completed.length??0)&&needsPause(plan,completed.length)){
          update("paused",id);recordStudioEvent("series.paused");return series()!;
        }
        update("running",id);
        await control.select(id,live);
        guard();
        await control.start(live);
        const deadline=Date.now()+185000;
        while(control.state().active){
          guard();
          if(Date.now()>deadline)throw Error("Series timeout");
          await new Promise(resolve=>setTimeout(resolve,120));
        }
        guard();
        const {error,result}=control.state();
        if(error||!result||completed.some(r=>r.uuid===result))throw Error(error||"Missing or duplicate UUID");
        await control.mute();
        guard();
        const evidence=control.evidence?.(id);
        const point_index=location(plan,completed.length).point_index;
        control.retain();
        completed.push({band_id:id,uuid:result,...(plan.points?{point_index}:{}),...(evidence?{evidence}:{})});
        recordStudioEvent("series.keep");
      }
      update("complete",null);recordStudioEvent("series.complete");
    }catch(e){
      let error=publicMessage(e);
      try{if(control.state().active)await control.stop()}catch{error+=" · Stop ?"}
      const detail=control.state().error;
      if(detail&&!error.includes(detail))error=publicMessage(detail)+" · "+error;
      try{await control.mute()}catch{error+=" · Проверьте MUTE"}
      update(cancelled?"cancelled":"failed",band,error);recordStudioEvent("series.interrupted",error);
    }finally{interrupt=undefined}
    return series()!;
  })();
}
