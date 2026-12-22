import {onCleanup} from "solid-js";
export type PlotCommand={action:"snapshot"|"clear"|"fit"|"undo_zoom"|"visible"|"zoom"|"display";
  control?:"axis_tools"|"ir_db"|"ir_masking"|"sum_auto"|"sum_ref_ms"|"sum_subsonic"|"sum_nested"|"export_model"|"export_model_phase"|"export_fir"|"export_fir_phase"|"export_snapshot"|"export_snapshot_phase";ref_ms?:number;index?:number;label?:string;visible?:boolean;
  phase_bounds?:{min:number;max:number};bounds?:{xmin:number;xmax:number;ymin:number;ymax:number}};
export function displayRequest(a:PlotCommand,tab:string,sum:boolean){
  const c=a.control;
  if(!c||a.action!=="display"||(c.startsWith("sum_")&&(!sum||tab!=="freq"))||
     (c.startsWith("ir_")&&tab!=="ir")||(c.startsWith("export_")&&tab!=="export")||
     (c==="sum_ref_ms"?a.ref_ms===undefined||!Number.isFinite(a.ref_ms)||Math.abs(a.ref_ms)>100||a.visible!==undefined:a.visible===undefined||a.ref_ms!==undefined))
    throw Error("Review display control, value and tab");
  return c;
}
export function phaseRequest(a:PlotCommand,tab:string){
  const b=a.phase_bounds;
  if(b&&(b.min< -100000||b.max>100000||a.action!=="zoom"||!["freq","export"].includes(tab)||!(b.max-b.min>=10&&b.max-b.min<=720)))throw Error("Phase zoom requires 10–720 degrees on SPL/phase");
  return b;
}
type Control={get:()=>{band:string|undefined;tab:string;legend:{label:string;visible:boolean}[];snapshots:number;phase_bounds?:{min:number;max:number}|null;axes?:unknown;display?:unknown};apply:(args:PlotCommand)=>void};
let mounted:Control|undefined;
export function bindPlot(c:Control){mounted=c;onCleanup(()=>{if(mounted===c)mounted=undefined})}
export function plotControl(){return mounted}
