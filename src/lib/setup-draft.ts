// Only editable form values live in a setup draft. Never persist the player's
// exported settings, file paths, or turn unreviewed XML into live routing.
import type {Draft} from "./hqp";
import {STANDARD_SAMPLE_RATES} from "./types";

export type WaveRate={rate:number;rateSource?:"manual"|"xml"};
export type SetupDraft=WaveRate&{
  routing:Draft;method:"hqp"|"direct"|"later";
  guide:boolean;imported:boolean;noteOnly:boolean;
};

export function validDraft(value:unknown,ids:string[]):value is SetupDraft{
  const d=value as SetupDraft|undefined,r=d?.routing;
  const number=(v:unknown)=>typeof v==="number"&&Number.isFinite(v);
  const text=(v:unknown)=>typeof v==="string"&&v.length<=1024;
  return !!d&&!!r&&["hqp","direct","later"].includes(d.method)&&STANDARD_SAMPLE_RATES.includes(d.rate)
    &&(d.rateSource===undefined||d.rateSource==="manual"||d.rateSource==="xml")
    &&[d.guide,d.imported,d.noteOnly].every(v=>typeof v==="boolean")
    &&[r.outputs,r.reference,r.reference_hp,r.reference_slope,r.gain].every(number)
    &&[r.side,r.sweep].every(v=>v==="L"||v==="R")
    &&Array.isArray(r.rows)&&ids.length>0&&ids.length<=8&&r.rows.length===ids.length
    &&r.rows.every((row,i)=>row&&row.id===ids[i]&&[row.left,row.right,row.label].every(text)&&number(row.hp)&&number(row.slope));
}
