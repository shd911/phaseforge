import {createSignal} from "solid-js";
let serial=0;
export function publicMessage(input:unknown){
  return String(input).replace(/(?:https?|file|ssh):\/\/\S+|\/(?:Users|private|Volumes|home)\/[^\n"]+|\S+@\S+|(?:token|password|key|secret|authorization)\s*[:=].*/gi,"…").slice(0,360);
}
const [events,set]=createSignal<{id:number;at:string;command:string;error:string|null}[]>([]);
export const recordStudioEvent=(command:string,error?:unknown)=>{
  const event={id:++serial,at:new Date().toISOString(),command,error:error?publicMessage(error):null};
  set(prev=>[...prev.slice(-99),event]);
};
export const studioEvents=(since=0)=>({cursor:serial,truncated:since<(events()[0]?.id??1)-1,events:events().filter(e=>e.id>since)});
