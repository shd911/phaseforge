import {createSignal} from "solid-js";
export type Role="blocked"|"observer"|"engineer"|"operator";
type Client={id:string;label:string;role:Role;files?:boolean;signal?:boolean;volume?:boolean};
const [clients,set]=createSignal<Client[]>([]);
export {clients};
export function register(id:string,label:string){
  if(!clients().some(c=>c.id===id)){
    if(clients().length>=128)throw Error("Too many clients. Restart Studio.");
    set(list=>[...list,{id,label:label.replace(/[^a-z0-9а-я ._-]/gi,"").slice(0,48),role:"observer"}]);
  }
}
export function grant(id:string,role:Role){
  set(list=>list.map(c=>c.id===id?{...c,role,files:false,signal:false,volume:false}:c));
}
export function revokeWrites(){
  set(list=>list.map(c=>c.role==="blocked"?c:{...c,role:"observer",files:false,signal:false,volume:false}));
}
export const clientGrant=(id:string)=>clients().find(c=>c.id===id);
export const roleOf=(id:string)=>clients().find(c=>c.id===id)?.role??"blocked";
export function allowExtra(id:string,key:"files"|"signal"|"volume",on:boolean){
  set(rows=>rows.map(c=>c.id===id?{...c,[key]:on}:c));
}
export const hardware=new Set(["rew_series_start","rew_series_resume","rew_series_stop","hqp_volume","hqp_stop","rew_capture_start","rew_capture_stop","rew_capture_confirm","hqp_mac_check","hqp_agent_install","hqp_package_check","hqp_profile",
  "hqp_playlist_check","hqp_playlist_prepare","hqp_package_apply","hqp_restore","rew_watch","rew_watch_stop"]);
export function allowed(id:string,command:string,read:boolean){
  const role=roleOf(id);
  const client=clients().find(c=>c.id===id);
  if(command==="project_file_read")return role!=="blocked"&&!!client?.files;
  if(command==="hqp_volume")return role==="operator"&&!!client?.volume;
  if(["rew_capture_start","rew_series_start","rew_series_resume"].includes(command))return role==="operator"&&!!client?.signal;
  return role!=="blocked"&&(read||role==="operator"||role==="engineer"&&!hardware.has(command));
}
