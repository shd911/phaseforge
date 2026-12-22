import {onCleanup} from "solid-js";
const editors=new Map<string,()=>unknown>();
export function bindEditor(name:string,read:()=>unknown){
  editors.set(name,read);
  onCleanup(()=>{if(editors.get(name)===read)editors.delete(name)});
}
export function drafts(){
  return Object.fromEntries([...editors].map(([name,read])=>[name,read()]));
}
