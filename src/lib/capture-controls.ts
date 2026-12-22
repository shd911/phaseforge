import {createSignal,onCleanup} from "solid-js";
type Capture={series?:(plan:import("./measurement-series").SeriesPlan,allowed:()=>boolean,resume?:boolean)=>void;canResume?:()=>boolean;back?:()=>void;approve?:()=>void;trace?:()=>import("./rew").RewTrace|undefined;discard?:()=>void;start?:(permitted:()=>boolean,request?:{ticket:number;deadline:number})=>Promise<void>;
  state:()=>{band_id:string;route:string;mode:string;active:boolean;busy:boolean;checked:boolean;issues:string[];error:string;distance_cm:number|null;role:string;result:string|null;message:string};
  clearConfirmation:()=>void;refresh:()=>Promise<void>; watch:(allowed?:()=>boolean)=>Promise<void>;stop:()=>Promise<void>;keep:()=>void;
};
type Import={traces?:()=>import("./rew").RewTrace[];snapshot?:()=>unknown;replace?:(rows:{band_id:string;traces:import("./rew").RewChoice[]}[])=>void;next?:(id:string,opt:import("./rew-capture").CaptureOptions)=>void;preview:()=>Promise<unknown>;apply:()=>void;current:()=>unknown};
export const [capturePanel,setCapture]=createSignal<Capture>();
export const [importPanel,setImport]=createSignal<Import>();
export function bindCapture(controls:Capture){
  setCapture(controls);
  onCleanup(()=>{if(capturePanel()===controls)setCapture(undefined)});
}
export function bindImport(controls:Import){
  setImport(controls);
  onCleanup(()=>{if(importPanel()===controls)setImport(undefined)});
}
