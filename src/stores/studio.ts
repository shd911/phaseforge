import {resetPlayer} from "../lib/player-link";
import {createSignal,untrack} from "solid-js";
import {setupStatus} from "../lib/setup";
import {activeBand,appState,setActiveBand,setPlotTab} from "./bands";

export type Section="measurement"|"target"|"peq";
const [sections,setSections]=createSignal<Record<string,Section>>({});
export const section=()=>sections()[appState.activeBandId]??(!activeBand()?.measurement?"measurement":activeBand()?.peqBands.length?"peq":"target");
export function selectSection(tab:Section){
  setSections(prev=>({...prev,[appState.activeBandId]:tab}));
}
export function openEq(id:string){
  setActiveBand(id);setPlotTab("freq");selectSection("peq");
}
export const [edge,setEdge]=createSignal<string|null>(null);
export const [matrix,setMatrix]=createSignal(false);
export const [showSetup,setShowSetup]=createSignal(false);
const [setupStep,setStep]=createSignal(0);
export {setupStep};
// Remember navigation only, never a playback target, armed state or completion.
let stepKey:string|null=null;
function resumeStep(path:string|null){
  stepKey=path?"pf.guide.step/"+path.normalize("NFC"):null;
  let saved=0;
  if(stepKey)try{
    const raw=localStorage.getItem(stepKey);
    if(raw&&/^(?:[1-9]|10)$/.test(raw))saved=Number(raw);
  }catch{/* storage is optional */}
  // Evaluate once on project load, otherwise editing geometry would reset the UI.
  setStep(saved||(path?untrack(()=>setupStatus(appState).suggested_step):0));
}
export function setSetupStep(step:number){
  if(!Number.isInteger(step)||step<1||step>10)return;
  setStep(step);
  if(stepKey)try{localStorage.setItem(stepKey,String(step))}catch{/* session only */}
}
export const [roomOpen,openRoom]=createSignal(false);
export const [bemOpen,openBem]=createSignal(false);
export function startSetup(step=setupStep()||setupStatus(appState).suggested_step){
  setSetupStep(step);setShowSetup(true);
}
export function afterSetupAction(from:number,to:number){
  if(showSetup()&&setupStep()===from)setSetupStep(to);
}
export const [matrixWizard,openMatrixWizard]=createSignal(false);
export const [geometryOpen,openGeometry]=createSignal(false);
export const [acquiring,setAcquiring]=createSignal(false);
const [playback,setPlayback]=createSignal<import("../lib/rew-capture").Route>("hqp");
export {playback,setPlayback};
export const [rewBand,setRewBand]=createSignal<string|null>(null);
export const [captureRequest,setCaptureRequest]=createSignal<import("../lib/rew-capture").CaptureOptions>();
export function openRew(id:string|null,request?:import("../lib/rew-capture").CaptureOptions){
  setCaptureRequest(request);
  setRewBand(id);
}
export const [fitScope,openFit]=createSignal<{id?:string;joint?:boolean}|null>(null);
export const [phaseEdge,openPhase]=createSignal<string|null>(null);
export const [axisTools,setAxisTools]=createSignal(false);
export function resetStudio(path:string|null=null){
  resetPlayer();
  openMatrixWizard(false);setShowSetup(false);resumeStep(path);openRoom(false);openBem(false);
  setEdge(null);openGeometry(false);openRew(null);openFit(null);openPhase(null);setSections({});
}
