import {it,expect} from "vitest";
import {fitPhase,metrics,scaledTrim,trimDegrees,wrap} from "../phase-fit";
import {applyEdits,asEdit,checkReference,editStamp,edgeKey} from "../phase-preview";
import {appState,createBand,removeBand,resetAppState,setAlignmentDelay} from "../../stores/bands";
import {clearHistory,undo,redo,canUndo} from "../../stores/history";
import {buildProjectData} from "../project-io";

const hz=1700;
const synthetic=(delay=77,phi=0)=>Array.from({length:121},(_,i)=>{
  const x=(i-60)/100, f=hz*2**x;
  return {f,low:-6-12*x,high:-6+12*x,delta:wrap(-.00036*f*delay+phi*x)};
});
it("uses the correct delay sign and microsecond scale",()=>{
  for (const d of [-86,0,77,210]){
    const result=fitPhase(synthetic(d),hz,"x");
    expect(result.us).toBe(d);
    expect(result.trim.offset).toBeCloseTo(0,5);
    expect(result.limit).toBe(false);
  }
});
it("improves a sloped phase and never stacks a second correction on the same junction",()=>{
  const data=synthetic(74,55), {trim,us}=fitPhase(data,hz,"x");
  const sibling={...trim,edge:"y",hz:120};
  const upper=scaledTrim([trim,sibling],trim,.5);
  const lower=scaledTrim([],trim,-.5);
  expect(upper).toHaveLength(2);
  expect(upper[0]).toEqual(sibling);
  expect(trimDegrees(upper,850)).toBe(0);
  expect(trimDegrees(upper,3400)).toBe(0);
  const delay=data.map(p=>({...p,delta:p.delta+.00036*p.f*us}));
  const tuned=delay.map(p=>({...p,delta:p.delta+trimDegrees(lower,p.f)-trimDegrees(upper,p.f)}));
  expect(metrics(tuned,hz).loss).toBeLessThan(metrics(delay,hz).loss);
  expect(metrics(tuned,hz).rms).toBeLessThan(metrics(delay,hz).rms);
});
it("rejects missing overlap, inconsistent timing and marks boundary solutions",()=>{
  expect(()=>fitPhase(synthetic().slice(61),hz,"x")).toThrow();
  expect(()=>fitPhase(synthetic().map(p=>({...p,high:-120})),hz,"x")).toThrow();
  expect(fitPhase(synthetic(280),hz,"x").limit).toBe(true);
  const freq=synthetic().map(p=>p.f);
  const pair=[false,true].map(delay_removed=>({targetEnabled:true,measurement:{freq,phase:freq},settings:{delay_removed}}));
  expect(()=>checkReference(pair as any,hz)).toThrow(/компенсация|compensation/);
});
it("saves v3 only while a phase edit exists, undoes the entire pair and rejects stale previews",()=>{
  const bands=[createBand(1),createBand(2)];
  resetAppState({bands,activeBandId:"__sum__",showPhase:true,showMag:true,showTarget:true,nextBandNum:3});
  clearHistory();
  const [a,b]=appState.bands,edge=edgeKey(a,b),key=editStamp();
  const changes=[{...asEdit(a),delay:.000256},{...asEdit(b),trims:[{edge,hz,offset:10,slope:3}]}];
  expect(applyEdits(changes,key)).toBe(true);
  expect(buildProjectData().version).toBe(3);
  expect(buildProjectData().bands[1].phase_trims).toEqual(changes[1].trims);
  undo();
  expect(canUndo()).toBe(false);
  expect(buildProjectData().version).toBeLessThan(3);
  expect(appState.bands[0].alignmentDelay).toBe(0);
  redo();
  expect(appState.bands[1].phaseTrims).toEqual(changes[1].trims);
  expect(appState.bands[0].alignmentDelay).toBe(.000256);
  const staleKey=editStamp();
  setAlignmentDelay(a.id,.000074);
  expect(applyEdits(changes,staleKey)).toBe(false);
  expect(appState.bands[0].alignmentDelay).toBe(.000074);
  removeBand(a.id);
  expect(appState.bands[0].phaseTrims?.length??0).toBe(0);
  undo();
  expect(appState.bands[1].phaseTrims).toEqual(changes[1].trims);
});
