import {beforeEach,expect,it} from "vitest";
import {
  appState,createBand,resetAppState,setBandMeasurement,setBandPeqBands,
  setAlignmentDelay,setPhaseTrims,setIsDirty,isDirty,
} from "../bands";
import {canUndo,clearHistory,undo,redo} from "../history";
import {applyJointPreview,peqChanges} from "../peq-optimize";
import {editStamp} from "../../lib/phase-preview";
import {buildProjectData} from "../../lib/project-io";
import type {Measurement,PeqBand} from "../../lib/types";
import type {PeqPoint} from "../../lib/peq-assessment";

const lt:PeqBand={freq_hz:25.2,gain_db:6,q:.707,filter_type:"LinkwitzTransform",enabled:true};
const muted:PeqBand={freq_hz:700,gain_db:-4,q:1,filter_type:"Peaking",enabled:false};
const next:PeqBand={...muted,freq_hz:1100,enabled:true};
const trim={edge:"edge",hz:1700,offset:-.666,slope:-1.5};
function choices(){
  return appState.bands.map((b,i)=>({
    id:b.id,delay:i*.00092,trims:i?[trim]:[],
    audit:{points:(i?[next]:[lt,next]).map(band=>({band} as PeqPoint)),
      max_db:1,sigma_db:1,rms_db:1,score_db:1},
  }));
}
beforeEach(()=>{
  const bands=[createBand(1),createBand(2)];
  for(const b of bands)b.targetEnabled=true;
  resetAppState({bands,activeBandId:"__sum__",showPhase:true,showMag:true,showTarget:true,nextBandNum:3});
  for(const b of bands)setBandMeasurement(b.id,{
    name:"input",freq:[20,200,2000,20000],phase:[1,2,3,4],magnitude:[80,80,80,80],
    sample_rate:48000,source_path:null,metadata:{date:null,mic:null,notes:null,smoothing:null},
  } as Measurement);
  setBandPeqBands(bands[0].id,[lt,muted]);
  setAlignmentDelay(bands[1].id,.0011);
  setPhaseTrims(bands[1].id,[{...trim,offset:4}]);
  clearHistory();setIsDirty(false);
});
it("commits the inspected filters and absolute phase/delay with one undo and redo",()=>{
  const key=editStamp(),proposal=choices(),before=buildProjectData();
  expect(applyJointPreview(key,proposal,[[],[]])).toBe(true);
  expect(appState.bands[0].peqBands).toEqual([lt,muted,next]);
  expect(appState.bands[1].peqBands).toEqual([next]);
  expect(appState.bands[1].alignmentDelay).toBe(.00092);
  expect(appState.bands[1].phaseTrims).toEqual([trim]);
  expect(appState.bands.flatMap(peqChanges)).toEqual([]);
  expect(isDirty()).toBe(true);
  const after=buildProjectData();
  expect(after.bands[1].phase_trims).toEqual([trim]);
  expect(applyJointPreview(key,proposal,[[],[]])).toBe(false);
  undo();expect(canUndo()).toBe(false);
  expect(buildProjectData().bands).toEqual(before.bands);
  redo();expect(buildProjectData().bands).toEqual(after.bands);
});
it("refuses a changed project, including after undo even if settings match",()=>{
  const key=editStamp(),proposal=choices();
  setAlignmentDelay(appState.bands[1].id,.002);
  expect(applyJointPreview(key,proposal,[[],[]])).toBe(false);
  undo();
  expect(applyJointPreview(key,proposal,[[],[]])).toBe(false);
  expect(canUndo()).toBe(false);
});
it("never partially commits a field preview or incomplete or invalid proposal",()=>{
  const key=editStamp(),p=choices(),snapshot=buildProjectData();
  expect(applyJointPreview(key,p,[[],[{}]])).toBe(false);
  expect(applyJointPreview(key,p.slice(0,1),[[]])).toBe(false);
  expect(applyJointPreview(key,[...p].reverse(),[[],[]])).toBe(false);
  p[1].delay=NaN;
  expect(applyJointPreview(key,p,[[],[]])).toBe(false);
  expect(buildProjectData().bands).toEqual(snapshot.bands);
  expect(isDirty()).toBe(false);
  expect(canUndo()).toBe(false);
});
