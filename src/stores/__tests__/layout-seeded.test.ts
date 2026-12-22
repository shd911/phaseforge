import {it,expect,vi} from "vitest";
import * as B from "../bands";
import * as H from "../history";
import {captureOptimizedTarget,peqStaleReason} from "../peq-optimize";
vi.mock("../../lib/toast",()=>({showToast:vi.fn()}));
const f=(freq_hz:number)=>({freq_hz,filter_type:"LinkwitzRiley" as const,order:4,linear_phase:true,shape:null,q:null});
function init() {
  const bands=[1,2,3].map(B.createBand);
  bands[0].target.low_pass=f(300); bands[1].target.high_pass=f(300);
  bands[1].target.low_pass=f(3000); bands[2].target.high_pass=f(3000);
  bands[0].linkedToNext=bands[1].linkedToNext=true;
  B.resetAppState({bands,activeBandId:bands[1].id,nextBandNum:4,showMag:true,showPhase:true,showTarget:true});
  H.clearHistory(); B.setIsDirty(false);
  return B.appState.bands;
}
it("joins at the upper HP without lowering it, invalidates stale optimization and restores the original on undo",()=>{
  const [a,b,c]=init();
  B.setBandPeqBands(a.id,[{freq_hz:100,gain_db:-3,q:2,enabled:true,filter_type:"Peaking"}]);
  B.setBandPeqOptimizedTarget(a.id,captureOptimizedTarget(a));
  B.setAlignmentDelay(c.id,.004); B.toggleBandInverted(c.id);
  H.clearHistory();
  B.removeBand(b.id);
  expect(a.target.low_pass).toMatchObject(f(3000));
  expect(c.target.high_pass).toMatchObject(f(3000));
  expect(a.linkedToNext).toBe(true); expect(c.inverted).toBe(true);expect(c.alignmentDelay).toBe(.004);
  expect(peqStaleReason(a)).toBeTruthy();
  H.undo(); expect(B.appState.bands[0].target.low_pass?.freq_hz).toBe(300);
  expect(B.appState.activeBandId).toBe(b.id);
  H.redo(); expect(B.appState.bands[0].target.low_pass?.freq_hz).toBe(3000);
});
it.each([0,1])("does not touch unlinked edge %i",i=>{
  const bands=init(); B.toggleBandLinked(bands[i].id);B.removeBand(bands[1].id);
  expect(B.appState.bands[0].linkedToNext).toBe(false);
  expect(B.appState.bands[0].target.low_pass?.freq_hz).toBe(300);
  expect(B.appState.bands[1].target.high_pass?.freq_hz).toBe(3000);
});
it.each([175,0xace2026,0xdeadbeef,789234])("1500 real band actions, seed %i",seed=>{
  init();
  let rng=seed;
  const pick=(n:number)=>{rng=(Math.imul(rng,1664525)+1013904223)>>>0;return Math.floor(rng/4294967296*n)};
  const counts=Array(10).fill(0);
  for(let k=0;k<1500;k++){
    const bands=B.appState.bands,n=bands.length,i=pick(n),b=bands[i];
    H.separateHistoryEdits();
    const cmd=n<2?0:pick(10);
    counts[cmd]++;
    switch(cmd){
      case 0:if(n<9)B.addBand();else B.removeBand(b.id);break;
      case 1:B.removeBand(b.id);break;
      case 2:B.moveBand(i,(i+1+pick(n-1))%n);break;
      case 3:B.toggleBandLinked(bands[pick(n-1)].id);break;
      case 4:B.setBandLowPass(b.id,f(40+pick(15961)));break;
      case 5:B.setBandHighPass(b.id,f(40+pick(15961)));break;
      case 6:B.setBandLowPass(b.id,null);break;
      case 7:B.setBandHighPass(b.id,null);break;
      case 8:if(H.canUndo())H.undo();else B.toggleBandInverted(b.id);break;
      case 9:if(H.canRedo())H.redo();else B.setAlignmentDelay(b.id,pick(100)/10000);break;
    }
    const after=B.appState.bands;
    function fail(reason:string):never {throw Error(JSON.stringify({seed,k,cmd,i,reason,edges:after.map(b=>[b.target.high_pass?.freq_hz,b.target.low_pass?.freq_hz,b.linkedToNext])}))}
    if(!after.length||new Set(after.map(x=>x.id)).size!==after.length||!B.activeBand())fail("identity");
    if(B.complementIssues().length)fail("orphan");
    after.forEach((x,j)=>{
      const hp=x.target.high_pass, lp=x.target.low_pass;
      if(hp&&lp&&!(hp.freq_hz<lp.freq_hz))fail("order");
      for(const s of [hp,lp])if(s&&!(s.freq_hz>=20&&s.freq_hz<=30000))fail("range");
      if(!x.linkedToNext)return;
      const next=after[j+1];if(!next)fail("last link");
      const other=next.target.high_pass;
      if(lp&&other&&lp.freq_hz!==other.freq_hz)fail("link mismatch");
    });
  }
  expect(Math.min(...counts)).toBeGreaterThan(60);
});

it.each(["missing","double","frequency","order","phase","family","unlinked","q","valid"])("classifies saved 1 − H: %s",kind=>{
  const [a,b]=[B.createBand(1),B.createBand(2)];
  const low={...f(300),filter_type:"Custom" as const,q:.6,complementary:true};
  a.linkedToNext=kind!=="unlinked";
  a.target.low_pass=low;
  b.target.high_pass=kind==="missing"?null:{...low,complementary:kind==="double",linear_phase:kind!=="phase",
    filter_type:kind==="family"?"Butterworth":"Custom",freq_hz:kind==="frequency"?301:300,
    order:kind==="order"?2:4,q:kind==="q"?.709:.6};
  B.resetAppState({bands:[a,b],activeBandId:a.id,nextBandNum:3,showMag:true,showPhase:true,showTarget:true});
  H.clearHistory();B.setIsDirty(false);
  expect(B.complementIssues()).toHaveLength(kind==="double"?2:kind==="valid"?0:1);
  expect(B.repairComplements("old")).toBe(false);
  expect(B.isDirty()).toBe(false);expect(H.canUndo()).toBe(false);
  expect(B.repairComplements(B.geometryStamp())).toBe(kind!=="valid");
  expect(B.complementIssues()).toEqual([]);
  expect(B.isDirty()).toBe(kind!=="valid");
});

it("refuses an impossible join before history and restores a missing HP from a valid LP",()=>{
  const [a,b,c]=init();
  B.setBandHighPass(c.id,null);
  B.setBandLowPass(c.id,f(200));
  H.clearHistory();B.setIsDirty(false);
  expect(B.removeBand(b.id)).toBe(false);expect(B.appState.bands.length).toBe(3);
  expect(H.canUndo()).toBe(false);expect(B.isDirty()).toBe(false);
  B.setBandLowPass(c.id,f(5000));B.removeBand(b.id);
  expect(B.appState.bands[1].target.high_pass).toMatchObject(f(300));
  expect(B.appState.bands[1].target.low_pass).toMatchObject(f(5000));
});
