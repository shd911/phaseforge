// @vitest-environment jsdom
import {beforeEach,expect,it,vi} from "vitest";
import {render} from "solid-js/web";
import {invoke} from "@tauri-apps/api/core";
import {timingWarnings} from "../lib/rew";
import {execute} from "./checked-execute";
import {setAccess} from "./model";
import {assignedRoom,withAssignment,comparison,firstReflections,micFromBaffle,previewRoom,resample,traces,type Room} from "../lib/fdtd";
import {buildProjectData,restoreState,setCurrentProjectPath} from "../lib/project-io";
import * as B from "../stores/bands";
import {undo,redo,clearHistory} from "../stores/history";
import * as S from "../stores/studio";
import StudioDialogs from "../components/StudioDialogs";
vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn()}));
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:vi.fn(),open:vi.fn(),save:vi.fn()}));
vi.mock("../lib/toast",()=>({showToast:vi.fn()}));
const room:Room={size:[4,5,2.7],source:[1,.6,1],mic:[1.8,3.4,1.2],second:[1.8,2.5,1.2],alpha:[.15,.15,.15,.15,.15,.15],limit_hz:200};
const freq=Array.from({length:151},(_,i)=>20+i);
const peak=(f:number)=>freq.map(x=>10*Math.exp(-((x-f)**2)/6));
const data={grid:[30,36,20],dt_us:200,seconds:.64,step_m:[.14,.14,.14],freq,a:peak(50),b:peak(80)};
const call=(name:string,args:Record<string,unknown>={})=>execute({name,args,client:"test",ticket:1,deadline:Date.now()+20000});
const raw=()=>JSON.parse(JSON.stringify(buildProjectData()));
beforeEach(()=>{
  vi.resetAllMocks();
  vi.mocked(invoke).mockImplementation(async cmd=>cmd==="fdtd_simulate"?data:cmd==="mcp_pending");
  setCurrentProjectPath("/tmp/Room.pfproj");setAccess("read");S.resetStudio();
  B.resetAppState({bands:[B.createBand(1)],activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:2});
  clearHistory();B.setIsDirty(false);
});
it("maps local speaker axes and separates mirror paths from pressure",()=>{
  expect(micFromBaffle([1,1,1],{x_mm:150,y_mm:150,z_mm:-20},{x_mm:120,y_mm:130,z_mm:1000})).toEqual([.97,2.02,1.02]);
  const r=firstReflections({...room,source:[1,1,1]},[1,2,1]);
  expect(r.find(x=>x.face===2)?.first_hz).toBeCloseTo(343/4);
});
it("never extrapolates or matches across missing data and only matches like extrema",()=>{
  const model=peak(50);
  expect(comparison(freq,model,peak(52)).features[0].measured_hz).toBe(52);
  expect(comparison(freq,model,peak(55)).features[0].measured_hz).toBeNull();
  expect(comparison(freq,model,peak(50).map(x=>-x)).features[0].measured_hz).toBeNull();
  expect(comparison(freq,model,freq.map(()=>null)).overlap).toBe(false);
  const b=B.createBand(1);
  b.rew=[{uuid:"x",role:"primary",info:{title:"M",studioCapture:{protection:{hp:40,slope:24,rate:48000}}},
    high:86,measurement:{freq:[25,40,60,61,80,90],magnitude:[1,2,3,4,5,6]}} as any];
  expect(resample(traces(b)[0],[20,40,80,83,90,120])).toEqual([null,null,5,null,null,null]);
});
it("B−A cancels common driver response and ignores constant gain offsets",async()=>{
  const b=B.createBand(1);
  b.rew=[data.a,data.b].map((v,i)=>({role:i?"support":"primary",uuid:"test"+i,info:{title:"M"},measurement:{freq,magnitude:v.map((x,j)=>x+60+i*3+Math.sin(j)*4)}} as any));
  const r=await previewRoom(room,b,undefined,"test1");
  expect(r.a.overlap).toBe(true);
  expect(r.delta!.model.every((v,i)=>Math.abs(v-r.delta!.measured[i]!)<1e-8)).toBe(true);
  await expect(previewRoom(room,b,"test0","test0")).rejects.toThrow();
});
it("MCP simulates without edits and rejects missing input, invalid room and band",async()=>{
  const before=raw(),band_id=B.appState.bands[0].id;
  await expect(call("fdtd_preview",{band_id})).rejects.toThrow();
  await expect(call("fdtd_preview",{room:{...room,alpha:[.2]},band_id})).rejects.toThrow();
  await expect(call("fdtd_preview",{room,band_id:"unknown"})).rejects.toThrow();
  const out=await call("fdtd_preview",{room,band_id});
  expect(out.a.features[0].hz).toBe(50);expect(out.a.overlap).toBe(false);
  expect(raw()).toEqual(before);expect(B.isDirty()).toBe(false);
});
it("requires explicit apply and round-trips v8 with history and unchanged DSP",async()=>{
  const before=raw();
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><StudioDialogs/>,host);
  try{
    S.openRoom(true);
    const button=()=>host.querySelector<HTMLButtonElement>(".dlg-btn-primary")!;
    button().click();expect(host.querySelector('[role="alert"]')).toBeTruthy();
    host.querySelector<HTMLButtonElement>(".room-split .tb-btn")!.click();
    button().click();
    await vi.waitFor(()=>expect(host.querySelector(".room-graph")).toBeTruthy());
    expect(B.isDirty()).toBe(false);expect(raw()).toEqual(before);
    button().click();expect(S.roomOpen()).toBe(false);
    const next=raw();expect(next.version).toBe(8);expect(next.room).toEqual(room);
    expect(next.bands).toEqual(before.bands);
    undo();expect(raw().room).toBeUndefined();redo();expect(raw().room).toEqual(room);
    await restoreState(next,null);expect(raw().room).toEqual(room);
    expect((await call("project_get")).room).toEqual(room);
    expect((await call("fdtd_preview",{band_id:B.appState.bands[0].id})).grid.seconds).toBe(.64);
    await restoreState(before,null);expect(raw().room).toBeUndefined();
  }finally{dispose();host.remove();S.resetStudio()}
});

const recordings=(values:number[][])=>values.map((magnitude,i)=>({
  role:i?"stored":"primary",uuid:"trace"+i,info:{uuid:"trace"+i,title:"A"+i},
  ir:{available:true,timingReference:"Acoustic"},
  measurement:{name:"A"+i,freq,magnitude,sample_rate:48000,metadata:{}}
} as any));
it("keeps native peaks, thresholds and one-to-one matches beyond the top eight",()=>{
  const m=freq.map(f=>f===50?1.8:f===52?1.4:0);
  expect(comparison(freq,data.a,m,{threshold:3}).points).toHaveLength(0);
  const result=comparison(freq,data.a,m);
  expect(result.points.filter(x=>x.model_hz)).toHaveLength(1);
  const model=freq.map(f=>f%10===0&&f>25?9-f/40:0);
  const c=comparison(freq,model,peak(160));
  expect(c.model_count).toBeGreaterThan(8);
  expect(c.features.some(x=>x.hz===160)).toBe(false);
  expect(c.points[0].model_hz).toBe(160);
  const b=B.createBand(1);b.rew=recordings([m]);
  b.rew[0].measurement.freq=freq.map(x=>x+.18);
  const t=traces(b)[0];
  expect(comparison(freq,model,resample(t,freq),{trace:t}).points[0].hz).toBeCloseTo(50.18);
  expect(comparison([20,21,22,58,59,60],[0,3,0,0,3,0],[0,3,0,0,3,0]).overlap).toBe(false);
});
it("distinguishes stationary repeats, level offsets, noise, missing coverage and position changes",async()=>{
  const b=B.createBand(1);
  b.rew=recordings([data.a,data.a.map(x=>x+3),peak(54),data.b]);
  const run=(id:string)=>previewRoom({...room,source:[1,0,1]},b,"trace0","trace3",1,id);
  const r=await run("trace1");
  expect(r.a.repeat_offset_db).toBeCloseTo(3);
  expect(r.a.points[0]).toMatchObject({hz:50,status:"repeated",model_hz:50,repeat_hz:50,local_threshold_db:1});
  expect(r.reflections_a.some(x=>x.face===2)).toBe(false);
  expect(r.delta!.median_abs_error_db).toBeCloseTo(0);
  expect((await run("trace2")).a.points[0].status).toBe("unstable");
  b.rew[1].measurement.magnitude=[...data.a];
  await expect(run("trace1")).rejects.toThrow();
  b.rew[1].measurement.magnitude=data.a.map(v=>v+.2);
  b.rew[1].low=65;
  expect((await run("trace1")).a.points[0].status).toBe("insufficient");
  await expect(run("trace3")).rejects.toThrow();
  b.rew[0].distance_cm=100;b.rew[1].distance_cm=30;
  await expect(run("trace1")).rejects.toThrow();
  b.rew[1].distance_cm=100;b.rew[0].info.studioCapture={route:"hqp"} as any;
  b.rew[1].info.studioCapture={route:"direct"} as any;
  await expect(run("trace1")).rejects.toThrow();
  await expect(previewRoom(room,b,"trace0",undefined,.8)).rejects.toThrow();
});
it("keeps band-specific coordinates and measurement links through MCP, undo and project reload",async()=>{
  const band_id=B.appState.bands[0].id;
  const a=recordings([data.a,data.a.map(v=>v+.1),data.b]);
  B.setBandRew(band_id,a,true);
  const linked=withAssignment(room,undefined,band_id,"trace0","trace2","trace1",.5);
  const second=withAssignment({...room,source:[2,0,1]},linked,"m",undefined,undefined,undefined,3);
  expect(assignedRoom(second,band_id).room.source).toEqual(room.source);
  expect(assignedRoom(second,"m").room.source).toEqual([2,0,1]);
  expect(B.applyRoom(linked,B.geometryStamp())).toBe(true);
  const p=raw();expect(p.version).toBe(9);
  undo();expect(raw().room).toBeUndefined();redo();expect(raw().room).toEqual(p.room);
  await restoreState(p,null);
  expect(raw().room).toEqual(p.room);
  const c=await call("fdtd_preview",{band_id});
  expect(c).toMatchObject({threshold_db:.5,trace_a:"trace0",repeat_a:"trace1",trace_b:"trace2"});
  expect(c.a.points[0].status).toBe("repeated");
  expect((await call("fdtd_preview",{band_id,threshold_db:3})).threshold_db).toBe(3);
  expect(raw().room).toEqual(p.room);
  B.setBandRew(band_id,B.appState.bands[0].rew!.slice(0,2),false);
  expect(raw().room.links[0].repeat).toBe("trace1");expect(raw().room.links[0].b).toBeUndefined();
  B.setBandRew(band_id,recordings([data.a,data.b]),true);
  expect(raw().room.links[0].a).toBeUndefined();
  expect((await call("fdtd_preview",{band_id})).trace_a).toBeNull();
});
it("flags mixed file and acoustic timing references",()=>{
  const b=B.createBand(1),c=B.createBand(2);
  b.rew=recordings([data.a]);
  c.measurement={metadata:{timing_reference:"Loopback"}} as any;
  expect(timingWarnings([b,c]).join(" ")).toMatch(/Acoustic.*Loopback/);
});
