import {resetPlayer,selectPlayer} from "../lib/player-link";
import {setProjectDir,setProjectName} from "../lib/project-io";
// @vitest-environment jsdom
import {beforeEach,expect,it,vi} from "vitest";
import {render} from "solid-js/web";
import {invoke} from "@tauri-apps/api/core";
import {ask} from "@tauri-apps/plugin-dialog";
import {execute} from "./checked-execute";
import {openMcp} from "./bridge";
import {setAccess,revision} from "./model";
import {applyRew,prepareRew,rewReferences,timingWarnings,type RewChoice,type RewTrace} from "../lib/rew";
import RewDialog from "../components/RewDialog";
import {buildProjectData,setCurrentProjectPath,restoreState} from "../lib/project-io";
import {captureOptimizedTarget,peqChanges} from "../stores/peq-optimize";
import * as B from "../stores/bands";
import {undo,redo,clearHistory,canUndo} from "../stores/history";
vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn()}));
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:vi.fn(),open:vi.fn(),save:vi.fn()}));
vi.mock("../lib/toast",()=>({showToast:vi.fn()}));
const src=(n:number)=>"10000000-0000-0000-0000-00000000000"+n;
const main:RewChoice={uuid:src(1),role:"primary"};
const aux:RewChoice={uuid:src(2),role:"support",low:220,high:1800,distance_cm:30};
const stored:RewChoice={uuid:src(3),role:"stored"};
function fixture(uuid:string):RewTrace{
  const n=Number(uuid.at(-1));
  return {uuid,role:"stored",info:{uuid,title:"Trace "+n,timeOfIRPeakSeconds:.001*n,cumulativeIRShiftSeconds:.0003},
    ir:{available:true,startTime:-.015,timingReference:n===2?"No timing reference":"Acoustic",sampleRate:48000},
    measurement:{name:"Trace "+n,sample_rate:48000,source_path:null,freq:[25,50,100,200,400,800,1600,3200],
      phase:[1,2,3,4,5,-179,179,8].map(p=>p+n),magnitude:[80,80,83,82,83,84,82,80].map(v=>v+n),
      metadata:{date:null,notes:null,mic:null,smoothing:null}}};
}
const call=(name:string,args:Record<string,unknown>={})=>execute({name,args,client:"test",ticket:1,deadline:Date.now()+20000});
let a:string,b:string;
const assignment=()=>[{band_id:a,traces:[main,aux,stored]},{band_id:b,traces:[{...aux,role:"primary" as const}]}];
beforeEach(()=>{
  clearSeries();resetPlayer();setProjectName(null);
  vi.resetAllMocks();
  vi.mocked(invoke).mockImplementation(async (cmd,args:any)=>{
    if(cmd==="rew_trace"){
      if(args.uuid===src(9))throw Error("Gone");
      return fixture(args.uuid);
    }
    if(cmd==="rew_list")return {version:"5.40",port:4735,measurements:[1,2,3].map(n=>fixture(src(n)).info)};
    if(cmd==="mcp_pending")return true;
  });
  vi.mocked(ask).mockResolvedValue(true);
  setAccess("read");setCurrentProjectPath("/tmp/demo.pfproj");
  B.resetAppState({bands:[B.createBand(1),B.createBand(2)],activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:3});
  [a,b]=B.appState.bands.map(x=>x.id);
  B.setAlignmentDelay(a,.0019);
  B.setBandMeasurement(a,fixture(src(4)).measurement);
  B.setBandMeasurementFile(a,"inbox/original.txt");
  clearHistory();B.setIsDirty(false);
});
it("stages multiple bands in read mode, checks revision, prompts once and supports raw paging",async()=>{
  expect((await call("rew_list")).measurements).toHaveLength(3);
  const before=revision();
  const r=await call("rew_preview",{assignments:assignment()});
  expect(r.timing_warnings.length).toBeGreaterThan(0);
  expect(revision()).toBe(before);
  expect(vi.mocked(invoke).mock.calls.filter(x=>x[0]==="rew_trace")).toHaveLength(3);
  const params={preview_id:r.preview_id,revision:before};
  await expect(call("preview_apply",params)).rejects.toThrow(/read-only/);
  setAccess("edit");
  await expect(call("preview_apply",{...params,revision:"old"})).rejects.toThrow(/Stale/);
  await call("preview_apply",params);
  expect(ask).toHaveBeenCalledOnce();
  const p=await call("project_get");
  expect(p.bands[0].rew).toHaveLength(3);
  expect(p.bands[1].rew[0].reference_unknown).toBe(true);
  expect(p.bands[0].delay_ms).toBe(1.9);
  expect(p.bands[0].measurement.delay_removed).toBe(false);
  expect(p.timing_warnings.length).toBeGreaterThan(0);
  const m=await call("measurement_read",{band_id:a,rew_uuid:stored.uuid,offset:4,limit:2});
  expect(m.phase_deg).toEqual(fixture(src(3)).measurement.phase!.slice(4,6));
  await expect(call("preview_apply",params)).rejects.toThrow(/Stale/);
  undo();expect(canUndo()).toBe(false);expect(B.appState.bands[0].measurementFile).toBe("inbox/original.txt");
  expect(B.appState.bands[1].measurement).toBeNull();
  redo();expect(B.appState.bands[0].rew).toHaveLength(3);
  expect(B.appState.bands[1].measurement?.phase).toEqual(fixture(src(2)).measurement.phase);
});
it("never writes a partial, stale, rejected or duplicate assignment",async()=>{
  const assignments=assignment();
  await expect(call("rew_preview",{assignments:[...assignments,{band_id:b,traces:[]}]})).rejects.toThrow();
  await expect(prepareRew([{band_id:a,traces:[main,main]}])).rejects.toThrow();
  await expect(prepareRew([{band_id:a,traces:[main]},{band_id:b,traces:[{...main,uuid:src(9)}]}])).rejects.toThrow(/Gone/);
  const p=await prepareRew(assignments);
  const stage=await call("rew_preview",{assignments});
  setAccess("edit");vi.mocked(ask).mockResolvedValue(false);
  await expect(call("preview_apply",{preview_id:stage.preview_id,revision:revision()})).rejects.toThrow(/declined/);
  expect(B.isDirty()).toBe(false);expect(canUndo()).toBe(false);
  B.setAlignmentDelay(b,.003);expect(applyRew(p)).toBe(false);
  expect(B.appState.bands[0].rew).toBeUndefined();
  await expect(call("rew_list",{host:"other"})).rejects.toThrow();
});
it("round trips raw phase, explicit flight-time correction and offline primary switching",async()=>{
  expect(applyRew(await prepareRew(assignment()))).toBe(true);
  const orig=fixture(src(1)).measurement.phase;
  const x=B.appState.bands[0];
  expect(x.measurement?.phase).toEqual(orig);
  expect(rewReferences(x).map(r=>[r.distance_cm,r.low,r.high])).toEqual([[30,220,1800]]);
  expect(timingWarnings(B.appState.bands)).not.toHaveLength(0);
  B.setBandPeqBands(a,[{freq_hz:200,gain_db:2,q:1,enabled:true,filter_type:"Peaking"}]);
  B.setBandPeqOptimizedTarget(a,captureOptimizedTarget(x));
  expect(peqChanges(x)).toHaveLength(0);
  const raw=JSON.parse(JSON.stringify(buildProjectData()));
  expect(raw.version).toBe(4);expect(raw.bands[0].measurement).toBeNull();
  vi.mocked(invoke).mockClear();
  await restoreState(raw,null);
  expect(B.appState.bands[0].measurement?.phase).toEqual(orig);
  B.markBandDelayRemoved(a,orig!.map(()=>0));
  const adjusted=JSON.parse(JSON.stringify(buildProjectData()));
  expect(adjusted.bands[0].rew[0].measurement.phase).toEqual(orig);
  await restoreState(adjusted,null);
  expect(B.appState.bands[0].measurement?.phase).toEqual(orig!.map(()=>0));
  B.restoreBandDelay(a);expect(B.appState.bands[0].measurement?.phase).toEqual(orig);
  expect(applyRew(await prepareRew([{band_id:a,traces:[main,{...aux,role:"stored"}]}]))).toBe(true);
  expect(peqChanges(B.appState.bands[0])[0].field).toBe("measurement");
  expect(applyRew(await prepareRew([{band_id:a,traces:[{...aux,role:"primary"},{...main,role:"support"}]}]))).toBe(true);
  expect(B.appState.bands[0].measurement?.phase).toEqual(fixture(src(2)).measurement.phase);
  expect(vi.mocked(invoke).mock.calls.some(c=>c[0]==="rew_trace")).toBe(false);
});
it("can keep a file primary, and can refresh a stored UUID without a change of the host delay",async()=>{
  const traces=[{...main,role:"support" as const}];
  expect(applyRew(await prepareRew([{band_id:a,traces}]))).toBe(true);
  expect(B.appState.bands[0].measurementFile).toBe("inbox/original.txt");
  expect(rewReferences(B.appState.bands[0])[0].kind).toBe("repeat");
  expect(applyRew(await prepareRew([{band_id:a,traces:[{...main,refresh:true}]}]))).toBe(true);
  expect(B.appState.bands[0].alignmentDelay).toBe(.0019);
  expect(vi.mocked(invoke).mock.calls.filter(c=>c[0]==="rew_trace")).toHaveLength(2);
});
it("warns about mixed flight time compensation, preserves phase and can undo a cleared REW set",async()=>{
  B.markBandDelayRemoved(a,Array(8).fill(0));
  const plan=await prepareRew([{band_id:b,traces:[main,aux,stored]}]);
  expect(plan.warnings.length).toBe(3);
  expect(applyRew(plan)).toBe(true);
  const {historyGroup,separateHistoryEdits}=await import("../stores/history");
  separateHistoryEdits();
  historyGroup("REW measurements",()=>B.clearBandMeasurement(b));
  expect(B.appState.bands[1].rew).toBeUndefined();
  undo();
  expect(B.appState.bands[1].rew).toHaveLength(3);
  expect(B.appState.bands[1].measurement?.phase).toEqual(fixture(main.uuid).measurement.phase);
  expect(B.appState.bands[0].settings?.delay_removed).toBe(true);
});
it("dialog previews two traces before a single explicit apply",async()=>{
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><RewDialog bandId={a}/>,host);
  try{
    await vi.waitFor(()=>expect(host.querySelectorAll("select")).toHaveLength(3));
    const select=(i:number,role:string)=>{
      const e=host.querySelectorAll("select")[i];e.value=role;e.dispatchEvent(new Event("change",{bubbles:true}));
    };
    select(0,"primary");select(1,"support");
    const action=()=>host.querySelector<HTMLButtonElement>(".dlg-btn-primary")!;
    action().click();
    await vi.waitFor(()=>expect(host.querySelectorAll("select")).toHaveLength(0));
    expect(host.textContent).toContain("0.3000 ms");
    expect(B.isDirty()).toBe(false);
    action().click();expect(B.appState.bands[0].rew?.map(x=>x.role)).toEqual(["primary","support"]);
  }finally{dispose();host.remove()}
});

import {Show} from "solid-js";
import {rewBand,openRew,captureRequest} from "../stores/studio";
import {addedMeasurement,attachCapture,blockers,type CaptureConfig} from "../lib/rew-capture";
const direct:CaptureConfig={
  version:"5.40",playback:"From REW",reference:"Acoustic",offset:.000032,rate:48000,driver:"Java",
  audio:{ready:true,enabled:true},input:"Mic",mic:1,output:"DAC",channel:"R",refOut:"L",refIn:2,wav:null,player:null,
  level:{value:-35,unit:"dBFS"},sweep:{startFrequency:350,endFrequency:8000,length:"256k"},
  protection:{clippingAbort:true,splLimitAbort:false,dBSPLLimit:100},single:true,commands:true,blocking:false,delay:0
};
const external:CaptureConfig={...direct,playback:"From file",wav:"/private/sweep.wav",player:{matched:true,tracks:"1",volume:"-21"}};
it("validates both transports separately from the trigger mode",()=>{
  for(const mode of ["manual","auto"] as const){
    expect(blockers(direct,"direct",mode)).toHaveLength(0);
    expect(blockers({...direct,reference:"Loopback"},"direct",mode)).toHaveLength(0);
    expect(blockers(direct,"hqp",mode).length).toBeGreaterThan(0);
    expect(blockers(external,"hqp",mode)).toHaveLength(0);
    expect(blockers(external,"direct",mode).length).toBeGreaterThan(0);
    expect(blockers({...external,reference:"Loopback"},"hqp",mode).length).toBeGreaterThan(0);
  }
  expect(blockers({...external,player:null},"hqp","manual")).toHaveLength(0);
  expect(blockers({...external,player:null},"hqp","auto")).toHaveLength(1);
  expect(blockers({...direct,channel:"L+R"},"direct","auto")).toHaveLength(1);
  expect(blockers({...direct,channel:"L+R"},"direct","auto",true)).toHaveLength(0);
  expect(blockers({...direct,reference:"None"},"direct","auto")).toHaveLength(1);
});
it("only accepts one new UUID and does not invent an IR time reference",()=>{
  const list=(...n:number[])=>({port:4735,version:"v",measurements:n.map(i=>fixture(src(i)).info)});
  expect(addedMeasurement([src(1)],list(1))).toBeUndefined();
  expect(addedMeasurement([src(1)],list(2,1))).toBe(src(2));
  expect(()=>addedMeasurement([src(1)],list(2,3,1))).toThrow();
  expect(()=>addedMeasurement([src(1)],list(2))).toThrow();
  const t=attachCapture(fixture(src(2)),direct,"direct","manual");
  expect(t.ir.timingReference).toBe("No timing reference");
});
it("warns if primary traces from HQPlayer and direct REW both say Acoustic",async()=>{
  const cache=new Map([[main.uuid,attachCapture(fixture(main.uuid),direct,"direct","auto")],
    [stored.uuid,attachCapture(fixture(stored.uuid),external,"hqp","manual")]]);
  const plan=await prepareRew([{band_id:a,traces:[main]},{band_id:b,traces:[{...stored,role:"primary"}]}],4735,cache);
  expect(plan.warnings.join()).toMatch(/тракт|routes/);
  expect(applyRew(plan)).toBe(true);
  const saved=JSON.parse(JSON.stringify(buildProjectData()));restoreState(saved,null);
  expect(B.appState.bands[0].rew![0].info.studioCapture?.refChannel).toBe("L");
  expect(B.appState.bands[1].rew![0].info.studioCapture?.stimulus).toBe("sweep.wav");
  expect(timingWarnings(B.appState.bands).join()).toMatch(/тракт|routes/);
  expect(invoke).not.toHaveBeenCalledWith("rew_trace",expect.anything());
});
it("MCP may prepare a measurement but cannot start audio or bypass local edit access",async()=>{
  vi.mocked(invoke).mockImplementation(async cmd=>cmd==="mcp_pending"?true:external);
  const read=await call("rew_capture_check",{route:"hqp",mode:"auto"});
  expect(read.settings.wav).toBe("sweep.wav");
  expect(read.player_target).toBe("external");
  expect(read.blockers.length).toBeGreaterThan(0);
  expect(invoke).toHaveBeenCalledWith("rew_capture_check",expect.objectContaining({automatic:false,localPlayer:false}));
  const args={revision:revision(),route:"direct",mode:"manual",band_id:a,distance_cm:30,role:"support"};
  await expect(call("rew_capture_open",args)).rejects.toThrow();
  setAccess("edit");args.revision=revision();
  await expect(call("rew_capture_open",{...args,start:true})).rejects.toThrow();
  try{
    await expect(call("rew_capture_open",{...args,sum:true,mode:"auto"})).rejects.toThrow();
    const result=await call("rew_capture_open",{...args,sum:true});
    expect(captureRequest()?.sum).toBe(true);
    expect(result.started).toBe(false);
    expect(captureRequest()).toMatchObject({route:"direct",mode:"manual",distance_cm:30});
    expect(invoke).not.toHaveBeenCalledWith("rew_capture_start",expect.anything());
  }finally{openRew(null)}
});
it.each([["direct","manual",false],["direct","auto",false],["hqp","manual",false],["hqp","auto",false],["hqp","manual",true]] as const)(
  "runs %s / %s (clear distance %s) with mock audio, stages the fresh trace and waits for apply",async(route,mode,forget=false)=>{
    let calls=0;
    const automaticPlayer=route==="hqp"&&mode==="auto";
    if(route==="hqp"){
      if(automaticPlayer)selectPlayer("local");
      setProjectName("fixture");B.setExportSampleRate(48000);
      B.applyRouting({outputs:4,side:"R",sweep:"R",reference:1,reference_hp:100,reference_slope:24,gain:-20,
        rows:[a,b].map((id,i)=>({id,label:"band"+i,left:[1+i*2],right:[2+i*2],hp:300,slope:24}))},B.geometryStamp());
    }
    if(forget)B.applyGeometry({side:"R",in_wall:true,datum:{row:0,floor_mm:1200},
      mic:{x_mm:10,y_mm:-20,z_mm:800},drivers:[{band_id:a,x_mm:0,y_mm:0,z_mm:0,diameter_mm:32}]},B.geometryStamp());
    B.setIsDirty(false);
    const config=route==="direct"?direct:automaticPlayer?{...external,player:{...external.player!,matrix:"fixture · band1"}}:external;
    vi.mocked(invoke).mockImplementation(async (cmd,args:any)=>{
      if(cmd==="measurement_asset"||cmd==="inspect_sweep")return {name:"sweep.wav",sha:"a".repeat(64),rate:48000,sweep:"R"};
      if(cmd==="rew_capture_check")return config;
      if(cmd==="rew_list")return {version:"v",port:4735,measurements:++calls===1||(calls===2&&route==="hqp"&&mode==="auto")?[]:[fixture(main.uuid).info]};
      if(cmd==="rew_capture_start")return 74;
      if(cmd==="rew_capture_ready")return true;
      if(cmd==="rew_trace")return fixture(args.uuid);
    });
    openRew(b,{route,mode,distance_cm:100});
    const host=document.createElement("div");document.body.append(host);
    const dispose=render(()=><RewDialog bandId={b}/>,host);
    const action=()=>host.querySelector<HTMLButtonElement>(".dlg-btn-primary")!;
    try{
      await vi.waitFor(()=>expect(host.querySelector(".capture-check")).toBeTruthy());
      expect(action().disabled).toBe(true);
      expect(host.textContent).toContain("0.032 ms");
      if(forget){
        const cm=host.querySelector<HTMLInputElement>('input[placeholder="—"][type="number"]')!;
        expect(cm.value).toBe("100");cm.value="";cm.dispatchEvent(new Event("input",{bubbles:true}));
      }
      host.querySelector<HTMLInputElement>(".capture-check input")!.click();
      action().click();
      await vi.waitFor(()=>expect(host.querySelector(".capture-result")?.textContent).toContain("Trace 1"),{timeout:3200});
      const events=vi.mocked(invoke).mock.calls.map(c=>c[0]);
      expect(events.includes("rew_capture_start")).toBe(mode==="auto");
      expect(events.includes("rew_capture_ready")).toBe(route==="hqp"&&mode==="auto");
      expect(events.includes("rew_capture_finish")).toBe(mode==="auto");
      action().click();
      await vi.waitFor(()=>expect(action().disabled).toBe(false));
      action().click();
      await vi.waitFor(()=>expect(host.textContent).toMatch(/Применить к проекту|Apply to project/));
      expect(B.appState.bands[1].measurement).toBeFalsy();
      action().click();
      expect(B.appState.bands[1].rew![0].distance_cm).toBe(forget?null:100);
      if(forget)expect(B.appState.bands[1].rew![0].info.studioCapture?.mic_mm).toBeUndefined();
      expect(B.appState.bands[1].rew![0].info.studioCapture).toMatchObject({route,mode});
      expect(vi.mocked(invoke).mock.calls.filter(c=>c[0]==="rew_trace")).toHaveLength(1);
    }finally{dispose();host.remove();openRew(null)}
  });

import {inspectMac,setSshHost} from "../lib/player-link";
import {loadSweep} from "../lib/measurement-sweep";
import {rememberPackage} from "../lib/measurement-package";
import {grant,register,allowExtra} from "./clients";
import {clearSeries,series,stopSeries} from "../lib/measurement-series";
it.each(["points","normal","cancelBeforeProfile","revokeAtProfile","cancelAtFinish","cancelAtVerify","revokeAtVerify","stopNoAck","resume"] as const)("remote series real dispatch and simulated transport: %s",async scenario=>{
  const peer="fake-review";
  let loaded:ReturnType<typeof buildProjectData>|undefined;
  const invokeBridge=(name:string,args:Record<string,unknown>={})=>execute({peer,name,args,client:"test",ticket:1,deadline:Date.now()+20000});
  setAccess("edit");register(peer,"test");grant(peer,"operator");allowExtra(peer,"signal",true);
  async function reopenSaved(){
    const snapshot=loaded!;
    expect(snapshot).toBeDefined();
    if((globalThis as any).process.env.PF_TEST_DISK){
      const disk=await (await import("./disk-fixture.mjs")).diskFixture();
      try{
        await disk.call("create_project_folder",{parentDir:disk.root,projectName:"test"});
        const file=disk.root+"/test/test.pfproj";
        await disk.call("save_project",{path:file,project:snapshot});
        loaded=await disk.call("load_project",{path:file});
      }finally{await disk.close()}
    }
    await restoreState(loaded!,null);
  }
  const path="/tmp/demo.pfproj",sha="a".repeat(64),token="fake";
  const ids=[a,b],names=["MUTE","R-01","R-02"];
  let profile=0,started=0,interrupt=false;
  let currentSide:"L"|"R"="R";
  const sequence:string[]=[];
  const trace=(i:number)=>({...fixture(src(i*2+1)),info:{...fixture(src(i*2+1)).info,title:"Dec 21"}});
  const receipt={token,folder:"/Users/test/cloud/pkg",names,hashes:{},outputs:4,channels:[[2],[4]],opposite:[[1],[3]],defaults:[0,1,0,1],reference:1,gain:-20,sweep:1,sweepSha:sha};
  vi.mocked(invoke).mockImplementation(async (cmd,args:any)=>{
    if(cmd==="mcp_pending")return true;
    if(cmd==="load_project"&&loaded)return loaded;
    if(cmd==="save_project"){loaded=JSON.parse(JSON.stringify(args.project));return}
    if(cmd==="add_recent_project"||cmd==="ensure_dir")return;
    if(cmd==="measurement_asset"&&args.kind==="source")return {xml:'<hqplayer><engine channels="4"><matrix name="test" enabled="1">'+
      [0,1,2,3].map(i=>`<pipeline channel="${i}" source="${i%2}" mixdown="${i}" process="A.wav"/>`).join("")+'</matrix></engine></hqplayer>'};
    if(cmd==="hqp_package"){
      expect(args.data.routing.side).toBe("L");
      return {receipt:{...receipt,channels:[[1],[3]],opposite:[[2],[4]],reference:2,sweep:0}};
    }
    if(cmd==="measurement_asset"||cmd==="inspect_sweep")return {name:"sweep.wav",sha,rate:48000,sweep:currentSide};
    if(cmd==="rew_capture_check")return structuredClone(external);
    if(cmd==="rew_list")return {version:"v",port:4735,measurements:Array.from({length:started},(_,i)=>trace(i).info)};
    if(cmd==="rew_capture_start"){expect(args.localPlayer).toBe(false);expect(args.proof.remote_profile).toBe(names[profile]);sequence.push("arm");return 74}
    if(cmd==="rew_capture_ready")return true;
    if(cmd==="rew_capture_commit"){expect(args.play).toBe(false);sequence.push("SPL");return}
    if(cmd==="rew_capture_finish"){if(scenario==="cancelAtFinish"||scenario==="stopNoAck")stopSeries();return}
    if(cmd==="rew_trace")return trace(started-1);
    if(cmd==="hqp_agent"){
      const q=args.request;
      if(q?.sweepHash&&!q.action&&scenario==="cancelBeforeProfile"&&!interrupt){interrupt=true;stopSeries()}
      if(q?.sweepHash&&!q.action&&scenario==="resume"&&started===1&&!interrupt){interrupt=true;stopSeries()}
      if(q?.select===1&&scenario==="revokeAtProfile")allowExtra(peer,"signal",false);
      if(q&&q.select==null&&!q.sweepHash&&!q.action&&started&&!interrupt&&(scenario==="cancelAtVerify"||scenario==="revokeAtVerify")){
        interrupt=true;
        if(scenario==="cancelAtVerify")stopSeries();
        else allowExtra(peer,"signal",false);
        throw Error("No profile readback");
      }
      if(q?.action==="stop"){sequence.push("stop");if(scenario==="stopNoAck")throw Error("Stop confirmation lost");return {token,report:{transport:"stopped"}}}
      if(q?.select!=null){profile=q.select;sequence.push(names[profile])}
      if(q?.action==="sweep"){started++;sequence.push("play")}
      return {name:"player",token,user:"test",report:{schema:1,home:"/Users/test",build:"b173",synced:true,loaded:true,
        transport:q?.action==="sweep"?"playAcknowledged":undefined,
        verified:true,active:names[profile],folder:receipt.folder,sweepHash:sha,playlist:[{index:1,name:"w",rateHz:48000}],
        State:{state:"0",volume:"-37",matrix_profile:names[profile]},MatrixGetProfile:{value:names[profile]},Status:{state:"0",volume:"-37"}}};
    }
    throw Error("Unexpected command "+cmd);
  });
  setProjectName("fixture");B.setExportSampleRate(48000);
  const routing={outputs:4,side:"R" as const,sweep:"R" as const,reference:1,reference_hp:300,reference_slope:24,gain:-20,
    rows:ids.map((id,i)=>({id,label:"band"+i,left:[1+i*2],right:[2+i*2],hp:300,slope:24}))};
  const cm=scenario==="normal"||scenario==="points"?100:80;
  const originalMic={x_mm:10,y_mm:-20,z_mm:800};
  if(scenario==="normal")B.applyGeometry({side:"R",in_wall:true,datum:{row:0,floor_mm:1200},mic:originalMic,
    drivers:[{band_id:a,x_mm:0,y_mm:0,z_mm:0,diameter_mm:32}]},B.geometryStamp());
  B.applyRouting(routing,B.geometryStamp());B.setIsDirty(false);
  selectPlayer("remote");setSshHost("mini");await loadSweep(path);await inspectMac();
  rememberPackage(path,routing,48000,receipt);
  openRew(a,{route:"hqp",mode:"auto",distance_cm:cm});
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><Show when={rewBand()} keyed>{id=><RewDialog bandId={id}/>}</Show>,host);
  try{
    await vi.waitFor(async()=>expect((await invokeBridge("rew_selection_get")).capture.busy).toBe(false));
    if(scenario==="points"){
      const points=[{side:"R",mic_mm:{x_mm:0,y_mm:0,z_mm:800}},{side:"L",mic_mm:{x_mm:20,y_mm:-10,z_mm:950}}];
      await invokeBridge("rew_series_start",{revision:revision(),band_ids:ids,master_db:-37,distance_cm:80,points});
      await vi.waitFor(()=>expect(series()?.state).toBe("paused"),{timeout:6000});
      const resume=()=>invokeBridge("rew_series_resume",{revision:revision(),remaining:ids,completed_uuids:[src(1),src(3)]});
      await vi.waitFor(async()=>expect((await invokeBridge("rew_series_get")).resumable).toBe(true));
      await expect(resume()).rejects.toThrow(/side/);
      expect(started).toBe(2);expect(profile).toBe(0);
      const write=(name:string,args={})=>invokeBridge(name,{revision:revision(),...args});
      setProjectDir("/tmp");
      await write("rew_capture_back");
      await expect(invokeBridge("rew_series_stop",{revision:"stale"})).rejects.toThrow();
      expect(series()?.state).toBe("paused");
      await write("rew_series_stop");
      expect(series()?.state).toBe("cancelled");
      expect(started).toBe(2);
      const review=await write("rew_selection_preview");
      await write("rew_selection_apply",{preview_id:review.preview_id});
      expect(rewBand()).toBeFalsy();
      await write("project_save");
      expect(loaded?.bands.map(b=>b.rew?.[0].uuid)).toEqual([src(1),src(3)]);
      currentSide="L";names[1]="L-01";names[2]="L-02";
      const left={...routing,side:currentSide,sweep:currentSide,reference:2,
        rows:routing.rows.map(row=>({...row,left:String(row.left),right:String(row.right)}))};
      await write("hqp_sweep_import",{sweep:"L"});
      await write("hqp_routing_apply",{routing:left});
      await write("project_save");
      await write("hqp_package_build");
      await write("hqp_package_check");
      await write("rew_capture_open",{band_id:a,route:"hqp",mode:"auto",distance_cm:80});
      await vi.waitFor(async()=>expect((await invokeBridge("rew_series_get")).resumable).toBe(true));
      await resume();
      await vi.waitFor(()=>expect(series()?.state).toBe("complete"),{timeout:6000});
      expect(series()?.completed.map(row=>row.uuid)).toEqual([src(1),src(3),src(5),src(7)]);
      expect(series()?.completed.map(row=>row.evidence?.side)).toEqual(["R","R","L","L"]);
      expect(profile).toBe(0);expect(started).toBe(4);
      const second=await write("rew_selection_preview");
      await write("rew_selection_apply",{preview_id:second.preview_id});
      expect(rewBand()).toBeFalsy();
      await write("project_save");
      await reopenSaved();
      const both=(await invokeBridge("rew_saved")).bands;
      for(let i=0;i<ids.length;i++){
        const rows=both[i].traces;
        expect(rows).toHaveLength(2);
        for(let j=0;j<2;j++){
          const row=rows.find((r:any)=>r.uuid===src(1+2*i+4*j));
          expect(row.distance_cm).toBe(j?95:80);
          expect(row.info.studioCapture).toMatchObject(points[j]);
        }
      }
      return;
    }
    await invokeBridge("rew_series_start",{revision:revision(),band_ids:ids,master_db:-37,distance_cm:cm});
    await vi.waitFor(()=>expect(["failed","complete","cancelled"]).toContain(series()?.state),{timeout:6500});
    if(scenario==="resume"){
      const status=await invokeBridge("rew_series_get");
      expect(status.remaining).toEqual([b]);expect(status.resumable).toBe(true);
      await expect(invokeBridge("rew_series_resume",{revision:revision(),remaining:ids})).rejects.toThrow("remaining");
      await invokeBridge("rew_series_resume",{revision:revision(),remaining:[b]});
      await vi.waitFor(()=>expect(series()?.state).toBe("complete"),{timeout:6000});
    }else if(scenario!=="normal"){
      expect(series()?.completed).toEqual([]);
      if(scenario==="cancelAtVerify"||scenario==="revokeAtVerify"){
        expect(sequence).toEqual(["R-01","arm","SPL","play","stop"]);
        expect(series()?.error).toContain("MUTE");
        return;
      }
      if(scenario==="stopNoAck")expect(series()?.error).toContain("Stop confirmation lost");
      expect(sequence).toEqual(scenario==="cancelBeforeProfile"?[]:scenario==="revokeAtProfile"?["R-01","MUTE"]:["R-01","arm","SPL","play","stop","MUTE"]);
      expect(profile).toBe(0);
      return;
    }
    expect(series()?.error).toBeUndefined();
    expect(sequence).toEqual(["R-01","arm","SPL","play","MUTE","R-02","arm","SPL","play","MUTE"]);
    expect(series()?.completed.map(x=>x.uuid)).toEqual([src(1),src(3)]);
    expect(series()?.completed[0].evidence?.stimulus_sha256).toBe(sha);
    const selected=(await invokeBridge("rew_selection_get")).selection;
    expect(selected.captured.map((x:any)=>x.info.title)).toEqual(["Dec 21","Dec 21"]);
    expect(selected.captured[1].info.studioCapture.stimulus_sha256).toBe(sha);
    const slice=await invokeBridge("rew_trace_read",{source:"selection",uuid:src(3),offset:1,length:3});
    expect(slice.hz).toEqual([50,100,200]);
    expect(slice.next).toBe(4);
    const first=await invokeBridge("rew_selection_preview",{revision:revision()});
    const latest=await invokeBridge("rew_selection_preview",{revision:revision()});
    expect(first.preview_id).not.toEqual(latest.preview_id);
    await expect(invokeBridge("rew_selection_apply",{revision:revision(),preview_id:first.preview_id})).rejects.toThrow("preview_id");
    await expect(invokeBridge("rew_selection_apply",{revision:revision()})).rejects.toThrow("preview_id");
    const other="other-peer";
    register(other,"test");grant(other,"engineer");
    await expect(execute({peer:other,name:"rew_selection_apply",client:"test",args:{revision:revision()},ticket:2,deadline:Date.now()+20000})).rejects.toThrow("Review REW selection first");
    expect((await invokeBridge("rew_selection_get")).selection.preview.length).toBe(2);
    await invokeBridge("rew_selection_apply",{revision:revision(),preview_id:latest.preview_id});
    expect(B.appState.bands[1].rew?.[0].distance_cm).toBe(cm);
    const expected=scenario==="normal"?{...originalMic,z_mm:1000}:undefined;
    expect(selected.captured[0].info.studioCapture.mic_mm).toEqual(expected);
    expect(series()?.completed[0].evidence?.mic_mm).toEqual(expected);
    expect(rewBand()).toBeFalsy();
    setProjectDir("/tmp");
    await invokeBridge("project_save",{revision:revision()});
    await reopenSaved();
    const saved=(await invokeBridge("rew_saved")).bands[1].traces[0];
    expect(saved.distance_cm).toBe(cm);
    expect(saved.info.studioCapture.mic_mm).toEqual(expected);
    expect(B.appState.bands[1].rew?.[0].info.studioCapture?.mic_mm).toEqual(expected);
    if(expected)expect(B.appState.geometry?.mic).toEqual(originalMic);
    expect((await invokeBridge("rew_trace_read",{source:"project",band_id:b,uuid:src(3),offset:1,length:3})).degrees).toEqual(slice.degrees);
  }finally{dispose();host.remove();openRew(null);setProjectDir(null)}
},12000);


it("revoking a manual watch stops polling without starting playback",async()=>{
  const peer="watch-peer";
  setAccess("edit");register(peer,"test");grant(peer,"operator");
  const send=(name:string,args:Record<string,unknown>={})=>execute({peer,name,args,client:"test",ticket:1,deadline:Date.now()+30000});
  vi.mocked(invoke).mockImplementation(async cmd=>{
    if(cmd==="mcp_pending")return true;
    if(cmd==="rew_capture_check")return structuredClone(direct);
    if(cmd==="rew_list")return {version:"v",port:4735,measurements:[]};
    throw Error("No hardware");
  });
  openRew(a,{route:"direct",mode:"manual",sum:true});
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><RewDialog bandId={a}/>,host);
  try{
    await vi.waitFor(async()=>expect((await send("rew_selection_get")).capture.busy).toBe(false));
    await send("rew_capture_confirm",{revision:revision(),band_id:a});
    await send("rew_watch",{revision:revision(),band_id:a});
    openMcp(true);
    try{await send("rew_watch_stop",{revision:revision()})}finally{openMcp(false)}
    expect((await send("rew_selection_get")).capture.active).toBe(false);
    await send("rew_capture_refresh",{revision:revision()});
    await send("rew_capture_confirm",{revision:revision(),band_id:a});
    await send("rew_watch",{revision:revision(),band_id:a});
    grant(peer,"observer");
    await vi.waitFor(async()=>expect((await send("rew_selection_get")).capture.active).toBe(false));
    expect(vi.mocked(invoke).mock.calls.some(x=>x[0]==="rew_capture_start")).toBe(false);
  }finally{dispose();host.remove();openRew(null)}
});
it("Direct points: verifies device, protection, reference, stale resume and retained UUIDs",async()=>{
  const peer="direct-points";
  setAccess("edit");register(peer,"test");grant(peer,"operator");allowExtra(peer,"signal",true);
  const send=(name:string,args:Record<string,unknown>={})=>execute({peer,name,args,client:"test",ticket:1,deadline:Date.now()+30000});
  const write=(name:string,args:Record<string,unknown>={})=>send(name,{revision:revision(),...args});
  B.setExportSampleRate(48000);B.setIsDirty(false);
  let n=0;
  const settings=structuredClone(direct);
  const trace=(id:string)=>({...fixture(id),ir:{...fixture(id).ir,timingReference:"Acoustic"}});
  vi.mocked(invoke).mockImplementation(async(cmd,args:any)=>{
    if(cmd==="mcp_pending")return true;
    if(cmd==="rew_capture_check")return structuredClone(settings);
    if(cmd==="rew_list")return {version:"v",port:4735,measurements:Array.from({length:n},(_,i)=>trace(src(i+1)).info)};
    if(cmd==="rew_trace")return trace(args.uuid);
    if(cmd==="rew_capture_start"){expect(args.expected).toEqual(settings);expect(args.external).toBe(false);return 24}
    if(cmd==="rew_capture_commit"){n++;return}
    if(cmd==="rew_capture_finish")return;
    throw Error("Unexpected "+cmd);
  });
  const points=["R","L"].map((side,i)=>({side,mic_mm:{x_mm:i*10,y_mm:0,z_mm:800+i*100},
    direct:{device:"DAC",reference:i?"R":"L",outputs:[{channel:side,hp_hz:300},{channel:side+"2",hp_hz:300}]}}));
  const opts={band_ids:[a,b],master_db:-35,distance_cm:80,points};
  openRew(a,{route:"direct",mode:"auto"});
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><RewDialog bandId={a}/>,host);
  try{
    await vi.waitFor(async()=>expect((await send("rew_selection_get")).capture.busy).toBe(false));
    await expect(write("rew_series_start",{...opts,master_db:-32})).rejects.toThrow();
    expect((await send("rew_selection_get")).capture.distance_cm).toBeNull();
    // A changed setting on the first live check must fail before any sweep.
    const initial=settings.channel;
    settings.channel="changed";
    await write("rew_series_start",opts);
    await vi.waitFor(()=>expect(series()?.state).toBe("failed"));
    expect(n).toBe(0);
    settings.channel=initial;
    await write("rew_capture_refresh");
    await write("rew_series_resume",{remaining:[a,b,a,b],completed_uuids:[]});
    for(let i=1;i<=3;i++){
      await vi.waitFor(async()=>expect((await send("rew_series_get")).resumable).toBe(true),{timeout:3000});
      const resume={remaining:[a,b,a,b].slice(i),completed_uuids:Array.from({length:i},(_,j)=>src(j+1))};
      await expect(write("rew_series_resume",{...resume,completed_uuids:[src(9)]})).rejects.toThrow();
      await expect(write("rew_series_resume",resume)).rejects.toThrow();
      expect(n).toBe(i);
      const p=points[Math.floor(i/2)];
      settings.channel=p.direct.outputs[i%2].channel;settings.refOut=p.direct.reference;
      await write("rew_capture_refresh");
      await write("rew_series_resume",resume);
    }
    await vi.waitFor(()=>expect(series()?.state).toBe("complete"),{timeout:3000});
    expect(n).toBe(4);
    const captured=(await send("rew_selection_get")).selection.captured;
    expect(captured.map((t:any)=>t.uuid)).toEqual([1,2,3,4].map(src));
    expect(captured.map((t:any)=>t.info.studioCapture.side)).toEqual(["R","R","L","L"]);
    expect(captured[3].info.studioCapture.mic_mm.z_mm).toBe(900);
  }finally{dispose();host.remove();openRew(null)}
},15000);
it.each(["expired","lostDuringPreparation","revokedDuringPoll","revokedDuringReady"] as const)("does not transmit after %s",async scenario=>{
  const peer="revoke-test";
  setAccess("edit");register(peer,"test");grant(peer,"operator");allowExtra(peer,"signal",true);
  const local=scenario.startsWith("revoked");
  const route=local?"hqp":"direct";
  if(local){
    selectPlayer("local");setProjectName("fixture");B.setExportSampleRate(48000);
    B.applyRouting({outputs:4,side:"R",sweep:"R",reference:1,reference_hp:100,reference_slope:24,gain:-20,
      rows:[a,b].map((id,i)=>({id,label:"band"+i,left:[1+i*2],right:[2+i*2],hp:300,slope:24}))},B.geometryStamp());
  }
  B.setIsDirty(false);
  const config=local?{...external,player:{...external.player!,matrix:"fixture · band1"}}:direct;
  let live=true,calls=0,ready=false;
  const commands:string[]=[];
  function revoke(){allowExtra(peer,"signal",false);allowExtra(peer,"signal",true)}
  vi.mocked(invoke).mockImplementation(async(cmd,args:any)=>{
    if(cmd==="mcp_pending")return live;
    if(cmd==="measurement_asset"||cmd==="inspect_sweep")return {name:"sweep.wav",sha:"a".repeat(64),rate:48000,sweep:"R"};
    if(cmd==="rew_capture_check")return config;
    if(cmd==="rew_list"){
      calls++;
      if(scenario==="expired")live=false;
      if(calls===2&&scenario==="revokedDuringPoll")revoke();
      return {version:"v",port:4735,measurements:[]};
    }
    if(cmd==="rew_capture_start"){if(scenario==="lostDuringPreparation")live=false;return 74}
    if(cmd==="rew_capture_commit"){commands.push(args.play?"play":"arm");return}
    if(cmd==="rew_capture_ready"){ready=true;revoke();return true}
    if(cmd==="rew_capture_finish")return;
    throw Error("Unexpected command "+cmd);
  });
  openRew(b,{route,mode:"auto",distance_cm:100});
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><RewDialog bandId={b}/>,host);
  try{
    await vi.waitFor(()=>expect(host.querySelector(".capture-check")).toBeTruthy());
    host.querySelector<HTMLInputElement>(".capture-check input")!.click();
    const run=execute({peer,name:"rew_capture_start",args:{revision:revision(),band_id:b},client:"test",ticket:1,deadline:Date.now()+20000});
    if(local){
      await run;
      await vi.waitFor(async()=>expect((await call("rew_selection_get")).capture.active).toBe(false),{timeout:2000});
      expect(ready).toBe(scenario==="revokedDuringReady");
    }else await expect(run).rejects.toThrow(/expired/);
    expect(commands).toEqual(local?["arm"]:[]);
  }finally{dispose();host.remove();openRew(null)}
});

it.each(["cleared","explicit","inherited"])("depth from the project: %s through selection, save and reopen",async variant=>{
  const disk=(globalThis as any).process.env.PF_TEST_DISK?await (await import("./disk-fixture.mjs")).diskFixture():undefined;
  const root=disk?.root??"/tmp/simulated";
  const peer="depth-"+variant,base=root+"/base";
  const send=(name:string,args:Record<string,unknown>={})=>execute({peer,name,args,client:"test",ticket:1,deadline:Date.now()+30000});
  const write=(name:string,args={})=>send(name,{revision:revision(),...args});
  let saved:any,recent="",available=false;
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><Show when={rewBand()} keyed>{id=><RewDialog bandId={id}/>}</Show>,host);
  try{
    setAccess("edit");register(peer,"test");grant(peer,"operator");
    setProjectDir(base);setProjectName("base");setCurrentProjectPath(base+"/base.pfproj");B.setIsDirty(false);
    vi.mocked(invoke).mockImplementation(async(cmd,args:any)=>{
      if(cmd==="mcp_pending")return true;
      if(cmd==="add_recent_project"){recent=args.path;return}
      if(cmd==="load_recent_projects")return [recent];
      if(cmd==="ensure_dir")return;
      if(cmd==="list_snapshots")return [];
      if(cmd==="rew_capture_check")return structuredClone(direct);
      if(cmd==="rew_list")return {version:"5.40",port:4735,measurements:available?[fixture(main.uuid).info]:[]};
      if(cmd==="rew_trace")return fixture(args.uuid);
      if(disk)return disk.call(cmd,args);
      if(cmd==="create_project_folder")return root+"/test/test.pfproj";
      if(cmd==="save_project"){saved=JSON.parse(JSON.stringify(args.project));return}
      if(cmd==="load_project")return structuredClone(saved);
      if(cmd==="check_path_exists")return true;
      throw Error("Unexpected "+cmd);
    });
    await write("project_create",{name:"test",band_count:3,route:"direct",labels:["LF","MF","HF"]});
    const band_id=(await send("project_get")).bands[0].id;
    const mic={x_mm:10,y_mm:-20,z_mm:800};
    const geometry={side:"R",in_wall:true,datum:{row:0,floor_mm:1200},mic,
      drivers:[{band_id,x_mm:0,y_mm:0,z_mm:0,diameter_mm:32}]};
    const g=await send("speaker_preview",{geometry});
    await write("preview_apply",{preview_id:g.preview_id});
    await write("project_save");
    const args={band_id,route:"direct",mode:"manual",...(variant==="cleared"?{clear_distance:true}:variant==="explicit"?{distance_cm:100}:{})};
    const cm=variant==="cleared"?null:variant==="explicit"?100:80;
    const invalid={...args,clear_distance:true,distance_cm:100};
    await expect(write("rew_capture_open",invalid)).rejects.toThrow();
    await write("rew_capture_open",args);
    const capture=async()=>(await send("rew_selection_get")).capture;
    const ready=async()=>vi.waitFor(async()=>{
      const panel=await capture();expect(panel.busy).toBe(false);expect(panel.distance_cm).toBe(cm);
    });
    await ready();
    await write("rew_capture_back");
    await vi.waitFor(async()=>expect((await send("rew_selection_get")).selection.loading).toBeFalsy());
    await expect(write("rew_capture_next",invalid)).rejects.toThrow();
    await write("rew_capture_next",args);
    await ready();
    await write("rew_capture_confirm",{band_id});
    await write("rew_watch",{band_id});available=true;
    await vi.waitFor(async()=>expect((await capture()).result).toBe(main.uuid),{timeout:4000});
    await write("rew_watch_keep",{uuid:main.uuid});
    const verify=(t:any)=>{
      expect(t.uuid).toBe(main.uuid);
      expect(t.distance_cm).toBe(cm);
      expect(t.info.studioCapture.mic_mm).toEqual(cm?{...mic,z_mm:cm*10}:undefined);
    };
    verify((await send("rew_selection_get")).selection.captured[0]);
    const view=await write("rew_selection_preview");
    await write("rew_selection_apply",{preview_id:view.preview_id});
    await write("project_save");
    const {recent_id}=(await send("project_recent")).recent[0];
    expect((await write("project_open",{recent_id})).geometry.mic).toEqual(mic);
    verify((await send("rew_saved")).bands[0].traces[0]);
  }finally{dispose();host.remove();openRew(null);setProjectDir(null);await disk?.close()}
},16000);

