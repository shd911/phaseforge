// @vitest-environment jsdom
import {it,expect,vi,beforeEach,afterEach} from "vitest";
import {render} from "solid-js/web";
import {invoke} from "@tauri-apps/api/core";
import {ask,confirm} from "@tauri-apps/plugin-dialog";
import PlayerLink from "../components/PlayerLink";
import {execute} from "./checked-execute";
import {setAccess,revision} from "./model";
import {grant,roleOf} from "./clients";
import * as B from "../stores/bands";
import {resetStudio} from "../stores/studio";
import {setCurrentProjectPath} from "../lib/project-io";
import {selectPlayer,inspectMac,setSshHost,resetPlayer} from "../lib/player-link";
import {rememberPackage,verifiedPackage} from "../lib/measurement-package";
import {blockers,referenceHint} from "../lib/rew-capture";
import {loadSweep} from "../lib/measurement-sweep";
import {preparePlaylist,playlistReady} from "../lib/playlist";
import {publicMessage} from "../lib/studio-events";
vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn()}));
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:vi.fn(),confirm:vi.fn()}));
vi.mock("../lib/toast",()=>({showToast:vi.fn()}));
const project="/test/Studio.pfproj",peer="100-3",secret="secret-agent-id";
const call=(name:string,args={},id=peer)=>execute({peer:id,name,args,ticket:2,deadline:Date.now()+30000,client:"stdio"});
const write=(name:string,args={})=>call(name,{revision:revision(),...args});
const wave={sweep:"R" as const,name:"sweep.wav",sha:"3".repeat(64),rate:48000};
const settings={rate:48000,playback:"From file",reference:"Acoustic",wav:"/Users/test/REW.wav",audio:{ready:true,enabled:true},single:true};
const receipt={token:secret,folder:"/Users/test/cloud/pkg",names:["MUTE","R-01"],hashes:{},outputs:2,channels:[[2]],opposite:[[1]],defaults:[0,1],reference:1,gain:-25,sweep:1,sweepSha:wave.sha};
let writes=0,reads=0,offline=false,good=false;
const draft=()=>({rows:[{id:B.appState.bands[0].id,label:"A",left:"1",right:"2",hp:300,slope:24}],outputs:2,side:"R",sweep:"R",reference:1,reference_hp:300,reference_slope:24,gain:-25});
beforeEach(async()=>{
  vi.resetAllMocks();resetStudio();setAccess("read");setAccess("edit");resetPlayer();setCurrentProjectPath(project);
  const b=B.createBand(1);
  B.resetAppState({bands:[b],activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:2});
  B.setExportSampleRate(48000);
  const q=(await call("hqp_routing_preview",{routing:draft()})).routing;
  B.applyRouting(q,B.geometryStamp());rememberPackage(project,q,48000,receipt);
  writes=reads=0;offline=false;good=false;
  vi.mocked(ask).mockResolvedValue(true);vi.mocked(confirm).mockResolvedValue(true);
  let volume="-37",profile="MUTE";
  vi.mocked(invoke).mockImplementation(async(cmd,args:any)=>{
    if(cmd==="mcp_pending")return true;
    if(cmd==="rew_capture_check")return settings;
    if(cmd==="inspect_sweep"||cmd==="measurement_asset")return wave;
    if(cmd!=="hqp_agent")throw Error("Unexpected "+cmd);
    if(offline)throw Error("Offline");
    const request=args.request;
    if(request?.action==="volume")volume=String(request.level);
    if(request?.select!==undefined)profile=receipt.names[request.select];
    if(request?.queueCommit){
      expect(request.queueCommit).toBe("plan-id");
      expect(request.select).toBeUndefined();
      writes++;good=true;
    }
    reads++;
    return {name:"Player",token:secret,user:"user",report:{schema:1,home:"/Users/test",build:"b173",
      folder:receipt.folder,verified:true,loaded:true,synced:true,active:profile,Status:{volume,state:"0",tracks_total:"0"},
      transport:request?.action==="volume"?"level":request?.action==="stop"?"stopped":undefined,
      canApply:"fixture",backup:{sha:"d".repeat(64),path:"fixture",folder:receipt.folder},restored:!!request?.restore,
      comparison:request?{equivalent:true,original:!!request.restore,identical:false,before:128,after:2}:undefined,
      State:{state:"0",volume,matrix_profile:profile},MatrixGetProfile:{value:profile},
      playlist:good?[{index:1,name:"different.wav",rateHz:48000}]:[],
      queuePlan:good?undefined:{token:"plan-id",add:true,remove:[]},
      sweepHash:good?wave.sha:undefined}};
  });
  selectPlayer("remote");setSshHost("test-mini");await loadSweep(project);await inspectMac();
});
afterEach(()=>{resetPlayer();setCurrentProjectPath(null);grant(peer,"observer")});
it("verifies receipt contents and WAV properties separately via the public dispatcher",async()=>{
  const {setProjectDir}=await import("../lib/project-io");
  setProjectDir("/test");
  try{
    const names=["settings-with-profiles.xml","protection/ref.wav","protection/01.wav"];
    const sha256="e".repeat(64),hashes=Object.fromEntries(names.map(k=>[k,sha256]));
    const data={...receipt,hashes,wavTiming:{rateHz:48000,taps:4096,padding:"end" as const}};
    rememberPackage(project,B.appState.hqp!,48000,data);
    const files=names.map(k=>({file_id:k,relative:"HQPlayer/pkg/"+k}));
    let rate_hz=48000;
    vi.mocked(invoke).mockImplementation(async(cmd,args:any)=>{
      expect(cmd).toBe("project_files");
      if(!args.fileId)return {files};
      return {...files.find(f=>f.file_id===args.fileId),sha256,wav:args.fileId.endsWith(".wav")?{rate_hz,channels:1,frames:4096}:undefined};
    });
    expect((await call("hqp_files")).verified).toBe(true);
    rate_hz=44100;
    expect(await call("hqp_files")).toMatchObject({hashes_match:true,verified:false});
  }finally{setProjectDir(null)}
});
it("confirms package, master level, profile and restoration with simulated readback",async()=>{
  grant(peer,"operator");
  const {allowExtra}=await import("./clients");
  allowExtra(peer,"volume",true);
  await write("hqp_mac_check");
  await write("hqp_package_check");
  await write("hqp_package_apply");
  await write("hqp_stop");
  await expect(write("hqp_volume",{db:-40,previous_db:-24})).rejects.toThrow(/current master/);
  expect((await write("hqp_volume",{db:-40,previous_db:-37})).diagnostics.player.masterDb).toBe(-40);
  const band=await write("hqp_profile",{profile:"band",band_id:B.appState.bands[0].id});
  expect(band.diagnostics.player.verifiedProfile).toBe("R-01");
  await write("hqp_profile",{profile:"mute"});
  expect((await call("hqp_recovery_get")).recovery.comparison.original).toBe(false);
  await write("hqp_restore");
  expect((await call("hqp_recovery_get")).recovery.comparison.original).toBe(true);
  await write("hqp_target",{target:"external"});
});
it("compares the actual settings before confirmation even when the panel returns a live object",async()=>{
  grant(peer,"operator");
  const band_id=B.appState.bands[0].id;
  const state={band_id,route:"hqp",mode:"manual",active:false,busy:false,checked:false,issues:[] as string[],error:"",distance_cm:80,role:"primary",message:"",result:null};
  const approve=vi.fn(),watch=vi.fn();
  setCapture({state:()=>state,clearConfirmation:vi.fn(),refresh:vi.fn(),approve,watch,stop:vi.fn(),keep:vi.fn()});
  try{
    vi.mocked(ask).mockImplementationOnce(async()=>{state.distance_cm=100;return true});
    await expect(write("rew_capture_confirm",{band_id})).rejects.toThrow("Capture changed");
    expect(approve).not.toHaveBeenCalled();
    state.checked=true;
    vi.mocked(ask).mockImplementationOnce(async()=>{state.role="support";return true});
    await expect(write("rew_watch",{band_id})).rejects.toThrow("Capture changed");
    expect(watch).not.toHaveBeenCalled();
  }finally{setCapture(undefined)}
});
it("expires an earlier review on replacement even if the same plan object is reused",async()=>{
  grant(peer,"engineer");
  const band_id=B.appState.bands[0].id;
  const plan={changed:false},apply=vi.fn();
  setImport({current:()=>plan,preview:async()=>({assignments:[]}),apply,replace:()=>{plan.changed=true}});
  try{
    const {preview_id}=await write("rew_selection_preview");
    await write("rew_selection_set",{assignments:[{band_id,traces:[]}]});
    expect(plan.changed).toBe(true);
    await expect(write("rew_selection_apply",{preview_id})).rejects.toThrow("Review REW selection");
    expect(apply).not.toHaveBeenCalled();
  }finally{setImport(undefined)}
});
it("uses the chosen REW trace, checks selection and cancels without starting an extra capture",async()=>{
  grant(peer,"operator");
  const band_id=B.appState.bands[0].id,uuid="12345678-0000-0000-0000-123456789abc";
  const s={band_id,route:"hqp",mode:"manual",active:false,busy:false,checked:false,issues:[] as string[],error:"",distance_cm:80,role:"primary",message:"",result:null as string|null};
  const refresh=vi.fn(),back=vi.fn(),next=vi.fn(),replace=vi.fn(),keep=vi.fn(()=>{s.result=null});
  setCapture({state:()=>({...s}),clearConfirmation:()=>{s.checked=false},refresh,approve:()=>{s.checked=true},
    stop:async()=>{s.active=false},watch:async()=>{s.active=true},discard:()=>{s.result=null},keep,back});
  try{
    await write("rew_capture_refresh");expect(refresh).toHaveBeenCalledTimes(1);
    await write("rew_capture_confirm",{band_id});expect(s.checked).toBe(true);
    await write("rew_watch",{band_id});expect(s.active).toBe(true);
    await write("rew_watch_stop");expect(s.active).toBe(false);
    s.result=uuid;
    await write("rew_watch_keep",{uuid});expect(s.result).toBeNull();
    s.mode="auto";s.active=true;
    await write("rew_capture_stop");expect(s.active).toBe(false);
    s.result=uuid;
    await expect(write("rew_capture_discard",{uuid:uuid.replace("1","0")})).rejects.toThrow(/UUID/);
    expect(s.result).toBe(uuid);
    await write("rew_capture_discard",{uuid});expect(s.result).toBeNull();
    s.result=uuid;
    await write("rew_capture_keep",{uuid});expect(keep).toHaveBeenCalledTimes(2);
    await write("rew_capture_back");expect(back).toHaveBeenCalledTimes(1);
    setCapture(undefined);
    setImport({current:()=>null,preview:vi.fn(),apply:vi.fn(),next,replace});
    const assignments=[{band_id,traces:[{uuid,role:"primary"}]}];
    await write("rew_selection_set",{assignments});expect(replace).toHaveBeenCalledWith(assignments);
    await write("rew_capture_next",{band_id,route:"hqp",mode:"manual",distance_cm:80});
    expect(next).toHaveBeenCalledWith(band_id,expect.objectContaining({distance_cm:80}));
    await write("rew_capture_next",{band_id,route:"direct",mode:"manual",sum:true});
    expect(next).toHaveBeenLastCalledWith(band_id,expect.objectContaining({sum:true}));
  }finally{setCapture(undefined);setImport(undefined)}
});
it("stops an in-flight series via API and waits for simulated MUTE",async()=>{
  grant(peer,"operator");
  const {startSeries,clearSeries}=await import("../lib/measurement-series");
  let release!:()=>void;
  const select=()=>new Promise<void>(r=>{release=r});
  const mute=vi.fn(),start=vi.fn();
  const done=startSeries({band_ids:[B.appState.bands[0].id],master_db:-37,distance_cm:80},
    {permit:()=>true,select,start,state:()=>({active:false,result:null,error:""}),retain:vi.fn(),stop:vi.fn(),mute});
  try{expect((await write("rew_series_stop")).series.state).toBe("stopping")}
  finally{release();expect((await done).state).toBe("cancelled");clearSeries()}
  expect(start).not.toHaveBeenCalled();expect(mute).toHaveBeenCalledTimes(1);
});
it("uses registry, confirmed source XML and stored sweep to build an offline package",async()=>{
  grant(peer,"operator");
  const {setProjectName}=await import("../lib/project-io");
  setProjectName("Studio");setProjectDir("/test");
  const xml='<hqplayer><engine channels="2"><matrix name="test" enabled="1"><pipeline channel="0" source="0" mixdown="0" process="A.wav"/><pipeline channel="1" source="1" mixdown="1" process="A.wav"/></matrix></engine></hqplayer>';
  const file_id="1".repeat(64),sha256="2".repeat(64);
  const original=vi.mocked(invoke).getMockImplementation()!;
  let build=0,installed=0;
  vi.mocked(invoke).mockImplementation(async(cmd,args:any)=>{
    if(cmd==="player_registry")return {rows:[{alias:"one",name:"fixture"},{name:"blocked",alias:"two",reason:"disabled"}]};
    if(cmd==="hqp_agent"&&!installed++){
      return {name:"Player",user:"user",token:secret};
    }
    if(cmd==="project_files"){
      const info={relative:"plan/source.xml",sha256,file_id,bytes:xml.length};
      expect(args).toBeDefined();
      if(args.fileId) expect(args.fileId).toBe(file_id);
      return args.fileId?info:{files:[info],unavailable:[]};
    }
    if(cmd==="project_text")return xml;
    if(cmd==="store_hqp_source"){expect(args.xml).toBe(xml);return {sha:sha256}}
    if(cmd==="measurement_asset"&&args.kind==="source")return {xml,sha:sha256,name:"source.xml"};
    if(cmd==="hqp_package"){build++;expect(args.data.sweep_sha).toBe(wave.sha);return {receipt}}
    return original(cmd,args);
  });
  try{
    expect((await call("hqp_registry")).players).toEqual(["fixture"]);
    await write("hqp_mac_check");await write("hqp_agent_install");expect(installed).toBe(2);
    await write("hqp_sweep_import",{sweep:"R"});
    expect((await call("project_files")).files[0].file_id).toEqual(file_id);
    expect((await call("project_file_info",{file_id})).sha256).toEqual(sha256);
    expect((await call("hqp_source_preview",{file_id,sha256,outputs:2})).sha).toBe(sha256);
    expect((await write("hqp_source_import",{file_id,sha256,outputs:2})).sha).toBe(sha256);
    await write("hqp_routing_apply",{routing:draft()});
    B.setIsDirty(false);
    await write("hqp_package_build");expect(build).toBe(1);
  }finally{setProjectName(null);setProjectDir(null)}
});
it("keeps passive diagnostics separate, requires roles, honors revocation and revision",async()=>{
  const info=await call("studio_diagnostics");
  expect(info.player.verifiedProfile).toBe("MUTE");
  expect(info.playlist.count).toBe(0);
  expect(info.expected.package.wavTiming).toBeNull();
  expect(info.measurement.wavTiming).toEqual([]);
  const timing={rateHz:48000,taps:4096,padding:"end" as const};
  rememberPackage(project,B.appState.hqp!,48000,{...receipt,wavTiming:timing});
  expect((await call("studio_diagnostics")).expected.package.wavTiming).toEqual(timing);
  expect(JSON.stringify(info)).not.toMatch(/secret-agent-id|plan-id|\/Users\//);
  expect(reads).toBe(1);expect(roleOf(peer)).toBe("observer");
  await expect(write("guide_step",{step:4})).rejects.toThrow(/denied/);
  grant(peer,"engineer");await expect(write("hqp_profile",{profile:"mute"})).rejects.toThrow(/denied/);
  await write("guide_step",{step:5});
  expect((await call("studio_diagnostics")).guide.step).toBe(5);
  grant(peer,"operator");
  expect((await call("studio_capabilities",{},"555-5")).role).toBe("observer");
  await expect(write("hqp_package_check",{revision:"stale"})).rejects.toThrow(/Stale/);
  vi.mocked(ask).mockImplementationOnce(async()=>{grant(peer,"blocked");return true});
  await expect(write("hqp_package_check")).rejects.toThrow();
  await expect(call("studio_diagnostics")).rejects.toThrow(/denied/);
  expect(reads).toBe(1);expect(writes).toBe(0);
  grant(peer,"operator");setAccess("read");setAccess("edit");expect(roleOf(peer)).toBe("observer");
});
it("only confirms measurement lengths consistent with the physical routing on step 5 and API",async()=>{
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><PlayerLink setup/>,host);
  try{
    for(const taps of [4096,1024,12345,32768]){
      const wavTiming={rateHz:48000,taps,padding:"end" as const};
      rememberPackage(project,B.appState.hqp!,48000,{...receipt,wavTiming});
      expect((await call("studio_diagnostics")).expected.package.wavTiming).toEqual(taps===4096?wavTiming:null);
      expect(host.textContent?.includes("Длина защитных WAV не подтверждена")).toBe(taps!==4096);
      expect(host.textContent?.includes(taps+" отсчётов")).toBe(taps===4096);
    }
    expect(writes).toBe(0);
  }finally{dispose();host.remove()}
});
it("inspects, cancels, commits once through the shared UI/API/MCP action",async()=>{
  grant(peer,"operator");
  const preview=await write("hqp_playlist_check");
  expect(preview.queue.plan).toEqual({add:true,remove:[]});expect(writes).toBe(0);
  vi.mocked(ask).mockResolvedValueOnce(true).mockResolvedValueOnce(false);
  await expect(write("hqp_playlist_prepare")).rejects.toThrow(/declined/);
  expect(writes).toBe(0);
  const commit=await write("hqp_playlist_prepare");
  expect(commit.queue.ready).toBe(true);
  expect((await write("hqp_playlist_prepare")).queue.changed).toBe(false);
  expect(writes).toBe(1);expect(playlistReady()).toBe(true);
  expect((await call("studio_diagnostics")).playlist.readyToMeasure).toBe(false);
  B.applyRouting({...B.appState.hqp!,gain:-35},B.geometryStamp());
  expect(playlistReady()).toBe(false);expect(verifiedPackage()).toBeUndefined();
});
it("works in the local guide with MCP off, no confirmation implies no write",async()=>{
  setAccess("off");
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><PlayerLink setup/>,host);
  try{
    const click=()=>Array.from(host.querySelectorAll("button")).find(x=>/Подготовить плейлист|Prepare playlist/.test(x.textContent!))!.click();
    vi.mocked(confirm).mockResolvedValueOnce(false);click();
    await vi.waitFor(()=>expect(confirm).toHaveBeenCalledTimes(1));
    expect(writes).toBe(0);click();
    await vi.waitFor(()=>expect(writes).toBe(1));
    expect(playlistReady()).toBe(true);expect(host.textContent).toContain("different.wav");
    expect(ask).not.toHaveBeenCalled();
  }finally{dispose();host.remove()}
});
it("does not replay a lost operation, distinguishes REW reference mismatch",async()=>{
  offline=true;
  await expect(preparePlaylist(4735,async()=>true)).rejects.toThrow("Offline");
  expect(writes).toBe(0);expect(verifiedPackage()).toBeUndefined();
  expect(blockers({...settings,reference:"Loopback"} as any,"hqp","manual")).toEqual([referenceHint()]);
  expect(publicMessage("token=hidden")).not.toContain("hidden");
});

import {allowExtra,allowed} from "./clients";
import {setProjectDir} from "../lib/project-io";
vi.mock("../lib/face-photo",async original=>({...await original<typeof import("../lib/face-photo")>(),readFace:async()=>"/9j/4P/Z"}));
import {setCapture,setImport} from "../lib/capture-controls";
it("isolates read access, signal, master gain and grant revocation",async()=>{
  grant(peer,"operator");
  expect(allowed(peer,"hqp_stop",false)).toBe(true);
  expect(allowed(peer,"hqp_volume",false)).toBe(false);
  expect(allowed(peer,"rew_capture_start",false)).toBe(false);
  allowExtra(peer,"signal",true);
  expect(allowed(peer,"rew_series_start",false)).toBe(true);
  expect(allowed(peer,"hqp_volume",false)).toBe(false);
  allowExtra(peer,"volume",true);
  expect(allowed(peer,"hqp_volume",false)).toBe(true);
  setAccess("read");setAccess("edit");
  expect(allowed(peer,"rew_capture_start",false)).toBe(false);
  expect(allowed(peer,"hqp_volume",false)).toBe(false);
  const args={file_id:"a".repeat(64),sha256:"b".repeat(64),offset:0,length:40};
  await expect(call("project_file_read",args)).rejects.toThrow(/denied/);
  allowExtra(peer,"files",true);setProjectDir("/test");
  try{
    vi.mocked(invoke).mockResolvedValueOnce({file_id:args.file_id,sha256:args.sha256,relative:"inbox/test",bytes:3,base64:"test",next_offset:3});
    expect((await call("project_file_read",args)).base64).toBe("test");
    await expect(call("project_file_read",{...args,path:"/etc/a"})).rejects.toThrow(/Unexpected/);
    await expect(call("project_file_read",{...args,length:50000})).rejects.toThrow(/Invalid/);
  }finally{setProjectDir(null)}
});
it("reads the existing selection and preview without a single REW request",async()=>{
  const preview=vi.fn(),apply=vi.fn();
  setImport({snapshot:()=>({preview:[{uuid:"one"}]}),preview,apply,current:()=>null});
  try{
    expect((await call("rew_selection_get")).selection.preview[0].uuid).toBe("one");
    expect(preview).not.toHaveBeenCalled();expect(apply).not.toHaveBeenCalled();expect(reads).toBe(1);
    expect((await call("hqp_recovery_get")).recovery.comparison).toBeNull();
  }finally{setImport(undefined)}
});
it("previews wall and tweeter geometry on both sides without editing",async()=>{
  const d={x_mm:0,y_mm:0,z_mm:0,band_id:B.appState.bands[0].id,diameter_mm:32};
  const side={drivers:[d],in_wall:true,datum:{row:0,floor_mm:1200},mic:{x_mm:0,y_mm:0,z_mm:800}};
  const geometry={...side,side:"R",other:{...side,side:"L"}};
  const response=await call("speaker_preview",{geometry});
  expect(response.geometry.other.datum.floor_mm).toBe(1200);
  expect(B.appState.geometry).toBeUndefined();
  grant(peer,"engineer");await write("preview_apply",{preview_id:response.preview_id});
  expect(B.appState.geometry?.side).toBe("R");
  setProjectDir("/test");
  try{
    vi.mocked(invoke).mockResolvedValueOnce("/9j/4P/Z");
    const photo=await call("speaker_photo_preview",{side:"R",kind:"reference",file_id:"a".repeat(64),sha256:"b".repeat(64)});
    expect(photo.geometry.drivers).toEqual(response.geometry.drivers);
    expect(photo.corners).toBeNull();
    await write("preview_apply",{preview_id:photo.preview_id});
    const remove_photo={kind:"reference",side:"R"};
    await expect(call("speaker_preview",{geometry,remove_photo:{...remove_photo,side:"L"}})).rejects.toThrow();
    const drop=await call("speaker_preview",{geometry,remove_photo});
    expect(B.appState.geometry?.reference_jpeg).toBeTruthy();
    await write("preview_apply",{preview_id:drop.preview_id});
    expect(B.appState.geometry?.reference_jpeg).toBeUndefined();
    expect(B.appState.geometry?.drivers).toEqual(geometry.drivers);
    const framed={...geometry,other:{...geometry.other,width_mm:400,height_mm:700,datum:{...side.datum,corner_mm:{x_mm:200,y_mm:300,z_mm:0}}}};
    const update=await call("speaker_preview",{geometry:framed});
    await write("preview_apply",{preview_id:update.preview_id});
    vi.mocked(invoke).mockResolvedValueOnce("/9j/4P/Z");
    const corners=[[0,0],[1,0],[1,1],[0,1]];
    const left=await call("speaker_photo_preview",{side:"L",kind:"calibrated",corners,file_id:"a".repeat(64),sha256:"b".repeat(64)});
    await write("preview_apply",{preview_id:left.preview_id});
    expect((await call("project_get")).speaker_photos[1].corners).toEqual(corners);
    const clear=await call("speaker_preview",{geometry:framed,remove_photo:{side:"L",kind:"calibrated"}});
    await write("preview_apply",{preview_id:clear.preview_id});
    expect((await call("project_get")).has_photo).toBe(false);
    expect(B.appState.geometry?.other?.drivers).toEqual(geometry.drivers);
  }finally{setProjectDir(null)}
  await expect(write("preview_apply",{preview_id:response.preview_id})).rejects.toThrow();
});
