// @vitest-environment jsdom
import {beforeEach,expect,it,vi} from "vitest";
import {render} from "solid-js/web";
import {invoke} from "@tauri-apps/api/core";
import {execute} from "./checked-execute";
import {setAccess,revision} from "./model";
import {buildProjectData,newProject,restoreState,resolvePrompt,setCurrentProjectPath} from "../lib/project-io";
import * as B from "../stores/bands";
import * as S from "../stores/studio";
import {undo,redo,clearHistory} from "../stores/history";
import StudioDialogs from "../components/StudioDialogs";
import {parseBem,bemCurve} from "../lib/bem";
import {calibration,readFace,type UV} from "../lib/face-photo";
import {setupStatus} from "../lib/setup";
vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn()}));
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:vi.fn(async()=>true),open:vi.fn(async()=>"/tmp"),save:vi.fn()}));
vi.mock("../lib/toast",()=>({showToast:vi.fn()}));
const call=(name:string,args:Record<string,unknown>={})=>execute({name,args,client:"test",ticket:1,deadline:Date.now()+20000});
const file=()=>JSON.parse(JSON.stringify(buildProjectData()));
const csv="Hz,angle_deg,P_dB,P_phase_deg,A_dB,A_phase_deg,A_minus_P_dB\n"+
 "2000,30,-4,-179,-7,178,-3\n1000,0,0,0,0,0,0\n1000,30,-2,179,-3,-178,-1\n2000,0,0,0,0,0,0";
const photo={jpeg:"/9j/4P/Z",corners:[[.14,.11],[.81,.22],[.95,.89],[.12,.97]] as UV[]};
const setup={width_mm:200,height_mm:800,photo,drivers:[]};
let id:string;
beforeEach(()=>{
  vi.mocked(invoke).mockImplementation(async(cmd)=>cmd==="mcp_pending"?true:cmd==="create_project_folder"?"/tmp/Guide":null);
  setAccess("read");setCurrentProjectPath("/tmp/Old.pfproj");S.resetStudio();
  B.resetAppState({bands:[B.createBand(1),B.createBand(2)],activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:3});
  id=B.appState.bands[0].id;
  clearHistory();B.setIsDirty(false);
});
it("maps projected corners back to the face and rejects ambiguous, crossed or off-face positions",async()=>{
  const map=calibration(photo.corners);
  for(const [i,[x,y]] of [[0,0],[1,0],[1,1],[0,1]].entries()){
    expect(map.image(x,y)[0]).toBeCloseTo(photo.corners[i][0],10);
    expect(map.image(x,y)[1]).toBeCloseTo(photo.corners[i][1],10);
  }
  for(const [x,y] of [[.5,.5],[.55,.36],[.21,.94]]){
    const [a,b]=map.face(map.image(x,y));
    expect(a).toBeCloseTo(x,12);expect(b).toBeCloseTo(y,12);
  }
  expect(()=>map.face([0,0])).toThrow();
  expect(()=>calibration([[0,0],[0,1],[1,1],[1,0]])).toThrow();
  expect(()=>calibration([[0,0],[1,0],[1,1],[1,0]])).toThrow();
  await expect(readFace(new File([],"bad.jpg"))).rejects.toThrow();
});
it("selects complete BEM series only and keeps angle-major phase",()=>{
  const data=parseBem(csv,"test.csv");
  expect(data.series).toEqual(["P","A"]);
  expect(bemCurve(data.model("P"),30)).toEqual({freq:[1000,2000],magnitude:[-2,-4],phase:[179,-179]});
  expect(bemCurve(data.model("A"),30).phase).toEqual([-178,178]);
  expect(()=>bemCurve(data.model("A"),25)).toThrow();
  const one=parseBem("Hz;angle_deg;dB;phase_deg\n30;0;0,2;18\n60;0;-1;-2","a.csv");
  expect(one.model("dB").db).toEqual([.2,-1]);
  for(const bad of [csv.slice(0,csv.lastIndexOf("\n")),csv+"\n1000,30,-1,9,-4,0,-3",csv.replace("179,","1x,"),csv.replace("angle_deg","bad")])
    expect(()=>parseBem(bad,"wrong.csv").model("P")).toThrow();
});
it("stores model + photo in v6, exposes no image bytes through MCP and permits exact angle paging",async()=>{
  const old=file(),s=revision();
  const m=parseBem(csv,"BEM.csv").model("A");
  expect(B.applyGeometry(setup,B.geometryStamp())).toBe(true);
  expect(B.applyBem(id,m,B.geometryStamp())).toBe(true);
  const raw=file();expect(raw.version).toBe(6);
  expect(raw.bands[0].measurement).toBeNull();
  expect(raw.bands[0].alignment_delay).toEqual(old.bands[0].alignment_delay);
  expect(revision()).not.toBe(s);
  const p=await call("project_get");
  expect(p.has_photo).toBe(true);expect(p.setup.bem_bands).toBe(1);expect(p.setup.measurements).toBe(0);
  expect(JSON.stringify(p)).not.toContain(photo.jpeg);
  expect(JSON.stringify(p)).not.toContain("phase_deg");
  const r=await call("bem_read",{band_id:id,angle_deg:30,offset:1,limit:1});
  expect(r.phase_deg).toEqual([178]);expect(r.magnitude_db).toEqual([-7]);
  await expect(call("bem_read",{band_id:id,angle_deg:25})).rejects.toThrow();
  const preview=await call("geometry_preview",{geometry:{...p.geometry,depth_mm:200}});
  expect(preview.photo_retained).toBe(true);expect(JSON.stringify(preview)).not.toContain(photo.jpeg);
  setAccess("edit");
  await call("preview_apply",{revision:preview.revision,preview_id:preview.preview_id});
  expect(file().geometry.photo).toEqual(photo);
  await restoreState(raw,null);expect(file().geometry.photo).toEqual(photo);
  expect(file().bands[0].bem).toEqual(m);
  await restoreState(old,null);expect(file().bands[0].bem).toBeUndefined();
  expect(file().geometry).toBeUndefined();expect(file().version).toBe(old.version);
});
it("BEM replacement, removal, band move and undo do not contaminate REW or PEQ",()=>{
  const {model}=parseBem(csv,"BEM.csv"),old=file();
  const stamp=B.geometryStamp();
  expect(B.applyBem(id,model("A"),stamp)).toBe(true);
  expect(B.applyBem(id,null,stamp)).toBe(false);
  expect(B.applyBem(id,model("P"),B.geometryStamp())).toBe(true);
  undo();expect(file().bands[0].bem).toEqual(model("A"));
  redo();expect(file().bands[0].bem).toEqual(model("P"));
  B.applyBem(id,null,B.geometryStamp());expect(file()).toEqual(old);
  undo();B.moveBand(0,1);expect(file().bands[1].bem).toEqual(model("P"));
  B.removeBand(id);expect(file().bands[0].bem).toBeUndefined();undo();
  expect(file().bands[1].bem).toEqual(model("P"));
});
it("starts the optional guide after creation and returns from geometry to the next stage",async()=>{
  const p=newProject();await Promise.resolve();resolvePrompt({name:"Guide",bandCount:3,guide:true});await p;
  expect(S.showSetup()).toBe(true);expect(S.setupStep()).toBe(2);
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><StudioDialogs/>,host);
  try{
    const click=(s:string)=>host.querySelector<HTMLButtonElement>(s)!.click();
    expect(host.querySelectorAll(".setup-guide nav button")).toHaveLength(10);
    expect(host.querySelector(".pf-folders")?.textContent).toContain("FDTD/");
    expect(host.querySelector(".pf-folders")?.textContent).toContain("BEM/");
    expect(host.querySelector(".setup-action")).toBeNull();
    await vi.waitFor(()=>expect(host.querySelector(".guide-current.setup-next")).toBeTruthy());
    click(".guide-bands summary");expect(S.showSetup()).toBe(true);expect(S.setupStep()).toBe(2);
    expect(host.querySelectorAll(".guide-bands tbody tr")).toHaveLength(3);
    click(".setup-next");expect(S.setupStep()).toBe(3);
    await vi.waitFor(()=>expect(host.querySelector(".guide-current.setup-action")).toBeTruthy());
    click(".setup-guide .studio-foot .studio-actions button");expect(S.setupStep()).toBe(2);
    click(".setup-guide .studio-foot .dlg-btn");expect(S.showSetup()).toBe(false);
    S.startSetup(S.setupStep());expect(S.setupStep()).toBe(2);
    click(".setup-next");expect(S.setupStep()).toBe(3);
    click(".setup-action");
    const inputs=host.querySelectorAll<HTMLInputElement>(".geo-dims input");
    for(const i of [0,1]){inputs[i].value=i?"700":"300";inputs[i].dispatchEvent(new Event("input",{bubbles:true}))}
    click(".geo-dialog .dlg-btn-primary");expect(S.setupStep()).toBe(4);
    expect(setupStatus(B.appState).placed_bands).toBe(0);
    S.setSetupStep(6);click(".setup-action");expect(S.bemOpen()).toBe(true);
    click(".bem-dialog .dlg-btn");click(".setup-next");expect(S.setupStep()).toBe(7);
    S.setSetupStep(8);expect(host.querySelector<HTMLButtonElement>(".setup-action")!.disabled).toBe(true);
    click(".setup-guide .studio-foot .dlg-btn");expect(S.showSetup()).toBe(false);
  }finally{dispose();host.remove()}
});
it("never requires a guide to create a project",async()=>{
  const p=newProject();await Promise.resolve();resolvePrompt({name:"Guide",bandCount:1,guide:false});await p;
  expect(S.showSetup()).toBe(false);expect(B.isDirty()).toBe(false);
  expect(setupStatus(B.appState).can_try_joint).toBe(false);
});

it("keeps the visited guide page per project across restarts without changing DSP or starting playback",()=>{
  vi.mocked(invoke).mockClear();
  const cache=new Map<string,string>();
  vi.stubGlobal("localStorage",{getItem:(k:string)=>cache.get(k)??null,setItem:(k:string,v:string)=>cache.set(k,v)});
  try{
    const original=file(),a="/demo/й/project.pfproj",b="/second/project.pfproj";
    const initial=setupStatus(B.appState).suggested_step;
    S.resetStudio(a);expect(S.setupStep()).toBe(initial);
    expect(S.showSetup()).toBe(false);
    S.startSetup(5);S.setShowSetup(false);
    S.resetStudio();S.resetStudio(a);
    expect(S.setupStep()).toBe(5);S.startSetup();expect(S.setupStep()).toBe(5);
    S.setSetupStep(4);S.resetStudio(b);expect(S.setupStep()).toBe(initial);
    S.startSetup(9);S.resetStudio(a.normalize("NFD"));expect(S.setupStep()).toBe(4);
    S.startSetup();expect(S.setupStep()).toBe(4);S.resetStudio(b);
    expect(S.setupStep()).toBe(9);expect(S.showSetup()).toBe(false);
    S.setSetupStep(0);S.setSetupStep(11);expect(S.setupStep()).toBe(9);
    cache.forEach((_,k)=>cache.set(k,"99"));S.resetStudio(a);expect(S.setupStep()).toBe(initial);
    expect(file()).toEqual(original);expect(B.isDirty()).toBe(false);
    expect(S.rewBand()).toBeNull();
    expect(vi.mocked(invoke).mock.calls.filter(([k])=>k==="hqp_agent"||k==="save_project")).toHaveLength(0);
  }finally{S.resetStudio();vi.unstubAllGlobals()}
});
