// @vitest-environment jsdom
import {beforeEach,expect,it,vi} from "vitest";
import {render} from "solid-js/web";
import {invoke} from "@tauri-apps/api/core";
import {ask} from "@tauri-apps/plugin-dialog";
import {execute} from "./checked-execute";
import {setAccess,revision} from "./model";
import {geometryReport,placeAt,validateGeometry,type Geometry} from "../lib/geometry";
import GeometryDialog from "../components/GeometryDialog";
import {buildProjectData,restoreState,setCurrentProjectPath} from "../lib/project-io";
import * as B from "../stores/bands";
import {undo,redo,clearHistory,canUndo} from "../stores/history";
vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn()}));
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:vi.fn(),open:vi.fn(),save:vi.fn()}));
vi.mock("../lib/toast",()=>({showToast:vi.fn()}));
const call=(name:string,args:Record<string,unknown>={})=>execute({name,args,client:"test",ticket:1,deadline:Date.now()+20000});
let a:string,b:string,g:Geometry;
const state=()=>B.appState.geometry;
const raw=()=>JSON.parse(JSON.stringify(buildProjectData()));
beforeEach(()=>{
  vi.resetAllMocks();
  vi.mocked(invoke).mockImplementation(async cmd=>cmd==="mcp_pending");
  vi.mocked(ask).mockResolvedValue(true);
  setCurrentProjectPath("/tmp/example.pfproj");setAccess("read");
  B.resetAppState({bands:[B.createBand(1),B.createBand(2)],activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:3});
  [a,b]=B.appState.bands.map(x=>x.id);
  g={width_mm:400,height_mm:900,depth_mm:180,mic:{x_mm:100,y_mm:100,z_mm:120},
    drivers:[{band_id:a,x_mm:100,y_mm:100,z_mm:0,diameter_mm:32},
      {band_id:b,x_mm:130,y_mm:140,z_mm:0,diameter_mm:42}]};
  B.setAlignmentDelay(b,.001019);
  clearHistory();B.setIsDirty(false);
});
it("separates transverse, 3D and signed path differences including a recessed driver",()=>{
  const r=geometryReport(g);
  expect(r.paths_mm).toEqual([120,130]);
  const pair=r.pairs[0];
  expect(pair.planar_mm).toBe(50);expect(pair.path_delta_mm).toBe(10);
  expect(pair.path_delta_us).toBeCloseTo(10000/343,10);
  expect(pair.projected_overlap).toBe(false);
  g.drivers.reverse();expect(geometryReport(g).pairs[0].path_delta_us).toBe(-pair.path_delta_us!);
  g.drivers[0].z_mm=-120;delete g.mic;
  expect(geometryReport(g).pairs[0]).toMatchObject({planar_mm:50,spatial_mm:130,path_delta_us:null});
  g.drivers[1].diameter_mm=250;
  expect(geometryReport(g).pairs[0].projected_overlap).toBe(true);
  expect(geometryReport(g).over_edge).toEqual([2]);
  expect(placeAt(g.drivers[0],60,"left")).toEqual({x_mm:70,y_mm:140});
});
it("rejects invalid dimensions, partial coordinates and unknown bands",()=>{
  for(const bad of [{height_mm:0},{width_mm:80},{depth_mm:NaN},{mic:{...g.mic!,z_mm:0}},
    {drivers:[{...g.drivers[0],band_id:"missing"}]},{drivers:[{...g.drivers[0],y_mm:NaN}]}])
    expect(()=>validateGeometry({...g,...bad},[a,b])).toThrow();
  expect(B.isDirty()).toBe(false);
});
it("previews, confirms once and never changes DSP, undo and remove go back to the old format",async()=>{
  const orig=raw();
  const r=await call("geometry_preview",{geometry:g});
  expect(r.geometry_report.pairs[0].planar_mm).toBe(50);
  expect((await call("project_get")).geometry).toBeNull();
  expect(B.isDirty()).toBe(false);
  const args={preview_id:r.preview_id,revision:r.revision};
  await expect(call("preview_apply",args)).rejects.toThrow(/read-only/);
  setAccess("edit");
  const p=await call("preview_apply",args);
  expect(ask).toHaveBeenCalledOnce();
  expect(p.geometry).toEqual(g);expect(p.dirty).toBe(true);
  expect(raw().version).toBe(5);expect(raw().bands).toEqual(orig.bands);
  undo();expect(canUndo()).toBe(false);expect(raw()).toEqual(orig);
  redo();expect(state()).toEqual(g);
  const clear=await call("geometry_preview",{geometry:null});
  await call("preview_apply",{preview_id:clear.preview_id,revision:clear.revision});
  expect(raw()).toEqual(orig);
});
it("protects against rejection, invalid fields and a stale preview",async()=>{
  setAccess("edit");
  await expect(call("geometry_preview",{geometry:{...g,delay:1}})).rejects.toThrow();
  const r=await call("geometry_preview",{geometry:g});
  const args={preview_id:r.preview_id,revision:r.revision};
  vi.mocked(ask).mockResolvedValue(false);
  await expect(call("preview_apply",args)).rejects.toThrow(/declined/);
  expect(B.isDirty()).toBe(false);
  B.setAlignmentDelay(a,.002);
  await expect(call("preview_apply",{...args,revision:revision()})).rejects.toThrow(/stale/);
  expect(state()).toBeUndefined();
});
it("loads arrays, tracks band IDs on moves and removal, and clears geometry opening an old project",async()=>{
  const old=raw();
  g.drivers.push({...g.drivers[0],y_mm:500});
  expect(B.applyGeometry(g,B.geometryStamp())).toBe(true);
  const saved=raw();await restoreState(saved,null);
  expect(state()).toEqual(g);
  B.moveBand(0,1);expect(state()).toEqual(g);
  B.removeBand(a);expect(state()?.drivers).toEqual([g.drivers[1]]);
  undo();expect(state()).toEqual(g);
  redo();expect(state()?.drivers).toEqual([g.drivers[1]]);
  await restoreState(old,null);expect(state()).toBeUndefined();
});
it("lays out a second centre by spacing with comma decimals and explicit apply",()=>{
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><GeometryDialog/>,host);
  try {
    const click=(sel:string)=>host.querySelector<HTMLButtonElement>(sel)!.click();
    const write=(el:HTMLInputElement,s:string)=>{el.value=s;el.dispatchEvent(new Event("input",{bubbles:true}))};
    const input=(sel:string,s:string)=>write(host.querySelector<HTMLInputElement>(sel)!,s);
    const dims=host.querySelectorAll<HTMLInputElement>(".geo-dims input");
    write(dims[0],"360");write(dims[1],"820");
    click(".geo-add");input('[aria-label="x 1"]',"180");input('[aria-label="y 1"]',"600");
    click(".geo-add");input(".geo-place input","120,5");click(".geo-position");
    expect(host.querySelector<HTMLInputElement>('[aria-label="y 2"]')!.value).toBe("479.5");
    expect(host.querySelectorAll("svg text")).toHaveLength(2);
    expect(B.isDirty()).toBe(false);
    click(".dlg-btn-primary");
    expect(state()?.drivers.map(d=>d.band_id)).toEqual([a,b]);
    expect(state()?.drivers[1].y_mm).toBe(479.5);
  }finally {dispose();host.remove()}
});

it("keeps real distances while rebasing signed driver and microphone positions",async()=>{
  const {shiftOrigin,heightMetres,withoutBand,geometryPublic}=await import("../lib/geometry");
  const {micFromBaffle}=await import("../lib/fdtd");
  const h=shiftOrigin({...g,side:"R"},1);h.datum!.floor_mm=1000;
  validateGeometry(h,[a,b]);
  expect(h.drivers[0]).toMatchObject({x_mm:-30,y_mm:-40});
  expect(heightMetres(h,h.drivers[0])).toBe(1.04);
  expect(micFromBaffle([1,.7,1.04],h.drivers[0],h.mic!)).toEqual([1,.82,1.04]);
  const swapped=shiftOrigin(h,0);
  expect(swapped.datum?.floor_mm).toBe(1040);
  expect(geometryReport(swapped)).toEqual(geometryReport(g));
  const again=shiftOrigin(swapped,1);
  expect(again).toEqual(h);
  const pair={...h,other:{...swapped,side:"L" as const}};
  const filtered=withoutBand(pair,a)!;
  validateGeometry(filtered,[b]);expect(filtered.datum?.row).toBe(0);
  expect(filtered.other?.datum?.row).toBeUndefined();
  expect(geometryPublic({...pair,other:{...pair.other,photo:{jpeg:"private",corners:[]} as unknown as Geometry["photo"]}})?.other).not.toHaveProperty("photo");
  for(const wrong of [{datum:{row:0}},{datum:{row:1,floor_mm:-1}},{datum:{row:4}},
    {other:h},{mic:{...h.mic!,y_mm:1100}}])expect(()=>validateGeometry({...h,...wrong},[a,b])).toThrow();
});

it("does not let hidden cabinet fields block the wall option or erase valid dimensions",()=>{
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><GeometryDialog/>,host);
  const get=(s:string)=>host.querySelector<HTMLInputElement>(s)!;
  const enter=(s:string,n:string)=>{const el=get(s);el.value=n;el.dispatchEvent(new Event("input",{bubbles:true}))};
  try{
    enter('[aria-label="Ширина"]',"7000");
    enter('[aria-label="Высота"]',"2700");
    enter('[aria-label="Глубина"]',"0");
    expect(get(".dlg-btn-primary").disabled).toBe(true);
    get(".geo-mode input").click();
    expect(get(".dlg-btn-primary").disabled).toBe(false);
    get(".geo-mode input").click();
    expect(get('[aria-label="Глубина"]').value).toBe("0");
    get(".geo-mode input").click();
    get(".dlg-btn-primary").click();
    expect(state()).toMatchObject({in_wall:true,width_mm:7000,height_mm:2700});
    expect(state()?.depth_mm).toBeUndefined();
  }finally{dispose();host.remove()}
});

it("saves an in-wall mount without dimensions, switches sides and restores independent V10 measurements",async()=>{
  const {setupStatus}=await import("../lib/setup");
  const host=document.createElement("div");document.body.append(host);
  let dispose=render(()=><GeometryDialog/>,host);
  const get=(s:string)=>host.querySelector<HTMLInputElement>(s)!;
  const click=(s:string)=>get(s).click();
  const enter=(s:string,n:string)=>{const el=get(s);el.value=n;el.dispatchEvent(new Event("input",{bubbles:true}))};
  try{
    enter(".geo-dims input","580");click(".geo-mode input");
    expect(get(".geo-dims input[aria-label='Ширина']")).toBeNull();
    click(".geo-mode input");expect(get(".geo-dims input").value).toBe("580");
    enter(".geo-dims input","");click(".geo-mode input");click(".dlg-btn-primary");
    expect(state()?.in_wall).toBe(true);expect(state()?.width_mm).toBeUndefined();
    expect(setupStatus(B.appState).suggested_step).toBe(4);
    dispose();dispose=render(()=><GeometryDialog/>,host);
    click(".geo-start button");enter(".geo-floor","1000");
    expect(get('[aria-label="y 1"]').readOnly).toBe(true);
    click(".geo-add");enter('[aria-label="x 2"]',"-150");enter('[aria-label="y 2"]',"-210,5");
    enter('[aria-label="X"]',"5");enter('[aria-label="Y"]',"30");enter('[aria-label="Z"]',"900");
    click(".geo-sides button");click(".geo-start button");enter(".geo-floor","920");
    click(".geo-sides button:last-child");expect(get(".geo-floor").value).toBe("1000");
    expect(get('[aria-label="y 2"]').value).toBe("-210.5");
    click(".dlg-btn-primary");
    const snap=raw();expect(snap.version).toBe(10);
    expect(snap.geometry).toMatchObject({in_wall:true,side:"R",datum:{floor_mm:1000,row:0},mic:{x_mm:5,y_mm:30,z_mm:900},
      other:{side:"L",in_wall:true,datum:{floor_mm:920,row:0}}});
    expect(snap.geometry.other.mic).toBeUndefined();
    undo();expect(state()?.drivers.length).toBe(0);redo();expect(raw()).toEqual(snap);
    await restoreState(snap,null);expect(raw().geometry).toEqual(snap.geometry);
    expect((await call("project_get")).geometry).toEqual(snap.geometry);
    await expect(call("geometry_preview",{geometry:g})).rejects.toThrow(/Studio/);
    expect(raw().geometry).toEqual(snap.geometry);
  }finally{dispose();host.remove()}
});

it("keeps independent reference JPEGs private and shares the measured model diameter across L/R",async()=>{
  const u={maker:"Example",model:"W",diameter_mm:270,protection:{hp:50,slope:24,source:"test"}};
  const d={band_id:a,x_mm:0,y_mm:0,z_mm:0,diameter_mm:270,unit:u};
  const initial:Geometry={in_wall:true,side:"R",reference_jpeg:"testR",datum:{row:0,floor_mm:1000},drivers:[d,{...d,x_mm:400,diameter_mm:272,diameter_custom:true}],
    other:{in_wall:true,side:"L",reference_jpeg:"testL",drivers:[{...d,x_mm:22}]}};
  expect(B.applyGeometry(initial,B.geometryStamp())).toBe(true);
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><GeometryDialog/>,host);
  const get=(s:string)=>host.querySelector<HTMLInputElement>(s)!;
  try{
    const edit=get('[aria-label="diameter 1"]');
    edit.value="275";edit.dispatchEvent(new Event("input",{bubbles:true}));
    expect(get('[aria-label="diameter 2"]').value).toBe("272");
    get(".geo-sides button").click();
    expect(get('[aria-label="diameter 1"]').value).toBe("275");
    expect(get(".geo-reference img").src).toContain("testL");
    get(".geo-sides button:last-child").click();
    get(".dlg-btn-primary").click();
    const snap=raw(); expect(snap.version).toBe(11);
    expect(snap.geometry?.drivers[0]?.unit?.diameter_mm).toBe(275);
    expect(snap.geometry?.other?.drivers[0]?.x_mm).toBe(22);
    await restoreState(snap,null);expect(raw().geometry).toEqual(snap.geometry);
    const visible=await call("project_get");
    expect(visible.geometry.drivers[0].unit.model).toBe("W");
    expect(JSON.stringify(visible.geometry)).not.toContain("reference_jpeg");
    expect(visible.has_photo).toBe(true);
  }finally{dispose();host.remove()}
});
