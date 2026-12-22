// @vitest-environment jsdom
import {afterEach,expect,it,vi} from "vitest";
import {confirm as ask} from "@tauri-apps/plugin-dialog";
import {render} from "solid-js/web";
import {invoke} from "@tauri-apps/api/core";
import PlayerLink from "../PlayerLink";
import {inspectMac,reportedVolume,liveProfile,playerMac,playerTarget,resetPlayer,selectPlayer,setSshHost,
  type MacSnapshot,type AgentReport} from "../../lib/player-link";
import {checkCapture} from "../../lib/rew-capture";
vi.mock("@tauri-apps/plugin-dialog",()=>({confirm:vi.fn()}));
vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn()}));
const mac:MacSnapshot={name:"Test-mini",user:"listener",cpu:"arm64",os:"26.5",token:"a".repeat(64),report:null};
const report:AgentReport={schema:1,build:"b173",Status:{state:"2",active_channels:"8",active_rate:"176400"},
  State:{matrix_profile:""},MatrixGetProfile:{value:""},saved:{enabled:true,channels:"8",matrix:"saved only",unprocessed:[3,4]}};
afterEach(()=>{resetPlayer();vi.resetAllMocks()});
it("checks identity before installing and displays the saved matrix separately",async()=>{
  vi.clearAllMocks();
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><PlayerLink/>,host);
  try{
    expect(invoke).not.toHaveBeenCalled();
    host.querySelectorAll<HTMLButtonElement>(".player-choices button")[2].click();
    setSshHost("test-mini");
    await inspectMac(true);
    expect(invoke).not.toHaveBeenCalled();
    vi.mocked(invoke).mockResolvedValueOnce(mac).mockResolvedValueOnce({...mac,report});
    host.querySelector<HTMLButtonElement>(".player-host button")!.click();
    await vi.waitFor(()=>expect(host.textContent).toContain(mac.name));
    expect(invoke).toHaveBeenCalledWith("hqp_agent",{host:"test-mini",expected:null,install:false});
    host.querySelector<HTMLButtonElement>(".player-install button")!.click();
    await vi.waitFor(()=>expect(host.textContent).toContain("saved only"));
    expect(invoke).toHaveBeenLastCalledWith("hqp_agent",{host:"test-mini",expected:mac.token,install:true});
    expect(host.textContent).toMatch(/не подтверждён|unconfirmed/);
    expect(host.textContent).toContain("3, 4");
    expect(host.querySelector(".player-install")).toBeNull();
    expect(liveProfile({...report,State:{matrix_profile:"A"},MatrixGetProfile:{value:"B"}})).toBe("");
    setSshHost("second");
    expect(host.textContent).not.toContain(mac.name);
  }finally{dispose();host.remove()}
});
it("never falls back to localhost on SSH failure and keeps direct REW independent",async()=>{
  selectPlayer("remote");setSshHost("player");
  vi.mocked(invoke).mockResolvedValueOnce({...mac,report}).mockRejectedValueOnce(Error("offline"));
  await inspectMac();expect(playerMac()?.report).toBeTruthy();
  await inspectMac();expect(playerMac()).toBeUndefined();expect(playerTarget()).toBe("remote");
  vi.mocked(invoke).mockResolvedValueOnce({player:null});
  expect((await checkCapture(4735,"hqp","auto")).player?.matched).toBe(false);
  expect(invoke).toHaveBeenLastCalledWith("rew_capture_check",expect.objectContaining({localPlayer:false,automatic:false}));
  await checkCapture(4735,"direct","auto");
  expect(invoke).toHaveBeenLastCalledWith("rew_capture_check",expect.objectContaining({external:false,automatic:true}));
  selectPlayer("local");
  await checkCapture(4735,"hqp","auto");
  expect(invoke).toHaveBeenLastCalledWith("rew_capture_check",expect.objectContaining({localPlayer:true,automatic:true}));
});
it("rejects invalid names, obsolete results and installation after switching projects",async()=>{
  selectPlayer("remote");setSshHost("-F custom");await inspectMac();expect(invoke).not.toHaveBeenCalled();
  setSshHost("one");
  vi.mocked(invoke).mockResolvedValueOnce(mac);
  const pending=inspectMac();resetPlayer();await pending;
  expect(playerMac()).toBeUndefined();expect(playerTarget()).toBe("external");
  await inspectMac(true);expect(invoke).toHaveBeenCalledTimes(1);
});

it("binds a receipt to this project, routing, sample rate and checked Mac, with MUTE before band selection",async()=>{
  const B=await import("../../stores/bands"),IO=await import("../../lib/project-io");
  const M=await import("../../lib/measurement-package");
  const b=B.createBand(1);
  B.resetAppState({bands:[b],activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:2});
  const project="/test/play.pfproj",home="/Users/player";
  IO.setCurrentProjectPath(project);
  const q={rows:[{id:b.id,label:"A",left:[1],right:[2],hp:300,slope:24}],outputs:2,side:"R" as const,sweep:"R" as const,
    reference:1,reference_hp:300,reference_slope:24,gain:-25};
  expect(B.applyRouting(q,B.geometryStamp())).toBe(true);
  const receipt={token:mac.token,folder:home+"/synced",names:["MUTE","R-01"],hashes:{},outputs:2,channels:[[2]],opposite:[[1]],defaults:[0,1],reference:1,gain:-25,sweep:1};
  M.rememberPackage(project,q,B.exportSampleRate(),receipt);
  const reply=(active:string,verified:boolean)=>vi.mocked(invoke).mockResolvedValueOnce({...mac,report:{...report,home,active,verified,folder:receipt.folder,
    loaded:true,synced:true,State:{state:"0",matrix_profile:active},Status:{state:"0"},MatrixGetProfile:{value:active}}});
  selectPlayer("remote");setSshHost("mini");
  reply("",false);await inspectMac();
  expect(M.currentPackage()).toEqual(receipt);
  expect(await M.checkPackage(1)).toBe(false);
  reply("",true);expect(await M.checkPackage()).toBe(false);
  expect(M.canRecoverMute()).toBe(false);
  expect(await M.checkPackage(0)).toBe(false);
  vi.mocked(invoke).mockResolvedValueOnce({...mac,report:{...report,home,folder:receipt.folder,loaded:true,synced:true,
    canMute:true,State:{state:"0",matrix_profile:""},Status:{state:"0"},MatrixGetProfile:{value:""}}});
  expect(await M.checkPackage()).toBe(false);
  expect(M.canRecoverMute()).toBe(true);
  expect(M.verifiedPackage()).toBeUndefined();
  expect(await M.checkPackage(1)).toBe(false);
  reply("MUTE",true);expect(await M.checkPackage(0)).toBe(true);
  expect(M.canRecoverMute()).toBe(false);
  expect(invoke).toHaveBeenLastCalledWith("hqp_agent",{host:"mini",expected:mac.token,install:false,request:{receipt,select:0,previous:undefined}});
  expect(M.remoteSelected(b.id)).toBe(false);
  reply("R-01",true);expect(await M.checkPackage(1)).toBe(true);
  expect(M.remoteSelected(b.id)).toBe(true);
  expect(invoke).toHaveBeenLastCalledWith("hqp_agent",{host:"mini",expected:mac.token,install:false,request:{receipt,select:1,previous:"MUTE"}});
  IO.setCurrentProjectPath("/other/play.pfproj");expect(M.currentPackage()).toBeUndefined();
  IO.setCurrentProjectPath(project);reply("R-01",false);
  expect(await M.checkPackage()).toBe(false);expect(M.remoteSelected(b.id)).toBe(false);
  const rate=B.exportSampleRate();B.setExportSampleRate(rate===48000?96000:48000);
  expect(M.currentPackage()).toBeUndefined();B.setExportSampleRate(rate);
  B.applyRouting({...q,gain:-30},B.geometryStamp());expect(M.currentPackage()).toBeUndefined();
  IO.setCurrentProjectPath(null);
});

it("reads the local inventory only on request. Selecting a Mac makes no network request",async()=>{
  selectPlayer("remote");
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><PlayerLink setup/>,host);
  try{
    const name="Mac-mini", user="listener";
    const row={name:"Home",host:"mac-mini-1",ip:"192.0.2.1",user,alias:"studio4",reason:null};
    vi.mocked(invoke).mockResolvedValueOnce({stamp:"test",rows:[row,{...row,host:"mac-mini",alias:null,reason:"No SSH"}]});
    expect(invoke).not.toHaveBeenCalled();
    host.querySelectorAll<HTMLButtonElement>(".player-choices button")[3].click();
    await vi.waitFor(()=>expect(host.querySelector(".mac-inventory select")).toBeTruthy());
    const select=host.querySelector<HTMLSelectElement>(".mac-inventory select")!;
    select.value="0";select.dispatchEvent(new Event("change",{bubbles:true}));
    expect(host.querySelector<HTMLInputElement>(".player-host input")!.value).toBe("studio4");
    expect(invoke).toHaveBeenCalledTimes(1);
    vi.mocked(invoke).mockResolvedValueOnce({...mac,name,user:"other"});
    await inspectMac();expect(playerMac()).toBeUndefined();
    vi.mocked(invoke).mockResolvedValueOnce({...mac,name:"unrelated",user});
    await inspectMac();expect(playerMac()).toBeUndefined();
    vi.mocked(invoke).mockResolvedValueOnce({...mac,name,user});
    await inspectMac();expect(playerMac()?.name).toBe(name);
    setSshHost("manual");expect(playerMac()).toBeUndefined();
  }finally{dispose();host.remove()}
});

it("requires two finite matching master volume readings, including zero",()=>{
  const volume=(a?:string,b?:string)=>reportedVolume({...report,Status:{volume:a},State:{volume:b}});
  expect(volume("-37.5","-37.500")).toBe(-37.5);
  expect(volume("0","0.000")).toBe(0);
  expect(volume("-80","-37")).toBeUndefined();
  expect(volume("-37")).toBeUndefined();
  for(const v of [""," ","NaN","Infinity","1e999","-80 dB","0x10"])expect(volume(v,v)).toBeUndefined();
});

it("shows the snapshot before restore and on cancel, never carrying a value into the next report",async()=>{
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><PlayerLink/>,host);
  try{
    selectPlayer("remote");setSshHost("test-mini");
    const read=async(a:string,b:string)=>{
      vi.mocked(invoke).mockResolvedValueOnce({...mac,report:{...report,home:"/Users/listener",
        Status:{state:"0",volume:a},State:{state:"0",volume:b},
        backup:{path:"Backup",sha:"d".repeat(64),matrix:"old",folder:"/prior"}}});
      await inspectMac();
    };
    const banner=()=>host.querySelector(".player-restart-notice")?.textContent;
    await read("-37","-37.0");
    expect(banner()).toMatch(/−37 (дБ|dB)/);
    expect(banner()).toMatch(/выходы|outputs/);
    vi.mocked(ask).mockResolvedValueOnce(false);
    host.querySelector<HTMLButtonElement>(".measurement-controls button.guide-safe")!.click();
    await vi.waitFor(()=>expect(ask).toHaveBeenCalledOnce());
    const prompt=String(vi.mocked(ask).mock.calls[0][0]);
    expect(prompt).toContain("Matrix Pipeline");
    expect(prompt).toContain("−37");
    expect(prompt).toMatch(/очередь|playlist/);
    expect(prompt).not.toMatch(/усилители отключены|amps are disconnected/);
    expect(invoke).toHaveBeenCalledTimes(1);
    await read("-80","-30");
    expect(banner()).not.toContain("−37");
    expect(banner()).toMatch(/не подтверждена|unconfirmed/);
    setSshHost("other");
    expect(banner()).toBeUndefined();
  }finally{dispose();host.remove()}
});
