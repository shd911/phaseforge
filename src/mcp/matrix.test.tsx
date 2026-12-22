// @vitest-environment jsdom
import {beforeEach,expect,it,vi} from "vitest";
import {render} from "solid-js/web";
import {invoke} from "@tauri-apps/api/core";
import {loadProjectFromPath,wizardSession,buildProjectData,newProject,restoreState,resolvePrompt,setCurrentProjectPath} from "../lib/project-io";
import * as B from "../stores/bands";
import * as S from "../stores/studio";
import {undo,redo,clearHistory} from "../stores/history";
import StudioDialogs from "../components/StudioDialogs";
import ProjectNameDialog from "../components/ProjectNameDialog";
import {newRouting,newBands,routing,protection,trustFloor} from "../lib/hqp";
import {rewReferences,protectionFloor} from "../lib/rew";
vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn()}));
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:vi.fn(async()=>true),open:vi.fn(async()=>"/tmp"),save:vi.fn()}));
vi.mock("../lib/toast",()=>({showToast:vi.fn()}));
function draft(){
  const d=newRouting(newBands(3));d.outputs=8;d.reference=7;
  d.rows.forEach((r,i)=>Object.assign(r,{hp:[20,90,900][i],left:["1 3","5","7"][i],right:["2 4","6","8"][i]}));
  return d;
}
beforeEach(()=>{
  vi.resetAllMocks();
  vi.mocked(invoke).mockImplementation(async(cmd)=>cmd==="create_project_folder"?"/tmp/Trial":
    cmd==="hqp_package"?{folder:"/tmp/Trial/HQPlayer/PF-test",names:["Trial · HF"],with_settings:false}:null);
  setCurrentProjectPath("/tmp/Old.pfproj");S.resetStudio();
  B.resetAppState({bands:[B.createBand(1)],activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:2});
  clearHistory();B.setIsDirty(false);
});
async function chooseFolder(host:HTMLElement){
  const choose=host.querySelector<HTMLButtonElement>(".pf-choose-folder")!;
  const create=host.querySelector<HTMLButtonElement>(".pf-location-dialog .dlg-btn-primary")!;
  expect(create.disabled).toBe(true);choose.click();
  await vi.waitFor(()=>expect(create.disabled).toBe(false));
  create.click();
  await vi.waitFor(()=>expect(host.querySelector(".matrix-grid")).toBeTruthy());
}
it("routes speaker arrays but refuses aliased signal/reference, duplicate channels, missing HP or invalid ref",()=>{
  const q=routing(draft(),48000);expect(q.rows[0].right).toEqual([2,4]);expect(q.reference_hp).toBe(900);
  const d=draft();d.reference=8;expect(()=>routing(d,48000)).toThrow();
  d.reference=7;d.rows[1].right="4";expect(()=>routing(d,48000)).toThrow();
  d.rows[1].right="6";d.rows[2].hp=0;expect(()=>routing(d,48000)).toThrow();
  expect(()=>routing(newRouting(newBands(3)),48000)).toThrow();
  d.rows[2].hp=900;d.rows[2].left="";expect(()=>routing(d,48000)).toThrow();
  d.reference_hp=1000;expect(routing(d,48000).reference_hp).toBe(1000);
});
it("gets a fresh routing prompt before project creation and supports deferral",async()=>{
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><ProjectNameDialog/>,host);
  const start=async()=>{
    const pending=newProject();
    await vi.waitFor(()=>expect(host.querySelector("#pn-name")).toBeTruthy());
    const e=host.querySelector<HTMLInputElement>("#pn-name")!;e.value="Trial";e.dispatchEvent(new Event("input",{bubbles:true}));
    host.querySelector<HTMLButtonElement>(".dlg-btn-primary")!.click();
    await chooseFolder(host);
    expect(host.querySelector<HTMLInputElement>('[aria-label="L 1"]')?.value).toBe("");
    expect(host.querySelector<HTMLButtonElement>(".dlg-btn-primary")!.disabled).toBe(true);
    host.querySelectorAll<HTMLButtonElement>(".matrix-tabs button")[1].click();
    host.querySelector<HTMLButtonElement>(".dlg-btn-primary")!.click();
    await pending;
    expect(B.appState.hqp).toBeUndefined();expect(S.playback()).toBe("direct");
  };
  try{await start();S.resetStudio();await start()}
  finally{dispose();host.remove()}
});
it("creates a complete v7 project, stages XML and WAV until confirmation, survives restore and undo",async()=>{
  const pending=newProject();await Promise.resolve();
  resolvePrompt({name:"Trial",bandCount:3,guide:true,hqp:routing(draft(),48000),labels:["LF","MF","HF"]});
  await pending;
  expect(S.matrixWizard()).toBe(true);
  const data=JSON.parse(JSON.stringify(buildProjectData()));
  expect(data.version).toBe(7);
  expect(data.hqp.rows.map((r:any)=>r.id)).toEqual(data.bands.map((b:any)=>b.id));
  expect(data.bands[2].name).toBe("HF");
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><StudioDialogs/>,host);
  const btn=()=>host.querySelector<HTMLButtonElement>(".dlg-btn-primary")!;
  const writes=()=>vi.mocked(invoke).mock.calls.filter(x=>x[0]==="hqp_package");
  try{
    const next=async(selector:string)=>vi.waitFor(()=>{
      const candidates=host.querySelectorAll(".matrix-dlg .guide-current");
      expect(candidates).toHaveLength(1);
      expect(candidates[0].matches(selector)).toBe(true);
      expect(host.querySelector(".guide-hint [role=status]")!.textContent).toBe(candidates[0].getAttribute("data-next-action"));
    });
    await vi.waitFor(()=>expect(btn().disabled).toBe(false));
    await next(".dlg-btn-primary");
    const hp=host.querySelector<HTMLInputElement>('[aria-label="HP 2"]')!;
    const change=(value:string)=>{hp.value=value;hp.dispatchEvent(new Event("input",{bubbles:true}))};
    hp.focus();change("");
    await next('[aria-label="HP 2"]');
    expect(btn().disabled).toBe(true);
    change("90");await next(".dlg-btn-primary");
    expect(document.activeElement).toBe(hp);
    expect(writes()).toHaveLength(0);
    btn().click();expect(btn().disabled).toBe(true);
    await next(".studio-check");
    expect(host.textContent).toContain("Trial · НЧ");
    expect(writes()).toHaveLength(0);
    host.querySelector<HTMLInputElement>(".matrix-dlg .studio-check input")!.click();
    await next(".dlg-btn-primary");
    btn().click();await vi.waitFor(()=>expect(host.textContent).toContain("PF-test"));
    expect(writes()).toHaveLength(1);
    expect((writes()[0][1] as any).data.playback).toBeUndefined();
    expect(vi.mocked(invoke).mock.calls.some(c=>c[0].startsWith("rew_"))).toBe(false);
  }finally{dispose();host.remove();S.resetStudio()}
  await restoreState(data,null);
  expect(B.appState.hqp?.reference).toBe(7);
  B.addBand();expect(B.appState.hqp).toBeUndefined();
  undo();expect(B.appState.hqp?.reference).toBe(7);redo();expect(B.appState.hqp).toBeUndefined();
});
it("bounds primary and PEQ support by the same digital HP transfer",()=>{
  const q=routing(draft(),48000),p=protection("trial",q,q.rows[2],48000);
  const f=trustFloor(p);
  expect(20*Math.log10(1+(Math.tan(Math.PI*900/48000)/Math.tan(Math.PI*f/48000))**4)).toBeCloseTo(1,8);
  const t={info:{studioCapture:{protection:p}},measurement:{name:"hf",freq:[5,20000],magnitude:[-50,0]}};
  const b={rew:[{...t,role:"primary"},{...t,role:"support"}]} as unknown as B.BandState;
  expect(protectionFloor(b)).toBe(f);
  expect(rewReferences(b)[0].low).toBe(f);
});
it("offers template on reopen, allows routing review but warns on an XML mismatch and keeps XML out of the project JSON",async()=>{
  const copy={name:"Original.xml",xml:"<hqplayer/>",outputs:8};
  vi.mocked(invoke).mockImplementation(async cmd=>cmd==="hqp_template_load"?copy:null);
  const band=B.appState.bands[0];
  const d=newRouting([band]);d.outputs=8;d.reference=7;d.reference_hp=900;
  Object.assign(d.rows[0],{hp:60,left:"1",right:"2"});
  expect(B.applyRouting(routing(d,48000),B.geometryStamp())).toBe(true);
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><StudioDialogs/>,host);
  try{
    S.openMatrixWizard(true);
    await vi.waitFor(()=>expect(host.textContent).toContain(copy.name));
    const btn=()=>host.querySelector<HTMLButtonElement>(".dlg-btn-primary")!;
    expect(btn().disabled).toBe(false);
    const count=host.querySelector<HTMLInputElement>(".matrix-facts input")!;
    count.value="12";count.dispatchEvent(new Event("input",{bubbles:true}));
    expect(btn().disabled).toBe(false);
    expect(host.textContent).toMatch(/отличается от шаблона|differs from template/);
    host.querySelectorAll<HTMLButtonElement>(".matrix-export button")[0].click();
    expect(btn().disabled).toBe(false);
    count.value="6";count.dispatchEvent(new Event("input",{bubbles:true}));
    expect(btn().disabled).toBe(true); // reference is still on output 7
    S.openMatrixWizard(false);S.openMatrixWizard(true);
    await vi.waitFor(()=>expect(host.textContent).toContain(copy.name));
    btn().click();expect(host.textContent).toContain("settings-with-profiles.xml");
    expect(JSON.stringify(buildProjectData())).not.toContain(copy.xml);
    expect(vi.mocked(invoke).mock.calls.every(([cmd])=>cmd==="hqp_template_load"||cmd==="measurement_asset")).toBe(true);
  }finally{dispose();host.remove();S.resetStudio()}
});
it("imports a reviewed routing note with no MCP, HQPlayer package, or sweep",async()=>{
  const xml='<hqplayer><engine channels="6"><matrix name="previous" enabled="1"><pipeline channel="4" source="0" mixdown="4" process="a.wav"/><pipeline channel="5" source="1" mixdown="5" process="a.wav"/></matrix></engine></hqplayer>';
  vi.mocked(invoke).mockClear().mockImplementation(async cmd=>cmd==="hqp_template_load"?{name:"settings.xml",xml}:cmd==="create_project_folder"?"/tmp/Demo":null);
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><ProjectNameDialog/>,host);
  const click=(s:string)=>host.querySelector<HTMLButtonElement>(s)!.click();
  try{
    const pending=newProject();
    await vi.waitFor(()=>expect(host.querySelector("#pn-name")).toBeTruthy());
    const e=host.querySelector<HTMLInputElement>("#pn-name")!;e.value="Demo";e.dispatchEvent(new Event("input",{bubbles:true}));
    click(".dlg-btn-primary");
    await chooseFolder(host);
    host.querySelectorAll<HTMLButtonElement>(".hqp-import button")[1].click();
    await vi.waitFor(()=>expect(host.querySelector(".route-pick select")).toBeTruthy());
    const input=host.querySelector<HTMLSelectElement>(".route-pick select")!;
    input.value="0";input.dispatchEvent(new Event("change",{bubbles:true}));
    const dac=host.querySelector<HTMLInputElement>(".matrix-facts input")!;
    expect(dac.value).toBe("");
    expect(host.querySelector<HTMLInputElement>('[aria-label="L 1"]')!.value).toBe("5");
    dac.value="4";dac.dispatchEvent(new Event("input",{bubbles:true}));
    expect(host.querySelector<HTMLButtonElement>(".studio-foot .dlg-btn-primary")!.disabled).toBe(true);
    dac.value="16";dac.dispatchEvent(new Event("input",{bubbles:true}));
    expect(host.querySelector<HTMLInputElement>('[aria-label="L 1"]')!.value).toBe("5");
    expect(host.querySelector<HTMLInputElement>(".studio-check input")!.checked).toBe(true);
    click(".studio-foot .dlg-btn-primary");
    await pending;
    const cmds=vi.mocked(invoke).mock.calls;
    const note=cmds.find(([n])=>n==="save_output_plan")?.[1] as any;
    expect(note.plan.outputs).toBe(16);
    expect(note.plan.rows[0].id).toBe(B.appState.bands[0].id);
    expect(note.plan.rows[0].right).toEqual([6]);
    expect(B.appState.hqp).toBeUndefined();
    expect(cmds.some(([n])=>/^(mcp_|rew_|hqp_package)/.test(n))).toBe(false);
    expect(JSON.stringify(note)).not.toContain("a.wav");
  }finally{dispose();host.remove();S.resetStudio()}
});

it("saves a real draft before routing, resumes via Recents and never creates a second folder",async()=>{
  let disk:any;
  vi.mocked(invoke).mockImplementation(async(cmd,args:any)=>{
    if(cmd==="create_project_folder")return "/tmp/Trial";
    if(cmd==="save_project")disk=JSON.parse(JSON.stringify(args.project));
    if(cmd==="load_project")return JSON.parse(JSON.stringify(disk));
    return null;
  });
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><ProjectNameDialog/>,host);
  const control=(s:string)=>host.querySelector<HTMLInputElement>(s)!;
  const enter=(s:string,value:string)=>{
    const el=control(s);el.value=value;el.dispatchEvent(new Event("input",{bubbles:true}));
  };
  try{
    const pending=newProject();
    await vi.waitFor(()=>expect(control("#pn-name")).toBeTruthy());
    enter("#pn-name","Trial");control(".dlg-btn-primary").click();
    expect(disk).toBeUndefined();
    expect(control(".pf-destination").textContent).toContain("Trial.pfproj");
    await chooseFolder(host);
    expect(disk.setup_draft.routing.rows).toHaveLength(2);
    enter(".matrix-facts input","8");enter('[aria-label="L 1"]',"5");
    const rate=control(".matrix-tabs select");rate.value="176400";rate.dispatchEvent(new Event("change",{bubbles:true}));
    control(".matrix-dlg .studio-foot button").click();
    await pending;
    expect(disk.setup_draft.routing.outputs).toBe(8);
    expect(disk.hqp).toBeUndefined();
    await loadProjectFromPath("/tmp/Trial/Trial.pfproj");
    await vi.waitFor(()=>expect(control(".matrix-grid")).toBeTruthy());
    expect(control(".matrix-tabs select").value).toBe("176400");
    expect(control('[aria-label="L 1"]').value).toBe("5");
    host.querySelectorAll<HTMLButtonElement>(".matrix-tabs button")[1].click();
    control(".matrix-dlg .studio-foot .dlg-btn-primary").click();
    await vi.waitFor(()=>expect(wizardSession()).toBeUndefined());
    expect(disk.setup_draft).toBeUndefined();
    expect(disk.export_sample_rate).toBe(176400);
    expect(vi.mocked(invoke).mock.calls.filter(([n])=>n==="create_project_folder")).toHaveLength(1);
  }finally{dispose();host.remove();S.resetStudio()}
});

it("keeps the physical DAC count across XML import and exposes pending settings separately from active MCP settings",async()=>{
  const {project}=await import("./model");
  const {flushWizard}=await import("../lib/project-io");
  const xml='<hqplayer><engine channels="8"><defaults samplerate="176400" bitrate="11289600"/><matrix enabled="1">'+
    '<pipeline channel="4" source="0" process="Bass_176400_131072_Blackman.wav"/>'+
    '<pipeline channel="5" source="1" process="Bass_176400_131072_Blackman.wav"/></matrix></engine></hqplayer>';
  let saved:any;
  vi.mocked(invoke).mockImplementation(async(cmd,args:any)=>{
    if(cmd==="create_project_folder")return "/tmp/Trial";
    if(cmd==="save_project")saved=JSON.parse(JSON.stringify(args.project));
    if(cmd==="load_project")return {...saved,setup_draft:Object.fromEntries(Object.entries(saved.setup_draft).reverse())};
    return null;
  });
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><ProjectNameDialog/>,host);
  const control=(s:string)=>host.querySelector<HTMLInputElement>(s)!;
  function enter(selector:string,value:string){
    const input=control(selector);input.value=value;input.dispatchEvent(new Event("input",{bubbles:true}));
  }
  try{
    const pending=newProject();
    await vi.waitFor(()=>expect(control("#pn-name")).toBeTruthy());
    enter("#pn-name","Trial");control(".dlg-btn-primary").click();await chooseFolder(host);
    expect(project().setup_draft?.outputs).toBeNull();
    enter(".matrix-facts input","8");
    const f=control('.hqp-import input[type="file"]');
    Object.defineProperty(f,"files",{value:[{name:"test.xml",size:xml.length,text:async()=>xml}]});
    f.dispatchEvent(new Event("change",{bubbles:true}));
    await vi.waitFor(()=>expect(control(".matrix-tabs select").value).toBe("176400"));
    expect(control(".matrix-facts input").value).toBe("8");
    expect(await flushWizard()).toBe(true);
    const draft=project().setup_draft;
    expect(draft).toMatchObject({outputs:8,sample_rate:176400,rate_source:"xml",note_only:true,save_status:"saved"});
    expect(draft!.rows[0]).toMatchObject({left:"5",right:"6"});
    expect(saved.setup_draft.routing.outputs).toBe(8);
    expect(saved.setup_draft.rate).toBe(176400);
    expect(project().settings.sample_rate).toBe(saved.export_sample_rate);
    expect(project().hqp).toBeNull();
    expect(JSON.stringify(draft)).not.toMatch(/\.xml|\.wav|\/tmp/);
    control(".matrix-dlg .studio-foot button").click();await pending;
    expect(project().setup_draft).toBeNull();
    await loadProjectFromPath("/tmp/Trial/Trial.pfproj");
    await vi.waitFor(()=>expect(control(".matrix-grid")).toBeTruthy());
    expect(project().setup_draft).toEqual(draft);
    control(".matrix-dlg .studio-foot .dlg-btn-primary").click();
    await vi.waitFor(()=>expect(wizardSession()).toBeUndefined());
    expect(saved.export_sample_rate).toBe(176400);
    expect(project().setup_draft).toBeNull();
  }finally{dispose();host.remove();S.resetStudio()}
});
