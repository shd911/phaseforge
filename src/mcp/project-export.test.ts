// @vitest-environment jsdom
import {diskFixture} from "./disk-fixture.mjs";
import {createRoot} from "solid-js";
import {phaseRequest,displayRequest,bindPlot} from "../lib/plot-controls";
import {it,vi,expect} from "vitest";
import {execute} from "./checked-execute";
import {revision,setAccess} from "./model";
import {open} from "@tauri-apps/plugin-dialog";
import {promptVisible,resolvePrompt,setProjectDir,setProjectName,setCurrentProjectPath} from "../lib/project-io";
import {register,grant} from "./clients";
import * as B from "../stores/bands";
vi.mock("../lib/auto-align",async original=>({...await original<typeof import("../lib/auto-align")>(),
  computeAutoAlign:async(bs:B.BandState[])=>({delays:Object.fromEntries(bs.map((b,i)=>[b.id,i*.0001]))})}));
vi.mock("../stores/peq-optimize",async original=>({...await original<typeof import("../stores/peq-optimize")>(),
  previewPeq:async(bs:B.BandState[])=>({errors:[],rows:bs.map(b=>({id:b.id,old:[],bands:[],result:{max_error_db:1,iterations:1}}))})}));
vi.mock("../lib/phase-preview",async original=>{
  const base=await original<typeof import("../lib/phase-preview")>();
  return {...base,phasePreview:async()=>({hz:1000,key:base.editStamp(),limit:false,errors:[],removed:false,frequencies:[1000],
    items:[{label:"test",edits:B.appState.bands.slice(0,2).map(base.asEdit),report:{rms:0,loss:0,gd:0,sum:0,pre:[],curves:[],neighbor:0,unknown:false}}]})};
});
const {ipc,useNative}=vi.hoisted(()=>({ipc:vi.fn(),useNative:{value:false}}));
vi.mock("@tauri-apps/api/core",()=>({invoke:ipc}));
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:async()=>true,open:vi.fn(),save:vi.fn()}));
vi.mock("../lib/toast",()=>({showToast:vi.fn()}));
vi.mock("../lib/band-evaluator",async original=>({...await original<typeof import("../lib/band-evaluator")>(),
  evaluateBandFull:async(req:import("../lib/band-evaluator").BandEvalRequest)=>{
    if(useNative.value)return (await import("../lib/band-evaluator/evaluate")).evaluateBandFull(req);
    const fir=req.fir!;
    const impulse=new Array(fir.taps).fill(0);impulse[fir.taps/2]=1;
    return {freq:[300],targetMag:[0],peqMag:[0],fir:{...fir,impulse,realizedMag:[0],normDb:0,wavDelaySamples:fir.taps/2,route:"iir",peakBoostDb:0,warnings:[]}};
  }}));
it.skipIf(!(globalThis as any).process.env.PF_TEST_DISK)("persists a native project, reopens an edited band and verifies each WAV sample and hash",async()=>{
  const disk=await diskFixture();
  try{
    useNative.value=true;
    const peer="disk-client",base=disk.root+"/base";
    const call=(name:string,args:Record<string,unknown>={})=>execute({peer,client:"fixture",name,args,ticket:6,deadline:Date.now()+60000});
    const edit=(name:string,args:Record<string,unknown>={})=>call(name,{revision:revision(),...args});
    setAccess("edit");register(peer,"fixture");grant(peer,"engineer");
    setCurrentProjectPath(base+"/base.pfproj");setProjectDir(base);setProjectName("base");B.setIsDirty(false);
    let recent="";
    const uuid="12345678-0000-4000-8000-000000000001",mic_mm={x_mm:0,y_mm:0,z_mm:800};
    const studioCapture={route:"direct",mode:"auto",reference:"Acoustic",offset:0,input:"mic",mic:1,
      output:"DAC",channel:"R",refChannel:"L",rate:48000,side:"R",mic_mm,direct_hp_hz:100,level:"-35 dBFS"};
    const sample={uuid,role:"primary",info:{uuid,title:"test",timeOfIRPeakSeconds:.002,studioCapture},
      ir:{available:true,startTime:-.015,timingReference:"Acoustic",sampleRate:48000},
      measurement:{name:"test",sample_rate:48000,source_path:null,freq:[25,50,100,200,400,800,1600,3200],
        phase:[1,2,3,4,5,-179,179,8],magnitude:[80,80,83,82,83,84,82,80],metadata:{date:null,notes:null,mic:null,smoothing:null}}};
    ipc.mockImplementation(async (cmd,args)=>{
      if(cmd==="mcp_pending")return true;
      if(cmd==="rew_trace"&&args.uuid===uuid)return sample;
      if(cmd==="rew_list")return {version:"5.40",port:4735,measurements:[sample.info]};
      if(cmd==="add_recent_project"){recent=args.path;return}
      if(cmd==="load_recent_projects")return [recent];
      if(cmd==="ensure_dir")return;
      if(cmd==="list_snapshots")return [];
      return disk.call(cmd,args);
    });
    await edit("project_create",{name:"test",band_count:3,route:"direct",labels:["LF","MF","HF"]});
    const band_id=(await call("project_get")).bands[0].id;
    await edit("settings_edit",{sample_rate:48000});
    await edit("bands_edit",{edits:[{band_id,delay_ms:1.25}]});
    const ids=(await call("project_get")).bands.map((x:any)=>x.id);
    const hp=(args:object)=>edit("crossover_edit",{band_id:ids[2],side:"hp",...args});
    await edit("crossover_edit",{band_id:ids[1],side:"lp",filter_type:"Custom",q:.707,order:4,freq_hz:1000,linear_phase:true});
    await hp({linked:true,complementary:true});
    const target=async()=> (await call("response",{band_ids:[ids[2]],curve:"target",frequencies_hz:[500,1000,8000]})).magnitude_db;
    for (const [filter_type,db] of [["Bessel",-13.41],["Butterworth",-24.10]] as const){
      await hp({filter_type});
      const [low,mid,high]=await target();
      expect(low-high).toBeCloseTo(db,1);
      expect(mid-high).toBeCloseTo(-3.01,1);
      if(filter_type==="Bessel"){
        await hp({filter_type:"Custom",q:.707});
        await hp({complementary:true});
      }
    }
    await edit("project_save");
    const {recent_id}=(await call("project_recent")).recent[0];
    expect((await edit("project_open",{recent_id})).bands[0]).toMatchObject({id:band_id,delay_ms:1.25});
    expect((await call("fir_read",{band_id:ids[2],limit:16})).samples).toHaveLength(16);
    expect((await call("ring_report",{band_id:ids[2]})).hp).toBeTruthy();
    expect((await call("impulse",{band_ids:[ids[2]],curve:"target",limit:16})).impulse).toHaveLength(16);
    const view=await call("export_review");
    expect(view.rows).toHaveLength(3);
    const saved=await edit("export_wav");
    expect((await edit("export_target_txt",{band_id})).points).toBe(512);
    expect(disk.digests).toHaveLength(3);
    const [low,mid,high]=disk.spectra[2];
    console.log("Butterworth 4 WAV relative dB",low-high,mid-high);
    expect(Math.abs(high)).toBeLessThan(.2);
    expect(Math.abs(low-high+24.10)).toBeLessThan(.2);
    expect(Math.abs(mid-high+3.01)).toBeLessThan(.2);
    expect(saved.summary.rows.map((r:any)=>r.verified_sha256)).toEqual(disk.digests);
    expect(new Set(disk.digests).size).toBe(3);
    // Remove the lower edge of the middle band for an isolated LP + (1 − LP) pair.
    await edit("crossover_edit",{band_id:ids[1],side:"hp",remove:true,linked:false});
    await hp({filter_type:"Custom",q:.707,order:4,linear_phase:true});
    await hp({complementary:true});
    const ideal = await call("response",{band_ids:ids.slice(1),curve:"target",frequencies_hz:[500,1000,8000]});
    expect(ideal.reference).toContain("Coherent ideal sum");
    expect(ideal.reference).not.toContain("corrected");
    await edit("export_wav",{band_ids:ids.slice(1)});
    const pair=disk.complex.slice(-2);
    const sum=pair[0].map((v,i)=>Math.hypot(v.re+pair[1][i].re,v.im+pair[1][i].im));
    console.log("LP + 1−H WAV amplitude",sum,disk.spectra.slice(-2));
    expect(sum.every(x=>Math.abs(x-1)<.02)).toBe(true);
    await hp({filter_type:"Bessel"});
    await edit("settings_edit",{sample_rate:96000});
    await edit("export_wav",{band_ids:[ids[2]]});
    const [bl,bm,bh]=disk.spectra.at(-1)!;
    console.log("Bessel WAV dB",bl,bm,bh);
    expect(Math.abs(bl+13.41)).toBeLessThan(.2);
    expect(Math.abs(bm+3.01)).toBeLessThan(.2);
    expect(Math.abs(bh)).toBeLessThan(.2);
    await edit("settings_edit",{sample_rate:48000});
    const geometry={side:"R",in_wall:true,datum:{row:0,floor_mm:1200},mic:mic_mm,
      drivers:[{band_id,x_mm:0,y_mm:0,z_mm:0,diameter_mm:32}]};
    const g=await call("speaker_preview",{geometry});
    await edit("preview_apply",{preview_id:g.preview_id});
    const r=await call("rew_preview",{assignments:[{band_id,traces:[{uuid,role:"primary",distance_cm:80}]}]});
    await edit("preview_apply",{preview_id:r.preview_id});
    await edit("project_save");
    const last=(await call("project_recent")).recent[0];
    expect((await edit("project_open",{recent_id:last.recent_id})).geometry.mic).toEqual(mic_mm);
    const savedTrace=(await call("rew_saved")).bands[0].traces[0];
    expect(savedTrace.uuid).toBe(uuid);
    expect(savedTrace.info.studioCapture).toMatchObject(studioCapture);
    expect(savedTrace.ir.timingReference).toBe("Acoustic");
    // Remove the right band with 1-H active on the surviving left LP.
    await hp({filter_type:"Custom",freq_hz:3333,q:.707,linear_phase:true});
    await edit("crossover_edit",{band_id:ids[1],side:"lp",complementary:true});
    await edit("band_remove",{band_id:ids[2]});
    await edit("project_save");
    const reopened=await edit("project_open",{recent_id:last.recent_id});
    expect(reopened.bands[1].target.low_pass).toMatchObject({freq_hz:3333,filter_type:"Custom",q:.707,complementary:false});
    const surviving=await call("response",{band_ids:[ids[1]],curve:"target",frequencies_hz:[1000,3333,8000]});
    await edit("export_wav",{band_ids:[ids[1]]});
    const [,pass,stop]=disk.spectra.at(-1)!;
    console.log("Detached LP after reopening",surviving.magnitude_db,pass,stop);
    expect(stop-pass).toBeLessThan(-25);
    expect(Math.abs(stop-pass-(surviving.magnitude_db[2]-surviving.magnitude_db[0]))).toBeLessThan(.25);
    // Mirror case: remove the left member and leave exactly one HP.
    await edit("crossover_edit",{band_id:ids[1],side:"lp",remove:true});
    await edit("crossover_edit",{band_id:ids[0],side:"lp",linked:false,filter_type:"Custom",freq_hz:3333,q:.707,order:4,linear_phase:true});
    await edit("crossover_edit",{band_id:ids[1],side:"hp",linked:true,complementary:true});
    await edit("band_remove",{band_id:ids[0]});
    await edit("project_save");
    const alone=await edit("project_open",{recent_id:last.recent_id});
    expect(alone.bands).toHaveLength(1);
    expect(alone.bands[0].target.high_pass).toMatchObject({freq_hz:3333,filter_type:"Custom",q:.707,complementary:false});
    const highTarget=await call("response",{band_ids:[ids[1]],curve:"target",frequencies_hz:[1000,3333,8000]});
    await edit("export_wav",{band_ids:[ids[1]]});
    const [,below,above]=disk.spectra.at(-1)!;
    console.log("Detached HP after reopening",highTarget.magnitude_db,below,above);
    expect(below-above).toBeLessThan(-35);
    expect(Math.abs(below-above-(highTarget.magnitude_db[0]-highTarget.magnitude_db[2]))).toBeLessThan(.25);
    // Native save/open and DSP, isolated from any live project.
    const bands=[1,2,3].map(B.createBand);
    const f=(freq_hz:number)=>({freq_hz,filter_type:"LinkwitzRiley" as const,order:4,linear_phase:true,shape:null,q:null});
    bands.forEach(b=>b.targetEnabled=true);
    bands[0].target.low_pass={...f(300),complementary:true};bands[1].target.high_pass=f(300);
    bands[1].target.low_pass=f(3000);bands[2].target.high_pass=f(3000);
    bands[0].linkedToNext=bands[1].linkedToNext=true;
    B.resetAppState({bands,activeBandId:bands[1].id,nextBandNum:4,showMag:true,showPhase:true,showTarget:true});
    B.markDirty();await edit("project_save");
    const saves=()=>ipc.mock.calls.filter(([cmd])=>cmd==="save_project").length;
    const count=saves();
    const reload=()=>edit("project_open",{recent_id:last.recent_id});
    const legacy=await reload();
    expect(legacy.bands[0].target.low_pass.complementary).toBe(true);expect(legacy.dirty).toBe(false);
    expect((await call("project_get")).complement_issues).toHaveLength(1);
    await edit("crossover_repair");expect(saves()).toBe(count);
    await edit("project_save");await reload();
    expect((await call("project_get")).complement_issues).toEqual([]);
    await edit("band_remove",{band_id:bands[1].id});
    await edit("project_save");const joined=await reload();
    expect(joined.bands[0].target.low_pass.freq_hz).toBe(3000);
    expect(joined.bands[1].target.high_pass.freq_hz).toBe(3000);
    const joinedSum=await call("response",{band_ids:joined.bands.map((x:any)=>x.id),curve:"target",frequencies_hz:[100,300,600,1000,2000,3000,6000,12000]});
    expect(Math.max(...joinedSum.magnitude_db.map(Math.abs))).toBeLessThan(.01);
  }finally{useNative.value=false;await disk.close()}
},30000);
it("creates a sibling, edits, saves, reviews and verifies export through the command dispatcher",async()=>{
  const peer="project-client",folder="/tmp/fixtures/test";
  const command=(name:string,args:Record<string,unknown>={})=>execute({peer,client:"fixture",name,args,ticket:5,deadline:Date.now()+60000});
  const edit=(name:string,args:Record<string,unknown>={})=>command(name,{revision:revision(),...args});
  setAccess("edit");register(peer,"fixture");grant(peer,"engineer");
  setCurrentProjectPath("/tmp/fixtures/base/base.pfproj");setProjectDir("/tmp/fixtures/base");setProjectName("base");B.setIsDirty(false);
  const writes:string[]=[];
  const snapshots:any[]=[];
  let digest="a".repeat(64);
  ipc.mockImplementation(async (cmd,args)=>{
    if(cmd==="list_snapshots")return snapshots.map(s=>s.entry);
    if(cmd==="create_snapshot"){
      const entry={id:"snap-"+snapshots.length,ts:new Date().toISOString(),description:args.description,app_version:args.appVersion};
      snapshots.push({entry,project:JSON.parse(JSON.stringify(args.project))});return entry;
    }
    if(cmd==="load_snapshot")return snapshots.find(s=>s.entry.id===args.id).project;
    if(cmd==="validate_room")return;
    if(cmd==="load_project")return snapshots[0].project;
    if(cmd==="copy_into_project_unique")return "test.txt";
    if(cmd==="import_measurement")return {name:"imported",freq:[20,40,80],magnitude:[0,1,-1]};
    if(cmd==="analyze_measurement")return {timestamp:1};
    if(cmd==="load_recent_projects")return [folder+"/test.pfproj"];
    if(cmd==="project_measurement")return {measurement:{name:"sample",freq:[20,40,80],magnitude:[0,1,-1],phase:[0,1,-1]},warnings:[]};
    if(cmd==="project_files")return {relative:"BEM/data.csv",bytes:512};
    if(cmd==="project_text")return "Hz,angle_deg,P_dB,P_phase_deg\n1000,0,0,0\n2000,0,-2,1\n";
    if(cmd==="preview_baffle_step")return {freq:[100,200],correction_db:[0,1],f3_hz:120,edge_frequencies:[100,200,300,400]};
    if(cmd==="mcp_pending")return true;
    if(cmd==="create_project_folder")return args.parentDir+"/"+args.projectName;
    if(cmd==="mcp_export_dir")return args.projectDir+"/export/Studio-123";
    if(cmd==="export_fir_wav"){writes.push(args.path);return digest}
    if(cmd==="check_path_exists")return false;
    if(cmd==="save_project"){expect(args.path).toBe(folder+"/test.pfproj");return}
    if(cmd==="add_recent_project"||cmd==="ensure_dir")return;
    throw Error("Unexpected "+cmd);
  });
  await edit("project_create",{name:"test",band_count:3,route:"direct",labels:["LF","MF","HF"]});
  const project=await command("project_get");
  expect(project.bands.length).toBe(3);
  expect((await command("studio_events")).events).toBeInstanceOf(Array);
  expect((await command("editor_get")).drafts).toBeDefined();
  await edit("guide_step",{step:5});
  expect((await command("guide_get")).guide.step).toBe(5);
  await edit("guide_close");
  const withNew=await edit("band_add",{name:"temporary"});
  const added=withNew.bands.find((b:any)=>b.name==="temporary").id;
  expect((await edit("band_move",{band_id:added,index:0})).bands[0].id).toBe(added);
  expect((await edit("band_remove",{band_id:added})).bands.length).toBe(3);
  const band_id=project.bands[0].id;
  await edit("studio_view",{band_id,tab:"freq"});
  expect((await edit("settings_edit",{sample_rate:48000})).settings.sample_rate).toBe(48000);
  const room={size:[4,5,2.7],source:[1,.6,1],mic:[1.8,3.4,1.2],alpha:[.15,.15,.15,.15,.15,.15],limit_hz:200};
  const roomDraft=await command("room_preview",{room});
  expect((await edit("preview_apply",{preview_id:roomDraft.preview_id})).room.size).toEqual(room.size);
  let axis=false,snapshotsCount=0,phaseAxis={min:-180,max:180};
  const dispose=createRoot(stop=>{
    bindPlot({get:()=>({band:band_id,tab:"freq",legend:[],snapshots:snapshotsCount,phase_bounds:phaseAxis,display:{axis_tools:axis}}),
      apply:a=>{if(a.action==="display"&&displayRequest(a,"freq",false)==="axis_tools")axis=a.visible!;phaseAxis=phaseRequest(a,"freq")??phaseAxis;if(a.action==="snapshot")snapshotsCount++}});
    return stop;
  });
  try{
    expect((await command("plot_get")).plot.band).toBe(band_id);
    const display={tab:"freq",band_id,action:"display",control:"axis_tools",visible:true};
    expect((await edit("plot_edit",display)).plot.display.axis_tools).toBe(true);
    await expect(edit("plot_edit",{...display,control:"sum_auto"})).rejects.toThrow();
    const zoom={tab:"freq",band_id,action:"zoom",phase_bounds:{min:-55,max:75}};
    await edit("plot_edit",zoom);
    await expect(edit("plot_edit",{...zoom,phase_bounds:{min:0,max:9}})).rejects.toThrow();
    expect((await command("plot_get")).plot.phase_bounds).toEqual(zoom.phase_bounds);
    expect((await edit("plot_edit",{tab:"freq",band_id,action:"snapshot"})).plot.snapshots).toBe(1);
  }finally{dispose()}
  const {version}=await edit("version_create",{description:"before delay"});
  expect((await command("versions_list")).versions[0].id).toBe(version.id);
  await edit("bands_edit",{edits:[{band_id,delay_ms:1.5}]});
  const restored=await edit("version_restore",{version_id:version.id});
  expect(restored.bands[0].delay_ms).toBe(project.bands[0].delay_ms);
  expect(snapshots).toHaveLength(2);
  await edit("bands_edit",{edits:[{band_id:B.appState.bands[0].id,delay_ms:1.25}]});
  await edit("project_save");
  const view=await command("export_review");
  expect(view.rows).toHaveLength(3);
  const saved=await edit("export_wav");
  expect(writes).toHaveLength(3);
  expect(saved.summary.rows.map((r:any)=>r.fileName)).toEqual(view.rows.map((r:any)=>r.fileName));
  expect(saved.summary.rows.every((r:any)=>r.verified_sha256===digest)).toBe(true);
  expect(writes.every(path=>path.startsWith(folder+"/export/Studio-123/"))).toBe(true);
  digest="";
  await expect(edit("export_wav")).rejects.toThrow("Missing WAV verification");
  expect(writes).toHaveLength(4);
  expect((await command("project_recent")).recent[0].name).toBe("test.pfproj");
  const config={baffle_width_m:.3,baffle_height_m:.8,driver_offset_x_m:0,driver_offset_y_m:0};
  expect((await command("baffle_preview",{config})).f3_hz).toBe(120);
  const first={file_id:"a".repeat(64),sha256:"b".repeat(64)},second={file_id:"c".repeat(64),sha256:"d".repeat(64)};
  const candidates=await command("bem_import_preview",{band_id,...first});
  expect(candidates.series).toContain("P");
  const bem=await command("bem_import_preview",{band_id,...first,series:"P"});
  await edit("preview_apply",{preview_id:bem.preview_id});
  const remove=await command("bem_remove_preview",{band_id});
  await edit("preview_apply",{preview_id:remove.preview_id});
  const raw=await command("measurement_file_preview",{band_id,first});
  expect(raw.phase).toBe(true);
  const merged=await command("merge_preview",{band_id,first,second,config:{splice_freq:40,blend_octaves:1}});
  expect(merged.points).toBe(3);
  await edit("preview_apply",{preview_id:raw.preview_id});
  await edit("measurement_timing",{band_id,remove:false});
  const secondId=project.bands[1].id;
  const upper=await command("measurement_file_preview",{band_id:secondId,first:second});
  await edit("preview_apply",{preview_id:upper.preview_id});
  expect((await command("peq_preview",{band_ids:[band_id]})).items[0].band_id).toBe(band_id);
  const alignment=await command("alignment_preview",{band_ids:[band_id,secondId]});
  expect(alignment.items[1].after_ms).toBeCloseTo(.1);
  const phase=await command("phase_preview",{lower_band_id:band_id});
  expect(phase.variants[0].variant).toBe(0);
  B.setPhaseTrims(band_id,[{edge:JSON.stringify([band_id,secondId]),hz:1000,offset:1,slope:0}]);
  await edit("phase_remove",{lower_band_id:band_id});
  expect(B.appState.bands[0].phaseTrims?.length??0).toBe(0);
  await edit("project_save");
  const recent=(await command("project_recent")).recent[0];
  expect((await edit("project_open",{recent_id:recent.recent_id})).bands).toHaveLength(3);
  vi.mocked(open).mockResolvedValueOnce("/tmp/fixtures");
  const opening=edit("project_new");
  await vi.waitFor(()=>expect(promptVisible()).toBe(true));
  resolvePrompt({name:"test",bandCount:3,direct:true});
  const fresh=await opening;
  expect(fresh.bands.length).toBe(3);
  vi.mocked(open).mockResolvedValueOnce("/tmp/fixtures/test.txt");
  const imported=await edit("measurement_import",{band_id:fresh.bands[0].id});
  expect(imported.bands[0].name).toContain("imported");
  expect((await command("measurement_analyze",{band_id:fresh.bands[0].id})).analysis.timestamp).toBe(1);
});
