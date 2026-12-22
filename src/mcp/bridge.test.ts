import { beforeEach, describe, expect, it, vi } from "vitest";
import { ask } from "@tauri-apps/plugin-dialog";
import { execute, checkOutput } from "./checked-execute";
import { revision, setAccess } from "./model";
import { setCurrentProjectPath } from "../lib/project-io";
import * as B from "../stores/bands";
import * as H from "../stores/history";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(async (cmd: string) => (cmd === "mcp_pending" ? true : undefined)),
}));
vi.mock("@tauri-apps/plugin-dialog", () => ({
  ask: vi.fn(async () => false),
  open: vi.fn(),
  save: vi.fn(),
}));
vi.mock("../lib/toast", () => ({ showToast: vi.fn() }));

function call(name: string, args: Record<string, unknown> = {}, deadline = Date.now() + 10000) {
  return execute({ name, args, ticket: 1, deadline, client: "test" });
}
const write = (name: string, args: Record<string, unknown>) =>
  call(name, { revision: revision(), ...args });
const editDelay = (band_id: string, delay_ms: number) =>
  write("bands_edit", { edits: [{ band_id, delay_ms }] });
let a: string, b: string;
beforeEach(() => {
  vi.clearAllMocks();
  setCurrentProjectPath("/tmp/test.pfproj");
  B.resetAppState({
    bands: [B.createBand(1), B.createBand(2)],
    activeBandId: B.SUM_ID,
    showPhase: true,
    showMag: true,
    showTarget: true,
    nextBandNum: 3,
  });
  [a, b] = B.appState.bands.map((x) => x.id);
  H.clearHistory();
  B.setIsDirty(false);
  setAccess("edit");
});

describe("Studio MCP", () => {
  it("requires distinct offline, blocked and live status payloads",()=>{
    const check=(data:unknown)=>checkOutput("studio_status",data);
    expect(()=>check({online:true})).toThrow();
    expect(()=>check({online:false})).toThrow();
    check({online:false,hint:"Start Studio"});
    check({online:true,role:"blocked",access:"off"});
    expect(()=>check({online:true,role:"observer",access:"off"})).toThrow();
  });
  it("requires a recovery snapshot, guide actions, and file metadata for a successful receipt row",()=>{
    expect(()=>checkOutput("hqp_recovery_get",{revision:"r",recovery:{comparison:null,issue:null}})).toThrow();
    expect(()=>checkOutput("guide_get",{revision:"r",actions:{},guide:{visible:false,step:null,steps:10,progress:null},measurement:{route:"direct",acquiring:false,panel:null,wavTiming:[]}})).toThrow();
    const row={path:"protection/01.wav",status:"ok",expected:"a".repeat(64),issues:[]};
    const report={revision:"r",files:[row],id:"a",source:"local project",receipt:null,timing_status:"missing",complete:false,hashes_match:false,verified:false,equal_length:null};
    expect(()=>checkOutput("hqp_files",report)).toThrow();
  });
  it("hides project when disabled and rejects writes in read mode", async () => {
    setAccess("off");
    expect((await call("studio_status")).project).toBeUndefined();
    await expect(call("project_get")).rejects.toThrow(/disabled/);
    setAccess("read");
    expect((await call("project_get")).bands).toHaveLength(2);
    await expect(editDelay(b, 0.4)).rejects.toThrow(/read-only/);
    expect(B.isDirty()).toBe(false);
  });

  it("rejects unknown arguments, invalid numbers and partially valid batches before editing", async () => {
    const key = revision();
    await expect(call("project_save", { revision: key, path: "/tmp/a" })).rejects.toThrow(/Unexpected/);
    await expect(write("bands_edit", { edits: [{ band_id: b, extra: true }] })).rejects.toThrow(
      /Unexpected/,
    );
    await expect(editDelay(a, NaN)).rejects.toThrow(/Invalid/);
    await expect(
      write("bands_edit", {
        edits: [
          { band_id: a, delay_ms: 1 },
          { band_id: "absent", name: "bad" },
        ],
      }),
    ).rejects.toThrow(/not found/);
    await expect(
      write("bands_edit", {
        edits: [
          { band_id: a, name: "test" },
          { band_id: a, name: "test2" },
        ],
      }),
    ).rejects.toThrow(/Duplicate/);
    expect(revision()).toBe(key);
    expect(H.canUndo()).toBe(false);
    expect(ask).not.toHaveBeenCalled();
  });

  it("uses milliseconds, blocks stale replay, separates rapid edits, supports undo and redo", async () => {
    const prev = revision();
    const first = await editDelay(b, 1.096);
    expect(B.appState.bands[1].alignmentDelay).toBeCloseTo(0.001096, 9);
    await expect(call("band_add", { revision: prev })).rejects.toThrow(/Stale/);
    await editDelay(b, 1.068);
    expect(first.bands[1].delay_ms).toBeCloseTo(1.096);
    const restored = await write("history_step", { direction: "undo" });
    expect(restored.bands[1].delay_ms).toBeCloseTo(1.096);
    expect((await write("history_step", { direction: "redo" })).bands[1].delay_ms).toBeCloseTo(1.068);
  });

  it("invalidates pending writes on Save As even with identical band data", async () => {
    const key = revision();
    setCurrentProjectPath("/tmp/duplicate.pfproj");
    await expect(call("project_save", { revision: key })).rejects.toThrow(/Stale/);
    expect(ask).not.toHaveBeenCalled();
  });

  it("does not disturb an active gesture or commit expired requests", async () => {
    await expect(call("band_add", { revision: revision() }, Date.now() - 1)).rejects.toThrow(/expired/);
    H.beginInteraction("drag");
    try {
      await expect(editDelay(a, 0.7)).rejects.toThrow(/finish/i);
    } finally {
      H.commitInteraction();
    }
    expect(B.isDirty()).toBe(false);
  });

  it("respects local confirmation and rechecks revision on returning from a dialog", async () => {
    await expect(write("project_save", {})).rejects.toThrow(/declined/);
    vi.mocked(ask).mockImplementationOnce(async () => {
      B.setAlignmentDelay(a, 0.001);
      return true;
    });
    await expect(write("band_remove", { band_id: b })).rejects.toThrow(/stale/);
    expect(B.appState.bands).toHaveLength(2);
    await expect(write("preview_apply", { preview_id: "lost" })).rejects.toThrow(/expired/);
  });

  it("matches the UI preset and rejects conflicting manual shelves",async()=>{
    for (const preset of ["harman","bk","flat"]) {
      await write("bands_edit",{edits:[{band_id:a,preset}]});
      expect(B.presetOfTarget(B.appState.bands[0].target)).toBe(preset);
    }
    const before=revision();
    await expect(write("bands_edit",{edits:[{band_id:a,preset:"x-curve"}]})).rejects.toThrow();
    for(const conflict of [{low_shelf:null},{high_shelf:null},{tilt_db_oct:-1}]) {
      await expect(write("bands_edit",{edits:[{band_id:a,preset:"flat",...conflict}]})).rejects.toThrow(/preset/);
      await expect(write("bands_edit",{edits:[{band_id:a,preset:"flat"},{band_id:a,...conflict}]})).rejects.toThrow(/Duplicate/);
    }
    expect(revision()).toBe(before);
  });

  it("links from LP like the UI and synchronizes Q and phase when editing either side",async()=>{
    const lp=(params:object)=>write("crossover_edit",{band_id:a,side:"lp",...params});
    const hp=(params:object)=>write("crossover_edit",{band_id:b,side:"hp",...params});
    await lp({linked:false,filter_type:"Custom",q:.5,freq_hz:1000,linear_phase:false,order:4});
    await hp({linked:false,filter_type:"Bessel",freq_hz:2000});
    await expect(hp({remove:false})).rejects.toThrow(/parameter/);
    await hp({linked:true,remove:false});
    const pair=async()=>{
      const p=(await call("project_get")).bands;
      return [p[0].target.low_pass,p[1].target.high_pass];
    };
    for(const side of await pair())expect(side).toMatchObject({filter_type:"Custom",freq_hz:1000,q:.5,order:4,linear_phase:false});
    await hp({complementary:true});
    await hp({q:.6});
    const both=await pair();
    for (const side of both) expect(side).toMatchObject({q:.6,linear_phase:true});
    expect(both.map(f=>!!f.complementary)).toEqual([false,true]);
    await lp({complementary:true});
    expect((await pair()).map(f=>!!f.complementary)).toEqual([true,false]);
    await hp({remove:true});
    expect((await call("project_get")).bands[0].linked_to_next).toBe(true);
    expect((await pair())[0].complementary).toBe(false);
    await lp({linked:false,freq_hz:3000});
    await write("crossover_edit",{band_id:b,side:"lp",freq_hz:2000});
    await lp({linked:true});
    expect((await pair())[1]).toBeNull();
    await expect(lp({freq_hz:3100})).rejects.toThrow(/below/);
    await expect(hp({freq_hz:3000})).rejects.toThrow(/below/);
    expect((await pair())[1]).toBeNull();
  });

  it("keeps one 1 − H only on a matching linked linear Custom pair",async()=>{
    const lp=(params:object)=>write("crossover_edit",{band_id:a,side:"lp",...params});
    const hp=(params:object)=>write("crossover_edit",{band_id:b,side:"hp",...params});
    const read=async()=> (await call("project_get")).bands[1].target.high_pass;
    await lp({linked:false,filter_type:"Custom",q:.708,order:4,freq_hz:1000});
    await expect(hp({complementary:true,linked:false})).rejects.toThrow(/linked/);
    await hp({linked:true,complementary:true});
    expect(await read()).toMatchObject({complementary:true,q:.708,order:4,linear_phase:true});
    await expect(hp({complementary:true,q:.709})).rejects.toThrow(/match/);
    await expect(hp({complementary:true,linear_phase:false})).rejects.toThrow(/match/);
    await hp({complementary:false});
    expect((await read()).complementary).toBe(false);
    await hp({complementary:true});
    await lp({q:.709});
    expect((await read()).complementary).toBe(false);
    await lp({q:.7});await hp({complementary:true});await hp({linear_phase:false});
    expect((await read()).complementary).toBe(false);
    await hp({complementary:true});await hp({linked:false});
    expect((await read()).complementary).toBe(false);
    for (const filter_type of ["Butterworth","Bessel","LinkwitzRiley","Gaussian","Custom"]){
      await lp({filter_type:"Custom",q:.707,linear_phase:true});
      await hp({linked:true,complementary:true});await hp({filter_type});
      expect(await read()).toMatchObject({filter_type,complementary:false});
    }
    await hp({complementary:true});await lp({remove:true});
    expect((await read()).complementary).toBe(false);
  });

  it("propagates linked crossovers while rejecting an inverted passband", async () => {
    await write("crossover_edit", { band_id: a, side: "lp", freq_hz: 1650, linked: false });
    await write("crossover_edit", { band_id: b, side: "hp", freq_hz: 1700, linked: true });
    const p = await call("project_get");
    expect(p.bands[0].target.low_pass.freq_hz).toBe(1700);
    expect(p.bands[1].target.high_pass.freq_hz).toBe(1700);
    await expect(write("crossover_edit", { band_id: b, side: "lp", freq_hz: 1500 })).rejects.toThrow(
      /exceed/,
    );
    expect(revision()).toBe(p.revision);
  });

  it("round-trips PEQ and validates exclusion bounds", async () => {
    const filters = [{ filter_type: "Peaking", freq_hz: 2350, gain_db: -3, q: 1.25, enabled: true }];
    const zones = [{ startHz: 80, endHz: 110 }];
    expect((await write("peq_set", { band_id: b, filters })).bands[1].peq).toEqual(filters);
    const after = await write("peq_exclusions", { band_id: b, zones });
    expect(after.bands[1].exclusions).toEqual(zones);
    await expect(
      write("peq_exclusions", { band_id: b, zones: [{ startHz: 200, endHz: 10 }] }),
    ).rejects.toThrow(/interval/);
    expect(revision()).toBe(after.revision);
  });
});

it("rejects crossing on link and from either endpoint before touching revision, history or state",async()=>{
  const edge=(band_id:string,side:string,params:object)=>write("crossover_edit",{band_id,side,...params});
  await edge(a,"hp",{freq_hz:500});
  await edge(a,"lp",{freq_hz:3000,linked:false});
  await edge(b,"hp",{freq_hz:1000,linked:false});
  await edge(b,"lp",{freq_hz:2000});
  const refused=async(id:string,side:string,params:object)=>{
    H.clearHistory();B.setIsDirty(false);
    const before=JSON.stringify(B.appState),rev=revision();
    await expect(edge(id,side,params)).rejects.toThrow(/below|exceed/);
    expect(revision()).toBe(rev);expect(JSON.stringify(B.appState)).toBe(before);
    expect(B.isDirty()).toBe(false);expect(H.canUndo()).toBe(false);
  };
  await refused(a,"lp",{linked:true});
  await refused(b,"hp",{linked:true,remove:false});
  await edge(a,"lp",{freq_hz:1000,linked:true});
  await refused(a,"lp",{freq_hz:2000});
  await refused(b,"hp",{freq_hz:500});
});

it.each(["hp","lp"])("clears detached %s complements on move and deletion, preserving unrelated links",async(side)=>{
  const lp={band_id:a,side:"lp"},hp={band_id:b,side:"hp"};
  await write("crossover_edit",{...lp,linked:false,filter_type:"Custom",freq_hz:3333,q:.707,order:4,linear_phase:true});
  await write("crossover_edit",{...hp,linked:true,filter_type:"Custom",freq_hz:3333,q:.707,order:4,linear_phase:true});
  await write("crossover_edit",{...(side==="hp"?hp:lp),complementary:true});
  const read=()=>side==="hp"?B.appState.bands.find(x=>x.id===b)!.target.high_pass:B.appState.bands.find(x=>x.id===a)!.target.low_pass;
  await write("band_add",{});
  expect(read()?.complementary).toBe(true);
  const third=B.appState.bands[2].id;
  await write("band_move",{band_id:third,index:1});
  expect(read()).toMatchObject({freq_hz:3333,complementary:false});
  H.undo();
  expect(read()?.complementary).toBe(true);
  vi.mocked(ask).mockResolvedValueOnce(true);
  // Removing the middle band joins two linked edges at the surviving HP.
  const upper=B.appState.bands[2].target.high_pass!;
  const expected=side==="hp"?{freq_hz:3333,filter_type:"Custom",q:.707}:
    {freq_hz:upper.freq_hz,filter_type:upper.filter_type,q:upper.q,order:upper.order,linear_phase:upper.linear_phase};
  await write("band_remove",{band_id:side==="hp"?a:b});
  expect(read()).toMatchObject({...expected,complementary:false});
});

it.each(["lp","hp"])("edits a lone linked %s and restores the opposite section explicitly",async side=>{
  const lp=(params:object)=>write("crossover_edit",{band_id:a,side:"lp",...params});
  const hp=(params:object)=>write("crossover_edit",{band_id:b,side:"hp",...params});
  const [keep,other]=side==="lp"?[lp,hp]:[hp,lp];
  const pair=()=>[B.appState.bands[0].target.low_pass,B.appState.bands[1].target.high_pass];
  const idx=side==="lp"?0:1;
  await write("crossover_edit",{band_id:a,side:"hp",freq_hz:500});
  await write("crossover_edit",{band_id:b,side:"lp",freq_hz:2000});
  await keep({linked:false,filter_type:"Custom",q:.6,order:4,freq_hz:1000});
  await other({linked:true,complementary:true});
  await other({remove:true});
  H.clearHistory();B.setIsDirty(false);
  const rev=revision();
  await keep({freq_hz:1200});
  expect(revision()).not.toBe(rev);expect(H.canUndo()).toBe(true);expect(B.isDirty()).toBe(true);
  expect(pair()[idx]?.freq_hz).toBe(1200);expect(pair()[1-idx]).toBeNull();
  expect(B.appState.bands[0].linkedToNext).toBe(true);
  await write("history_step",{direction:"undo"});
  expect(pair()[idx]?.freq_hz).toBe(1000);expect(pair()[1-idx]).toBeNull();
  await write("history_step",{direction:"redo"});
  H.clearHistory();B.setIsDirty(false);
  const before=JSON.stringify(B.appState),r=revision();
  await expect(keep({freq_hz:side==="lp"?2000:500})).rejects.toThrow(/below|exceed/);
  await expect(keep({complementary:true})).rejects.toThrow(/linked/);
  expect(revision()).toBe(r);expect(JSON.stringify(B.appState)).toBe(before);
  expect(H.canUndo()).toBe(false);expect(B.isDirty()).toBe(false);
  await other({complementary:false});
  for(const f of pair())expect(f).toMatchObject({freq_hz:1200,q:.6,order:4,linear_phase:true,complementary:false});
  await keep({remove:true});
  await other({freq_hz:1300});
  expect(pair()[idx]).toBeNull();expect(pair()[1-idx]?.freq_hz).toBe(1300);
  await keep({complementary:true});
  expect(pair()[idx]?.complementary).toBe(true);
  await other({remove:true});
  expect(pair()[idx]?.complementary).toBe(false);expect(pair()[1-idx]).toBeNull();
  expect(B.appState.bands[0].linkedToNext).toBe(true);
});

it("reports incompatible 1 − H and repairs only with current edit rights and confirmation",async()=>{
  const bands=[1,2,3].map(B.createBand);
  const f={filter_type:"Custom" as const,q:.6,shape:null,order:4,freq_hz:300,linear_phase:true};
  bands[0].linkedToNext=bands[1].linkedToNext=true;
  bands[0].target.low_pass={...f,complementary:true};
  bands[1].target.high_pass={...f};
  bands[1].target.low_pass={...f,freq_hz:3000,complementary:true};
  bands[2].target.high_pass={...f,freq_hz:3000,q:.8};
  B.resetAppState({...B.appState,bands,activeBandId:bands[0].id,nextBandNum:4});
  const before=JSON.stringify(B.appState.bands);
  const issues=async()=>(await call("project_get")).complement_issues;
  const repair=()=>write("crossover_repair",{});
  setAccess("read");
  expect(await issues()).toEqual([{band_id:bands[1].id,side:"lp",freq_hz:3000,reason:"Custom Q ≤ 0.708"}]);
  await expect(repair()).rejects.toThrow(/read-only/);
  setAccess("edit");
  await expect(write("crossover_repair",{revision:"old"})).rejects.toThrow(/Stale/);
  vi.mocked(ask).mockResolvedValueOnce(false);
  await expect(repair()).rejects.toThrow(/declined/);
  vi.mocked(ask).mockImplementationOnce(async()=>{setAccess("read");return true});
  await expect(repair()).rejects.toThrow(/disabled|stale/);
  setAccess("edit");
  expect(JSON.stringify(B.appState.bands)).toEqual(before);
  expect(B.isDirty()).toBe(false);expect(H.canUndo()).toBe(false);
  vi.mocked(ask).mockResolvedValueOnce(true);
  await repair();
  expect(await issues()).toEqual([]);
  expect(B.appState.bands[0].target.low_pass?.complementary).toBe(true);
  expect(B.appState.bands[1].target.low_pass?.complementary).toBe(false);
  expect(B.isDirty()).toBe(true);
  await expect(repair()).rejects.toThrow(/No incompatible/);
  H.undo();expect(JSON.stringify(B.appState.bands)).toEqual(before);
});
