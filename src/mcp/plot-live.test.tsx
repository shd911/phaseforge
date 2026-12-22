// @vitest-environment jsdom
import {setCurrentProjectPath} from "../lib/project-io";
import {it,vi,expect} from "vitest";
import {render} from "solid-js/web";
import {execute} from "./checked-execute";
import {revision,setAccess} from "./model";
import {register,grant} from "./clients";
import * as B from "../stores/bands";
import type uPlot from "uplot";

vi.mock("@tauri-apps/api/core",()=>({invoke:async(cmd:string)=>cmd==="mcp_pending"}));
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:async()=>true,open:vi.fn(),save:vi.fn()}));
const plots:uPlot[]=[];
vi.mock("uplot",async original=>{
  const {default:U}=await original<{default:typeof uPlot}>();
  return {default:new Proxy(U,{construct(target,args){
    const plot=Reflect.construct(target,args) as uPlot;
    plots.push(plot);
    return plot;
  }})};
});
const freq=[20,100,200,400,800,1000,2000,5000,12000,20000], zeros=freq.map(()=>0);
vi.mock("../lib/band-evaluator",async original=>({...await original<typeof import("../lib/band-evaluator")>(),
  evaluateSum:async()=>({freq,perBandCorrected:[],perBandTarget:[],correctedCoherent:true,sumCorrectedMag:zeros,sumCorrectedPhase:zeros}),
  evaluateBandFull:async({includeIr}:any)=>includeIr?
    {ir:{measurement:{time:[-.002,-.001,0,.001,.002],impulse:[0,0,1,0,0],step:[0,0,1,1,1]}}}:
    {freq,targetMag:zeros,targetPhase:zeros,peqMag:zeros,fir:{impulse:[0,1,0],realizedMag:zeros,realizedPhase:zeros,normDb:0,
      sampleRate:48000,taps:3,route:"iir",warnings:[]}}}));
it("mounts FrequencyPlot and verifies uPlot phase samples, export visibility and IR controls",async()=>{
  vi.stubGlobal("ResizeObserver",class {observe(){} disconnect(){}});
  vi.stubGlobal("matchMedia",()=>({matches:true,addEventListener(){},removeEventListener(){}}));
  vi.stubGlobal("Path2D",class {moveTo(){} lineTo(){} rect(){} closePath(){} arc(){} addPath(){}});
  vi.spyOn(HTMLCanvasElement.prototype,"getContext").mockImplementation(function(this:HTMLCanvasElement){
    return new Proxy({canvas:this,measureText:()=>({width:16})},{get:(o,k)=>Reflect.get(o,k)??(()=>{})}) as any;
  });
  const {default:FrequencyPlot}=await import("../components/FrequencyPlot");
  const peer="plot-client";
  setCurrentProjectPath("/tmp/fixture.pfproj");setAccess("edit");register(peer,"fixture");grant(peer,"engineer");
  B.resetAppState({bands:[B.createBand(1),B.createBand(2)],activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:3});
  B.setPlotTab("freq");

  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><FrequencyPlot/>,host);
  const call=(name:string,args:Record<string,unknown>={})=>execute({peer,client:"fixture",name,args,ticket:6,deadline:Date.now()+20000});
  const get=async()=>(await call("plot_get")).plot;
  const edit=async(a:Record<string,unknown>)=>{
    const {band,tab}=await get();
    return (await call("plot_edit",{revision:revision(),band_id:band,tab,...a})).plot;
  };
  const toggle=(control:string,visible:boolean,extra={})=>edit({action:"display",control,visible,...extra});
  const latest=()=>plots.at(-1)!;
  try{
    await vi.waitFor(()=>expect(plots.length).toBeGreaterThan(0));
    expect((await get()).band).toBe(B.SUM_ID);
    const before=latest();
    const phase=()=>latest().data[latest().series.findIndex(s=>s.scale==="phase")][1];
    expect(phase()).toBeCloseTo(0);
    await edit({action:"display",control:"sum_ref_ms",ref_ms:1.125});
    await vi.waitFor(()=>expect(phase()).toBeCloseTo(40.5));
    expect((await get()).display).toMatchObject({sum_auto:false,sum_ref_ms:1.125});
    await toggle("sum_auto",true);
    await vi.waitFor(()=>expect(phase()).toBeCloseTo(0));
    const label="Σ corr °";
    const index=(await get()).legend.findIndex((v:any)=>v.label===label);
    expect(index).toBeGreaterThanOrEqual(0);
    const vis=(visible:boolean,name=label)=>edit({action:"visible",index,label:name,visible});
    await vis(false);
    const shown=()=>latest().series.find(s=>s.label===label)?.show;
    expect(shown()).toBe(false);
    await expect(vis(true,"other")).rejects.toThrow();
    expect(shown()).toBe(false);
    await vis(true);expect(shown()).toBe(true);
    const phase_bounds={min:-65,max:95},bounds={xmin:50,xmax:4800,ymin:-27,ymax:15};
    await edit({action:"zoom",phase_bounds,bounds});
    const zoomed=()=>expect(latest().scales).toMatchObject({phase:phase_bounds,x:{min:50,max:4800},mag:{min:-27,max:15}});
    await vi.waitFor(zoomed);
    await edit({action:"fit"});
    await vi.waitFor(()=>expect(latest().scales.phase).toMatchObject({min:-190,max:190}));
    await edit({action:"undo_zoom"});
    await vi.waitFor(zoomed);
    await edit({action:"undo_zoom"});
    await vi.waitFor(()=>expect(latest().scales.x.min).not.toBe(50));
    for(const kind of ["nested","subsonic"])await expect(toggle("sum_"+kind,true)).rejects.toThrow();
    const bands=[B.createBand(1),B.createBand(2),B.createBand(3)];
    bands[0].targetEnabled=true;
    const hp={filter_type:"Gaussian" as const,order:2,freq_hz:320,shape:1,q:null,linear_phase:true};
    for(let i=0;i<2;i++){
      bands[i].linkedToNext=true;
      bands[i].target.low_pass={...hp,freq_hz:i?1600:320};
      bands[i+1].target.high_pass={...hp,freq_hz:i?1600:320,subsonic_protect:i===0};
      bands[i+1].targetEnabled=true;
    }
    B.setNestedCrossovers(true);
    B.resetAppState({bands,activeBandId:B.SUM_ID,showPhase:true,showMag:true,showTarget:true,nextBandNum:4});
    const overlay=(kind:string)=>latest().series.findIndex(s=>(s as any)._sumOverlay===kind);
    for(const kind of ["nested","subsonic"]){
      await vi.waitFor(()=>expect(overlay(kind)).toBeGreaterThan(0));
      const i=overlay(kind);
      expect(new Set(latest().data[i]).size).toBeGreaterThan(1);
      for(const v of [true,false]){
        await toggle("sum_"+kind,v);
        expect(latest().series[i].show).toBe(v);
        expect((await get()).display["sum_"+kind]).toBe(v);
      }
    }
    B.setActiveBand(bands[0].id);B.setPlotTab("export");
    await vi.waitFor(async()=>{expect((await get()).axes).toBeTruthy();expect(latest()).not.toBe(before)});
    await edit({action:"snapshot"});
    await vi.waitFor(async()=>expect((await get()).display.export_snapshots.length).toBe(1));
    const g=(await get()).display.export_snapshots[0],key={index:0,label:g.num};
    await toggle("export_snapshot",true,key);
    await toggle("export_snapshot_phase",false,key);
    expect(latest().series[g.magIdx].show).toBe(true);
    expect(latest().series[g.phIdx].show).toBe(false);
    await toggle("export_snapshot",false,key);
    await toggle("export_snapshot_phase",true,key);
    await expect(toggle("export_snapshot_phase",false,{...key,label:"stale"})).rejects.toThrow();
    expect(latest().series[g.magIdx].show).toBe(false);
    expect(latest().series[g.phIdx].show).toBe(true);
    expect((await get()).display.export_snapshots[0]).toMatchObject({magOn:false,phOn:true});
    for(const [i,control] of ["export_model","export_fir","export_model_phase","export_fir_phase"].entries()){
      await toggle(control,false);expect(latest().series[i+1].show).toBe(false);
      await toggle(control,true);expect(latest().series[i+1].show).toBe(true);
    }
    await edit({action:"clear"});
    await vi.waitFor(async()=>{
      const p=await get();expect(p.snapshots).toBe(0);expect(p.display.export_snapshots).toEqual([]);
    });
    B.setBandMeasurement(bands[0].id,{name:"m",sample_rate:48000,source_path:null,freq,magnitude:zeros,phase:zeros,metadata:{date:null,notes:null,mic:null,smoothing:null}});
    B.setPlotTab("ir");
    await vi.waitFor(async()=>expect((await get()).axes).toBeTruthy());
    for(const control of ["ir_db","ir_masking"]){
      for(const v of [true,false]){await toggle(control,v);expect((await get()).display[control]).toBe(v)}
    }
  }finally{dispose();B.setNestedCrossovers(false);host.remove();vi.restoreAllMocks();vi.unstubAllGlobals()}
},20000);
