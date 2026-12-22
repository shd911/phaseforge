import {it,expect,vi} from "vitest";
import {startSeries,stopSeries,series,type SeriesControl} from "./measurement-series";
const plan={band_ids:["LF","MF","HF"],master_db:-37,distance_cm:80};
function fixture(){
  let next=0;
  const steps:string[]=[];
  const controls:SeriesControl={
    permit:()=>true,
    select:async band=>{steps.push(band)},
    start:async()=>{next++;steps.push("start")},
    state:()=>({active:false,error:"",result:"uuid"+next}),
    mute:async()=>{steps.push("mute")},
    retain:()=>steps.push("keep"),
    stop:async()=>{steps.push("stop")}
  };
  return {steps,controls};
}
it("keeps only completed measurements after mute",async()=>{
  const {steps,controls}=fixture();
  const result=await startSeries(plan,controls);
  expect(result.state).toBe("complete");
  expect(result.completed.map(x=>x.uuid)).toEqual(["uuid1","uuid2","uuid3"]);
  expect(steps).toEqual(plan.band_ids.flatMap(b=>[b,"start","mute","keep"]));
});
it("stops on revocation, refuses duplicate IDs and never retries",async()=>{
  const {steps,controls}=fixture();
  expect(()=>startSeries({...plan,band_ids:["LF","LF"]},controls)).toThrow();
  controls.select=async band=>{steps.push(band);controls.permit=()=>false};
  expect((await startSeries(plan,controls)).state).toBe("failed");
  expect(steps).toEqual(["LF","mute"]);
});
it("cancels an active measurement once",async()=>{
  const {controls,steps}=fixture();
  controls.state=()=>({active:true,error:"",result:null});
  controls.start=async()=>{stopSeries();stopSeries()};
  expect((await startSeries(plan,controls)).state).toBe("cancelled");
  expect(steps).toEqual(["LF","stop","mute"]);
});
it("fails closed on ambiguous UUID, retains earlier work",async()=>{
  const {controls}=fixture();
  controls.state=()=>({active:false,error:"",result:"same"});
  controls.start=vi.fn(async()=>{});
  await startSeries(plan,controls);
  expect(series()?.completed).toEqual([{band_id:"LF",uuid:"same"}]);
  expect(controls.start).toHaveBeenCalledTimes(2);
});
it("resumes from the first unfinished band only after explicit review",async()=>{
  const {controls}=fixture();
  let finished=0;
  controls.retain=()=>{finished++};
  controls.select=async id=>{if(id==="MF")stopSeries()};
  await startSeries(plan,controls);
  expect(finished).toBe(1);
  const seen:string[]=[];
  controls.select=async id=>{seen.push(id)};
  expect(()=>startSeries({...plan},controls,true)).toThrow();
  const done=await startSeries(plan,controls,true);
  expect(done.state).toBe("complete");
  expect(seen).toEqual(["MF","HF"]);
  expect(done.completed).toHaveLength(3);
  expect(()=>startSeries(plan,controls,true)).toThrow();
});
