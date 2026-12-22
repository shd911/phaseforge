import {it,expect} from "vitest";
import {edgeMetrics, safeImpulse, searchJoint, type Channel,type Inspection} from "../joint-fit";
import {trimDegrees, type PhaseTrim} from "../phase-fit";

const grid=Array.from({length:481},(_,i)=>250*2**(i/120));
const edges=[{hz:500,edge:"one"},{hz:2000,edge:"two"}];
const zero=grid.map(()=>0);
function channel(i:number,us:number):Channel{
  return {id:String(i),name:String(i),delay:0,trims:[],zone:4,mag:zero,
    phase:grid.map(f=>-.00036*f*us),confidence:grid.map(()=>1),options:[{
      fir:{magnitude:zero,phase:zero,pre_ms:1,post_ms:1,floor_db:-100,pre_energy_db:-90,
        peak_boost_db:1,delay_samples:1024},
      audit:{points:[],sigma_db:.1,rms_db:.1,max_db:.2,score_db:.1},
    }]};
}
const synth=(c:Channel[])=>async(i:number,k:number,t:PhaseTrim[]):Promise<Inspection>=>({
  ...c[i].options[k].fir,phase:grid.map(f=>trimDegrees(t,f)),
});
it("uses a single middle-band delay for both junctions and leaves input unchanged",async()=>{
  const c=[channel(0,0),channel(1,120),channel(2,70)];
  const before=JSON.stringify(c);
  const r=await searchJoint(grid,c,edges,synth(c));
  expect(JSON.stringify(c)).toBe(before);
  expect(r.selected.joints.every(e=>e.worst<.001)).toBe(true);
  expect(r.selected.bands.map(b=>Math.round(b.delay*1e6))).toEqual([120,0,50]);
});
it("rejects insufficient confidence on either side and at the crossover",()=>{
  const data=grid.map(f=>({low:80,high:80,f,delta:3,reliability:f>500?1:0}));
  expect(()=>edgeMetrics(data,500)).toThrow(/overlap/);
  expect(()=>edgeMetrics(data.map(p=>({...p,reliability:p.f===500?0:1})),500)).toThrow();
});
it("does not accept increased pre/post ringing or boost for a better phase fit",()=>{
  const ref=channel(0,0).options[0].fir;
  for(const delta of [{floor_db:-70},{pre_energy_db:-65},{pre_ms:3},{post_ms:4},{peak_boost_db:2}])
    expect(safeImpulse({...ref,...delta},ref,4)).toBe(false);
  expect(safeImpulse(ref,ref,4)).toBe(true);
});
it("can choose another PEQ with the same crossover magnitude and better agreement",async()=>{
  const c=[channel(0,0),channel(1,0)];
  c[1].options.push(structuredClone(c[1].options[0]));
  c[1].options[0].fir.phase=grid.map(f=>25*Math.sin(14*Math.log2(f/500)));
  const r=await searchJoint(grid,c,edges.slice(0,1),synth(c));
  expect(r.selected.bands[1].variant).toBe(1);
  expect(r.selected.joints[0].worst).toBeLessThan(r.baseline.joints[0].worst);
});
it("does not accept an attractive rotation if re-synthesis reveals a pre-echo",async()=>{
  const c=[channel(0,0),channel(1,0)];
  c[1].phase=grid.map(f=>trimDegrees([{edge:"one",hz:500,slope:70,offset:0}],f));
  const r=await searchJoint(grid,c,edges.slice(0,1),async(i,k,t)=>({...await synth(c)(i,k,t),pre_ms:20}));
  expect(r.tailRejected).toBeGreaterThan(0);
  expect(r.selected.bands.every(b=>b.trims.length===0)).toBe(true);
});
