import {it,expect} from "vitest";
import {timingRisk,worstAt,searchRobust} from "../robust-fit";
import {searchJoint,type Channel} from "../joint-fit";
import {trimDegrees,type PhaseTrim} from "../phase-fit";

const db=(x:number)=>20*Math.log10(Math.max(x,1e-6));
function direct(delta:number,f:number,us:number,gain:number){
  const rad=(delta+.00036*f*us)*Math.PI/180;
  return -db(Math.hypot(1+gain*Math.cos(rad),gain*Math.sin(rad))/(1+gain));
}
it("handles interior nulls, opposite signs, whole turns and unequal levels",()=>{
  for(const delta of [160,-160,520,-520]){
    const p={f:10000,low:0,high:0,delta};
    const w=worstAt(p);
    expect(w.loss).toBeCloseTo(120,8);
    expect(w.atUs).toBeCloseTo(Math.sign(delta)*20/3.6,8);
    expect(w.loss).toBeGreaterThan(Math.max(direct(delta,p.f,-20,1),direct(delta,p.f,20,1)));
    expect(worstAt({...p,high:db(.5)}).loss).toBeCloseTo(db(3),9);
  }
});
it("agrees with a dense sum of two phasors over the entire interval",()=>{
  for(const f of [120,1700,29000])for(const delta of [-75,0,6,176])for(const gain of [.61,1.4]){
    const p={f,low:0,high:db(gain),delta};
    const w=worstAt(p);
    const sweep=Array.from({length:4001},(_,i)=>direct(delta,f,-20+i*.01,gain));
    expect(w.loss).toBeCloseTo(Math.max(...sweep),4);
    expect(w.loss).toBeCloseTo(direct(delta,f,w.atUs,gain),8);
    expect(worstAt(p,0).loss).toBeCloseTo(sweep[2000],9);
  }
});
it("keeps the exact centre separate from the worst point in the core",()=>{
  const risk=timingRisk([1000,1100,1200].map((f,i)=>({f,low:0,high:0,delta:[0,-6,180][i]})),1000);
  expect(risk.atHz).toBe(1100);
  expect(risk.atUs).toBe(-20);
  expect(risk.worst).toBeCloseTo(direct(-6,1100,-20,1),8);
  expect(risk.center).toBeCloseTo(direct(0,1000,20,1),8);
});

const grid=Array.from({length:481},(_,i)=>250*2**(i/120));
const edges=[{hz:500,edge:"one"},{hz:2000,edge:"two"}];
function channels(bump:number):Channel[]{
  return Array.from({length:3},(_,i)=>({
    id:String(i),name:String(i),delay:0,trims:[],zone:4,
    mag:grid.map(()=>0),confidence:grid.map(()=>1),
    phase:grid.map(f=>i===2?bump*Math.exp(-((Math.log2(f/2000)/.09)**2)):0),
    options:[{fir:{magnitude:grid.map(()=>0),phase:grid.map(()=>0),floor_db:-100,
      pre_energy_db:-90,pre_ms:1,post_ms:1,peak_boost_db:1,delay_samples:512},
      audit:{points:[],sigma_db:.1,rms_db:.1,max_db:.2,score_db:.1}}],
  }));
}
const synth=(c:Channel[],ring=false)=>async(i:number,k:number,t:PhaseTrim[])=>({
  ...c[i].options[k].fir,phase:grid.map(f=>trimDegrees(t,f)),pre_ms:ring&&t.length?25:1,
});
it("reruns b147 unchanged and improves the bounded loss without degrading the other edge",async()=>{
  const c=channels(11),snapshot=structuredClone(c);
  const r=await searchRobust(grid,c,edges,synth(c));
  const n=await searchJoint(grid,c,edges,synth(c));
  expect(c).toEqual(snapshot);
  expect(r.nominal).toEqual(n.selected);
  expect(r.timing.changed).toBe(true);
  expect(r.timing.selected.score).toBeLessThan(r.timing.nominal.score);
  for(const i of [0,1]){
    const v=r.timing.selected.joints[i],old=r.timing.nominal.joints[i];
    expect(v.worst).toBeLessThanOrEqual(old.worst+1e-9);
    expect(v.center).toBeLessThanOrEqual(old.center+1e-9);
    expect(r.timing.selected.independent[i].worst).toBeGreaterThanOrEqual(v.worst);
  }
});
it("retains the original solution when already aligned",async()=>{
  const c=channels(0);
  const r=await searchRobust(grid,c,edges,synth(c));
  expect(r.timing.changed).toBe(false);
  expect(r.selected).toEqual(r.nominal);
  expect(r.timing.selected.joints[1].center).toBeGreaterThan(0);
});
it("rejects new pre-echo on the real FIR even for an attractive predicted rotation",async()=>{
  const c=channels(11);
  const r=await searchRobust(grid,c,edges,synth(c,true));
  expect(r.timing.tailRejected).toBeGreaterThan(0);
  expect(r.selected.bands.every(b=>!b.trims.length)).toBe(true);
});
