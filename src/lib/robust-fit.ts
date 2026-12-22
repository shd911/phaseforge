import {wrap, type PhaseTrim, type PairSample} from "./phase-fit";
import {
  acoustic, samples, edgeMetrics, loss, safeImpulse, safeResult, searchJoint, report, edits, peqCost,
  type Adjustment, type Plan, type Channel, type Edge, type Inspection, type JointReport,
} from "./joint-fit";

export const timingUs=20;

// Upper driver later by t microseconds adds 360 f t / 1e6 to low minus high.
// A symmetric continuous interval can include an odd multiple of pi strictly
// inside the interval. Evaluating only the two endpoints would miss that null.
export function worstAt(p:PairSample,us=timingUs){
  const d=wrap(p.delta),rate=.00036*p.f;
  const atUs=(d<0?-1:1)*Math.min(us,(180-Math.abs(d))/rate);
  return {loss:loss({...p,delta:d+rate*atUs}),atUs,hz:p.f};
}
const inCore=(p:PairSample,hz:number)=>Math.abs(Math.log2(p.f/hz))<=1/6;
export function timingRisk(data:PairSample[],hz:number,us=timingUs){
  const center=worstAt(data.find(p=>p.f===hz)!,us);
  const worst=data.filter(p=>inCore(p,hz)).map(p=>worstAt(p,us)).reduce((a,b)=>a.loss>=b.loss?a:b);
  return {hz,center:center.loss,centerUs:center.atUs,worst:worst.loss,atHz:worst.hz,atUs:worst.atUs};
}
type Risk=ReturnType<typeof timingRisk>;
const riskCost=(r:Pick<Risk,"worst"|"center">)=>4*r.worst+1.5*r.center;
const admissible=(v:Pick<Risk,"worst"|"center">,ref:Risk)=>
  v.worst<=ref.worst+1e-9 && v.center<=ref.center+1e-9;
const total=(r:JointReport,risks:Risk[])=>risks.reduce((s,v)=>s+riskCost(v),r.score);
const limit=(hz:number)=>Math.min(2000,Math.floor(450000/hz));

// Minimise the continuous worst cancellation on the sampled crossover core.
// Use power ratios for the hot loop, then verify the shortlist on real FIRs.
function refine(data:PairSample[],edge:Edge,ref:Risk,prior:Adjustment,rotate:boolean){
  const {hz}=edge;
  edgeMetrics(data,hz);
  const pts=data.filter(p=>inCore(p,hz)).map(p=>{
    const x=Math.log2(p.f/hz),a=Math.cos(Math.PI*x/2)**4,q=10**(-Math.abs(p.low-p.high)/20);
    return {delta:p.delta,w:.00036*p.f,a,b:x*a,c:2*q/(1+q)**2,mid:p.f===hz};
  });
  const db=(x:number)=>-10*Math.log10(Math.max(1e-12,1-x));
  function evaluate(us:number,offset:number,slope:number){
    let peak=0,mid=0;
    for(const p of pts){
      const d=Math.min(180,Math.abs(wrap(p.delta+p.w*us-p.a*offset-p.b*slope))+p.w*timingUs);
      const x=p.c*(1-Math.cos(Math.PI/180*d));
      peak=Math.max(peak,x);
      if(p.mid)mid=x;
    }
    const v={worst:db(peak),center:db(mid)};
    const excess=Math.max(0,v.center-ref.center)+Math.max(0,v.worst-ref.worst);
    const cost=riskCost(v)+20*excess+.015*(us*hz/200000)**2+.000015*offset**2+.0000015*slope**2;
    return {us,offset,slope,cost,ok:admissible(v,ref)};
  }
  const span=Math.min(300,Math.ceil(90000/hz));
  const lo=Math.max(-span,-limit(hz)+1-prior.us),hi=Math.min(span,limit(hz)-1-prior.us);
  let best=evaluate(0,0,0);
  const consider=(us:number,offset:number,slope:number)=>{
    if(us<lo||us>hi||Math.abs(slope)>80||Math.abs(offset)>30)return;
    const v=evaluate(us,offset,slope);
    if(v.cost<best.cost)best=v;
  };
  for(let u=lo;u<=hi;u++)consider(u,0,0);
  if(rotate){
    // Search local rotation and delay together. Close crossovers may couple
    // through the taper, so only a full-chain evaluation can accept a change.
    for(const step of [16,8,4,2,1,.5]){
      const origin=best,du=Math.max(1,Math.round(step/(.00036*hz*6)));
      for(const u of [-du,0,du])for(const a of [-1,0,1])for(const b of [-2,-1,0,1,2])
        consider(origin.us+u,origin.offset+a*step/3,origin.slope+step*b);
    }
  }
  const {offset,slope,us,cost,ok}=best;
  const move:Adjustment=offset||slope?{us,trim:{...edge,offset,slope}}:{us};
  return {move,cost,ok};
}

function combined(a:Adjustment,b:Adjustment):Adjustment{
  const us=a.us+b.us;
  if(!a.trim||!b.trim)return {us,trim:a.trim??b.trim};
  return {us,trim:{...a.trim,offset:a.trim.offset+b.trim.offset,slope:a.trim.slope+b.trim.slope}};
}

export async function searchRobust(grid:number[],ch:Channel[],edges:Edge[],
  inspect:(i:number,k:number,trims:PhaseTrim[])=>Promise<Inspection>){
  const {winningPlan,...original}=await searchJoint(grid,ch,edges,inspect);
  const nominal=original.selected;
  const issues=new Set(original.issues);
  const counters={tested:0,verified:0,rejected:0,tailRejected:0};
  const prepared=(r:JointReport)=>ch.map((b,i)=>({...b,delay:r.bands[i].delay,trims:r.bands[i].trims}));
  const load=(i:number,k:number,t:PhaseTrim[])=>JSON.stringify(ch[i].trims)===JSON.stringify(t)?
    Promise.resolve(ch[i].options[k].fir):inspect(i,k,t);
  const safe=(v:Inspection,i:number)=>safeImpulse(v,ch[i].options[0].fir,ch[i].zone)
    &&safeImpulse(v,hNom[i],ch[i].zone);
  const hNom=await Promise.all(nominal.bands.map((b,i)=>load(i,b.variant,b.trims)));
  function evaluate(r:JointReport,h:Inspection[],plan:Plan){
    const parts=ch.map((b,i)=>acoustic(b,h[i],grid,r.bands[i].delay));
    const data=edges.map((e,i)=>samples(parts[i],parts[i+1],grid,e.hz));
    const risks=data.map((v,i)=>timingRisk(v,edges[i].hz));
    return {r,plan,data,risks,score:total(r,risks)};
  }
  const start=evaluate(nominal,hNom,winningPlan);
  let best=start;
  async function verify(seed:typeof start,change:Plan,share:number){
    counters.tested++;
    try{
      const edit=edits(prepared(seed.r),change,share);
      const plan={...change,moves:change.moves.map((m,i)=>combined(seed.plan.moves[i],m))};
      const h:Inspection[]=[];
      for(const [i,k] of plan.indices.entries()){
        const v=await load(i,k,edit[i].trims);
        if(!safe(v,i)){counters.tailRejected++;counters.rejected++;return}
        h.push(v);
      }
      counters.verified++;
      const r=report(grid,ch,edges,plan,edit,h);
      const test=evaluate(r,h,plan);
      if(!safeResult(r,original.baseline)||!safeResult(r,nominal)||
        !test.risks.every((v,i)=>admissible(v,start.risks[i]))){counters.rejected++;return}
      if(test.score<best.score-1e-6&&test.risks.some((v,i)=>riskCost(v)<riskCost(start.risks[i])-1e-6))
        best=test;
    }catch(e){issues.add(String(e));counters.rejected++}
  }

  // Reopen all eligible PEQ choices with the actual b147 rotations in place.
  // For each pair fit relative delay against the bounded timing error.
  const options=await Promise.all(ch.map(async(b,i)=>{
    const out=new Map<number,ReturnType<typeof acoustic>>();
    for(const k of b.options.keys()){
      try{
        const h=await load(i,k,nominal.bands[i].trims);
        if(safe(h,i))out.set(k,acoustic(b,h,grid,nominal.bands[i].delay));
        else counters.tailRejected++;
      }catch(e){issues.add(String(e))}
    }
    return out;
  }));
  const cache=new Map<string,ReturnType<typeof refine>|null>();
  function pair(i:number,l:number,r:number){
    const key=[i,l,r].join("/");
    if(!cache.has(key)){
      const edge=edges[i];
      const data=samples(options[i].get(l)!,options[i+1].get(r)!,grid,edge.hz);
      try{cache.set(key,refine(data,edge,start.risks[i],winningPlan.moves[i],false))}
      catch(e){issues.add(String(e));cache.set(key,null)}
    }
    return cache.get(key);
  }
  let beam:Plan[]=Array.from(options[0].keys(),k=>({indices:[k],moves:[],cost:peqCost(ch[0].options[k].audit)}));
  for(const i of edges.keys()){
    const next:Plan[]=[];
    for(const p of beam)for(const k of options[i+1].keys()){
      const fit=pair(i,p.indices[i],k);
      if(!fit?.ok)continue;
      next.push({indices:[...p.indices,k],moves:[...p.moves,fit.move],
        cost:p.cost+fit.cost+peqCost(ch[i+1].options[k].audit)});
    }
    beam=next.sort((a,b)=>a.cost-b.cost).slice(0,64);
  }
  // Keep the nominal PEQs available even if beam pruning discarded them.
  const ids=winningPlan.indices;
  if(!beam.some(p=>p.indices.every((k,i)=>k===ids[i]))){
    const moves=edges.map((_,i)=>pair(i,ids[i],ids[i+1])?.move??{us:0});
    beam.push({indices:ids,moves,cost:0});
  }
  for(const p of beam)await verify(start,p,1);

  // Edit from the actual per-band trim arrays, preserving each earlier split.
  for(const [i,e] of edges.entries()){
    const seed=best;
    const testMove=async(m:Adjustment)=>{
      const changes={indices:seed.plan.indices,cost:0,moves:edges.map((_,j)=>i===j?m:{us:0})};
      for(const share of m.trim?[1,.5,0]:[1])await verify(seed,changes,share);
    };
    const fit=(rotate:boolean)=>refine(seed.data[i],e,start.risks[i],seed.plan.moves[i],rotate).move;
    const delay=fit(false);
    if(delay.us)await testMove(delay);
    const {us,trim}=fit(true);
    if(trim)for(const f of [1,.5,.25,.125,.0625]){
      await testMove({us:Math.round(us*f),trim:{...trim,offset:trim.offset*f,slope:trim.slope*f}});
    }
  }
  const describe=(x:typeof best)=>({score:x.score,joints:x.risks,
    independent:x.data.map((v,i)=>timingRisk(v,edges[i].hz,2*timingUs))});
  return {...original,nominal,selected:best.r,issues:[...issues],
    timing:{relativeUs:timingUs,independentRelativeUs:2*timingUs,nominal:describe(start),selected:describe(best),
      changed:best!==start,pairs:cache.size,...counters}};
}
