import { fitPhase, metrics, trimDegrees, wrap, type PhaseTrim, type PairSample } from "./phase-fit";
import type { PeqAudit } from "./peq-assessment";

export interface Inspection {
  magnitude:number[]; phase:number[]; pre_ms:number; post_ms:number; floor_db:number;
  pre_energy_db:number; peak_boost_db:number; delay_samples:number;
}
export interface Option {
  audit:PeqAudit; fir:Inspection;
}
export interface Channel {
  id:string; name:string; delay:number; trims:PhaseTrim[]; zone:number;
  mag:number[]; phase:number[]; confidence:number[];
  options:Option[];
}
export interface Edge {hz:number; edge:string}
export interface Part {mag:number[]; phase:number[]; confidence:number[]}
export type Adjustment = {us:number; trim?:PhaseTrim};
export type Plan = {indices:number[]; moves:Adjustment[]; cost:number};
const rad=Math.PI/180;
const db=(v:number)=>20*Math.log10(Math.max(v,1e-12));
const amp=(v:number)=>10**(v/20);
const sum=(xs:number[])=>xs.reduce((a,x)=>a+x,0);
const mean=(xs:number[])=>sum(xs)/xs.length;
const none:Adjustment={us:0};
export const peqCost=(v:PeqAudit)=>v.score_db+sum(v.points.filter(p=>!p.fixed).map(p=>
  (p.penalty_db??0)+.06*Math.max(0,p.net_ratio??.25)));
export function acoustic(b:Channel,h:Inspection,grid:number[],delay:number):Part{
  return {mag:h.magnitude.map((x,j)=>x+b.mag[j]),confidence:b.confidence,
    phase:h.phase.map((x,j)=>x+b.phase[j]-360*grid[j]*delay)};
}
export function loss(p:PairSample){
  const r=amp(-Math.abs(p.low-p.high));
  return -10*Math.log10(Math.max(1e-12,1-2*r*(1-Math.cos(p.delta*rad))/(1+r)**2));
}
export function samples(a:Part,b:Part,grid:number[],hz:number){
  const out:PairSample[]=[];
  for(let j=0;j<grid.length;j++){
    const f=grid[j];
    if(Math.abs(Math.log2(f/hz))>.65||a.mag[j]<-130||b.mag[j]<-130)continue;
    out.push({f, low:a.mag[j], high:b.mag[j],delta:wrap(a.phase[j]-b.phase[j]),
      reliability:Math.min(a.confidence[j],b.confidence[j])});
  }
  return out;
}
export function edgeMetrics(data:PairSample[],hz:number){
  const mid=data.find(p=>p.f===hz);
  const core=data.filter(p=>Math.abs(Math.log2(p.f/hz))<=1/6);
  const trusted=core.filter(p=>(p.reliability??1)>.2);
  if(!mid||core.length<10||trusted.length<core.length*.5||
    !trusted.some(p=>p.f<.98*hz)||!trusted.some(p=>p.f>1.02*hz)||
    Math.abs(mid.low-mid.high)>15||(mid.reliability??1)<.1)
    throw Error("Недостаточно надёжное перекрытие / Unreliable overlap · "+hz+" Hz");
  return {...metrics(data,hz),hz,center:loss(mid),delta:wrap(mid.delta),
    worst:Math.max(...core.map(loss)),trust:mean(core.map(p=>p.reliability??1))};
}
type EdgeReport=ReturnType<typeof edgeMetrics>;
const edgeCost=(r:EdgeReport)=>1.5*r.loss+.4*r.center+.35*r.worst;
const moveCost=(m:Adjustment,hz:number)=>.015*(m.us*hz/200000)**2+
  (m.trim?.offset??0)**2*.000015+(m.trim?.slope??0)**2*.0000015;
function predict(data:PairSample[],hz:number,m:Adjustment) {
  const ts=m.trim?[m.trim]:[];
  return edgeMetrics(data.map(p=>({...p,delta:wrap(p.delta+.00036*p.f*m.us-trimDegrees(ts,p.f))})),hz);
}
function fits(data:PairSample[],e:Edge){
  const base=edgeMetrics(data,e.hz);
  const fit=fitPhase(data,e.hz,e.edge);
  const delay=fit.limit?none:{us:fit.us};
  const choices:Adjustment[]=[none,delay];
  if(!fit.limit) {
    for(const factor of [.5,1]){
      const trim={...fit.trim,offset:fit.trim.offset*factor,slope:fit.trim.slope*factor};
      if(Math.abs(trim.offset)+Math.abs(trim.slope)>.05)choices.push({us:fit.us,trim});
    }
  }
  const variants=choices.map(m=>({m,cost:edgeCost(predict(data,e.hz,m))+moveCost(m,e.hz)}));
  const best=(xs:typeof variants)=>xs.reduce((a,b)=>a.cost<=b.cost?a:b);
  return {base, delay:best(variants.slice(0,2)), phase:best(variants), limit:fit.limit};
}
function summed(parts:Part[],grid:number[]) {
  const curve:number[]=[],weights:number[]=[];
  for(let j=0;j<grid.length;j++){
    let x=0,y=0,w=0,power=0;
    for(const p of parts) {
      const m=amp(p.mag[j]),a=p.phase[j]*rad;
      x+=m*Math.cos(a);y+=m*Math.sin(a);w+=m*p.confidence[j];power+=m;
    }
    curve.push(db(Math.hypot(x,y)));weights.push(w/Math.max(1e-12,power));
  }
  const weight=sum(weights);
  if(!(weight>0))throw Error("Нет надёжных точек / No reliable samples");
  const avg=mean(curve),level=sum(curve.map((x,j)=>x*weights[j]))/weight;
  const sigma=Math.sqrt(mean(curve.map(x=>(x-avg)**2)));
  const weighted=Math.sqrt(sum(curve.map((x,j)=>(x-level)**2*weights[j]))/weight);
  return {curve,sigma,weighted,level};
}
export function safeImpulse(v:Inspection,base:Inspection,zone:number){
  return v.floor_db<=Math.max(-85,base.floor_db+3)&&v.pre_energy_db<=Math.max(-75,base.pre_energy_db+3)
    &&v.pre_ms<=base.pre_ms+Math.max(.10,zone*.04) &&v.post_ms<=base.post_ms+Math.max(.30,zone*.08)
    &&v.peak_boost_db<=base.peak_boost_db+.50;
}
export function edits(ch:Channel[],p:Plan,share:number){
  let move=0;
  const edits=ch.map((b,i)=>{
    if(i)move+=p.moves[i-1].us;
    const trims=b.trims.map(t=>({...t}));
    for(const [m,s] of [[p.moves[i-1],share],[p.moves[i],share-1]] as const){
      if(!m?.trim||!s)continue;
      const t=m.trim,prev=trims.find(v=>v.edge===t.edge);
      if(prev){
        if(Math.abs(prev.hz-t.hz)>.01)throw Error("Существующая коррекция относится к другому разделу");
        prev.offset+=s*t.offset;prev.slope+=s*t.slope;
      }else trims.push({...t,offset:s*t.offset,slope:s*t.slope});
    }
    return {id:b.id,delay:b.delay+move/1e6,trims};
  });
  const common=Math.min(0,...edits.map(e=>e.delay));
  if(move!==0 || p.moves.some(m=>m.us!==0))for(const e of edits)e.delay-=common;
  if(edits.some(e=>!Number.isFinite(e.delay)||Math.abs(e.delay)>10))throw Error("Недопустимая задержка");
  return edits;
}
export function report(grid:number[],ch:Channel[],edges:Edge[],p:Plan,edit:ReturnType<typeof edits>,h:Inspection[]){
  const parts=ch.map((b,i)=>acoustic(b,h[i],grid,edit[i].delay));
  const joints=edges.map(({hz},i)=>edgeMetrics(samples(parts[i],parts[i+1],grid,hz),hz));
  const bands=ch.map((b,i)=>{
    const {phase,magnitude,...fir}=h[i];
    return {...edit[i],name:b.name,variant:p.indices[i],fir,audit:b.options[p.indices[i]].audit};
  });
  const full=summed(parts,grid);
  const score=sum(bands.map(v=>peqCost(v.audit)))+sum(joints.map(edgeCost))+
    sum(p.moves.map((m,i)=>moveCost(m,edges[i].hz)))+1.6*full.weighted;
  return {...full,score,joints,bands};
}
export type JointReport=ReturnType<typeof report>;
export function safeResult(a:JointReport,b:JointReport){
  return a.sigma<=b.sigma+.02 && a.joints.every((x,i)=>{
    const y=b.joints[i];
    return x.center<=y.center+.005&&x.worst<=y.worst+.01&&x.loss<=y.loss+.005;
  });
}

// Fit the entire chain. Each state identifies a single shared PEQ choice
// for the middle driver. Edge delays accumulate along the chain. Prediction
// only shortlists plans; acceptance uses the actual, rotated export FIRs.
export async function searchJoint(grid:number[],ch:Channel[],edges:Edge[],
  inspect:(i:number,k:number,trims:PhaseTrim[])=>Promise<Inspection>){
  if(ch.length<2||edges.length!==ch.length-1||ch.some(b=>!b.options.length))throw Error("Missing adjacent bands");
  const base:Plan={indices:ch.map(()=>0),moves:edges.map(()=>none),cost:0};
  const h0=ch.map(b=>b.options[0].fir);
  const baseline=report(grid,ch,edges,base,edits(ch,base,1),h0);
  const resp=ch.map(b=>b.options.map(o=>acoustic(b,o.fir,grid,b.delay)));
  const cache=new Map<string,ReturnType<typeof fits>|null>();
  function pair(i:number,l:number,r:number){
    const key=[i,l,r].join("/");
    if(!cache.has(key)){
      try{cache.set(key,fits(samples(resp[i][l],resp[i+1][r],grid,edges[i].hz),edges[i]));}
      catch(e){if(!l&&!r)throw e;cache.set(key,null)}
    }
    return cache.get(key);
  }
  const limits=edges.filter((_,i)=>pair(i,0,0)?.limit).map(e=>e.hz);
  const keep=ch.map((b,i)=>b.options.map((o,k)=>k===0||safeImpulse(o.fir,h0[i],b.zone)));
  let tested=0,rejected=0;
  const candidates:Plan[]=[];
  for(const mode of ["phase","delay"] as const){
    let beam:Plan[]=ch[0].options.flatMap((v,k)=>keep[0][k]?[{indices:[k],moves:[],cost:peqCost(v.audit)}]:[]);
    for(let i=0;i<edges.length;i++){
      const next:Plan[]=[];
      for(const p of beam)for(const [k,o] of ch[i+1].options.entries()){
        if(!keep[i+1][k])continue;
        const fit=pair(i,p.indices[i],k);
        if(!fit)continue;
        const choice=fit[mode];
        next.push({indices:[...p.indices,k],moves:[...p.moves,choice.m],cost:p.cost+peqCost(o.audit)+choice.cost});
      }
      beam=next.sort((a,b)=>a.cost-b.cost).slice(0,64);
    }
    candidates.push(...beam);
    candidates.push({...base,moves:edges.map((_,i)=>pair(i,0,0)![mode].m)});
  }
  const seen=new Set<string>(),ranked:{plan:Plan;score:number}[]=[];
  for(const p of candidates){
    const key=JSON.stringify([p.indices,p.moves]);
    if(seen.has(key))continue;
    seen.add(key);tested++;
    const parts=p.indices.map((k,i)=>{
      const v=resp[i][k],ts=p.moves[i-1]?.trim;
      const us=sum(p.moves.slice(0,i).map(m=>m.us));
      return {...v,phase:v.phase.map((a,j)=>a-.00036*grid[j]*us+(ts?trimDegrees([ts],grid[j]):0))};
    });
    const score=sum(p.indices.map((k,i)=>peqCost(ch[i].options[k].audit)))+
      sum(edges.map((e,i)=>edgeCost(edgeMetrics(samples(parts[i],parts[i+1],grid,e.hz),e.hz))+moveCost(p.moves[i],e.hz)))+
      1.6*summed(parts,grid).weighted;
    ranked.push({plan:p,score});
  }
  ranked.sort((a,b)=>a.score-b.score);
  let selected=baseline,delayOnly=baseline,phaseOnly=baseline;
  let winningPlan=base;
  const issues=new Set<string>();
  const finalists=new Set([...ranked.slice(0,4),...ranked.filter(x=>x.plan.indices.every(k=>k===0)),
    ...ranked.filter(x=>!x.plan.moves.some(m=>m.trim)).slice(0,24)]);
  let verified=0;
  let tailRejected=0;
  async function verify(plan:Plan,share:number){
    const unchanged=plan.indices.every(k=>k===0);
      try{
        const edit=edits(ch,plan,share),h:Inspection[]=[];
        for(const [i,k] of plan.indices.entries()){
          const b=ch[i];
          h.push(JSON.stringify(edit[i].trims)===JSON.stringify(b.trims)?b.options[k].fir:await inspect(i,k,edit[i].trims));
        }
        verified++;
        if(h.some((v,i)=>!safeImpulse(v,h0[i],ch[i].zone))){tailRejected++;rejected++;return;}
        const v=report(grid,ch,edges,plan,edit,h);
        if(unchanged){
          if(v.score<phaseOnly.score)phaseOnly=v;
          if(!plan.moves.some(m=>m.trim)&&v.score<delayOnly.score)delayOnly=v;
        }
        if(!safeResult(v,baseline)){rejected++;return;}
        if(v.score<selected.score-1e-6){selected=v;winningPlan=plan;}
      }catch(e){issues.add(String(e));rejected++}
  }
  for(const {plan} of finalists)await verify(plan,1);
  // Refine the best admissible PEQ + delay plan one junction at a time.
  // Also try the next phase-ranked PEQ set, even if its full rotation rang.
  const starts=[winningPlan,...ranked.filter(x=>x.plan.moves.some(m=>m.trim)).slice(0,2).map(x=>x.plan)];
  const visited=new Set<string>();
  for(const start of starts){
    const key=start.indices.join(",");
    if(visited.has(key))continue;
    visited.add(key);
    const moves=edges.map((_,i)=>pair(i,start.indices[i],start.indices[i+1])!.delay.m);
    for(let i=0;i<edges.length;i++){
      const phase=pair(i,start.indices[i],start.indices[i+1])!.phase.m;
      if(!phase.trim)continue;
      for(const fraction of [1,.5,.25,.125,.0625]){
        const trial=moves.slice();
        trial[i]={us:phase.us,trim:{...phase.trim,offset:phase.trim.offset*fraction,slope:phase.trim.slope*fraction}};
        for(const share of [1,.5,0])await verify({...start,moves:trial},share);
      }
      if(winningPlan.indices.join(",")===key)moves[i]=winningPlan.moves[i];
    }
  }
  return {baseline,delayOnly,phaseOnly,selected,winningPlan,limits,issues:[...issues],tested,verified,rejected,tailRejected,
    variants:ch.map(b=>b.options.length),pairs:cache.size,grid};
}
export type JointResult=Awaited<ReturnType<typeof searchJoint>>;
