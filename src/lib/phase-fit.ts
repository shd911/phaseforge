// Unit: degrees. The taper must agree with fir/studio.rs. Corrections
// from different junctions add, a new pass on the same junction replaces it.
export interface PhaseTrim {edge:string; hz:number; offset:number; slope:number}
export function trimDegrees(ts:readonly PhaseTrim[], f:number) {
  let v=0;
  for(const t of ts){
    const x=Math.log2(f/t.hz);
    if(Math.abs(x)<1) v+=(t.offset+t.slope*x)*Math.cos(Math.PI*x/2)**4;
  }
  return v;
}
export const wrap=(a:number)=>a-360*Math.round(a/360);
export type PairSample={f:number; low:number; high:number; reliability?:number; delta:number};
const rad=Math.PI/180;
// Weight the overlapping acoustic *pressure* of both branches. Reject
// nulls, deep stop bands and samples dominated by one driver.
export function overlap(data:PairSample[],hz:number){
  const range=data.filter(p=>Math.abs(Math.log2(p.f/hz))<=0.65 && [p.low,p.high,p.delta].every(Number.isFinite));
  const peak=Math.max(...range.map(p=>p.low+p.high));
  const pts=range.filter(p=>Math.abs(p.low-p.high)<22&&p.low+p.high>peak-36)
    .map(p=>({...p,w:(p.reliability??1)*10**((p.low+p.high-peak)/20)*Math.cos(Math.log2(p.f/hz)*Math.PI/1.4)**2}));
  if(pts.length<10||!pts.some(p=>p.f<hz*.98)||!pts.some(p=>p.f>hz*1.02))
    throw Error("Нет надёжного перекрытия по обе стороны раздела / Insufficient overlap");
  const w=pts.reduce((s,p)=>s+p.w,0);
  if(!(w>0) || pts.filter(p=>p.w>0).length<10)throw Error("Нет надёжных точек / Missing reliable samples");
  return pts.map(p=>({...p,w:p.w/w}));
}
export function metrics(data:PairSample[],hz:number){
  const pts=overlap(data,hz);
  let rms=0, power=0, ideal=0;
  for(const p of pts){
    const q=10**((p.low-p.high)/20);
    rms+=p.w*wrap(p.delta)**2;
    power+=p.w*(q+1/q+2*Math.cos(rad*p.delta));
    ideal+=p.w*(q+1/q+2);
  }
  return {rms:Math.sqrt(rms),loss:-10*Math.log10(Math.max(1e-14,power/ideal))};
}
export function fitPhase(data:PairSample[],hz:number,edge:string){
  const pts=overlap(data,hz);
  // Positive is later on the upper driver. Search the local branch only,
  // retaining user polarity. Do not chase a one-period delay alias.
  const bound=Math.min(2000,Math.floor(450000/hz));
  let us=0,best=Infinity;
  for(let n=-bound;n<=bound;n++){
    const score=pts.reduce((s,p)=>s+p.w*(1-Math.cos((p.delta+.00036*p.f*n)*rad)),0)+.00001*(n/bound)**2;
    if(score<best){best=score;us=n}
  }
  // Smooth two-parameter robust regression on the residual of delay.
  // No per-bin inversion. Down-weight outliers in the wrapped phase.
  let offset=0,slope=0;
  for(let iter=0;iter<4;iter++){
    let aa=.012,ab=0,bb=.006,ay=0,by=0;
    for(const p of pts){
      const x=Math.log2(p.f/hz),a=Math.cos(x*Math.PI/2)**4,b=a*x;
      const y=wrap(p.delta+.00036*p.f*us), err=y-a*offset-b*slope;
      const w=p.w*Math.min(1,22/Math.max(.001,Math.abs(err)));
      aa+=w*a*a; ab+=w*a*b; bb+=w*b*b; ay+=w*a*y; by+=w*b*y;
    }
    const det=aa*bb-ab*ab;
    offset=Math.max(-65,Math.min(65,(ay*bb-by*ab)/det));
    slope=Math.max(-100,Math.min(100,(by*aa-ay*ab)/det));
  }
  return {us,limit:Math.abs(us)===bound,trim:{edge,hz,offset,slope}};
}
export function scaledTrim(current:PhaseTrim[]|undefined, t:PhaseTrim, share:number){
  const result=(current??[]).filter(v=>v.edge!==t.edge);
  if(share && Math.abs(t.offset)+Math.abs(t.slope)>.01)
    result.push({...t,offset:share*t.offset,slope:share*t.slope});
  return result;
}
