import {L} from "./i18n";
export type Side="L"|"R";
export interface RouteRow {id:string;label:string;left:number[];right:number[];hp:number;slope:number}
export interface Routing {
  rows:RouteRow[];outputs:number;side:Side;sweep:Side;reference:number;
  reference_hp:number;reference_slope:number;gain:number;
}
export interface Draft extends Omit<Routing,"rows">{
  rows:(Omit<RouteRow,"left"|"right">&{left:string;right:string})[];
}
type Source={id:string;name:string};
export function newRouting(bands:Source[],saved?:Routing):Draft{
  const base=saved??{outputs:0,reference:0,reference_hp:0,reference_slope:24,side:"R",sweep:"R",gain:-20};
  return {...base,rows:bands.map(b=>{
    const s=saved?.rows.find(r=>r.id===b.id);
    return {id:b.id,label:s?.label??b.name,left:s?.left.join(" ")??"",right:s?.right.join(" ")??"",hp:s?.hp??0,slope:s?.slope??24};
  })};
}
export function newBands(n:number){
  const names=n===3?["НЧ","СЧ","ВЧ"]:n===2?["НЧ","ВЧ"]:[];
  return Array.from({length:n},(_,i)=>({id:String(i),name:names[i]??L("Полоса ","Band ")+(i+1)}));
}
const parse=(s:string)=>s.trim()?s.trim().split(/[ ,]+/).map(t=>/^\d+$/.test(t)?Number(t):NaN):[];
export const physicalReference=(d:Draft)=>d.rows.find(r=>[...parse(r.left),...parse(r.right)].includes(d.reference));
// A WAV channel is a signal role. The physical side can change independently.
export function withSpeaker(d:Draft,side:Side):Draft{
  const next={...d,side};
  const ref=physicalReference(d);
  // A separate reference with its own output is not a mirrored tweeter.
  if(!ref&&d.reference>0)return next;
  const row=ref??d.rows.at(-1);
  const candidates=row?parse(side==="L"?row.right:row.left):[];
  if(side===d.side&&candidates.includes(d.reference))return next;
  const reference=candidates.length===1&&Number.isInteger(candidates[0])?candidates[0]:0;
  return {...next,reference,reference_hp:row?.hp??0,reference_slope:row?.slope??24};
}
class RoutingError extends Error{
  constructor(readonly field:string,message:string){super(message)}
}
export function routing(d:Draft,rate:number):Routing{
  const channel=(a:number)=>Number.isInteger(a)&&a>=1&&a<=d.outputs;
  const valid=(f:number,s:number)=>f>=5&&f<=40000&&f<.45*rate&&[12,24,48].includes(s);
  if(!Number.isInteger(d.outputs)||d.outputs<2||d.outputs>128)throw new RoutingError("outputs",L("Укажите число выходов ЦАП, от 2 до 128.","Enter the DAC output count, 2–128."));
  if(!channel(d.reference))throw new RoutingError("reference",L("Укажите выход референса на ЦАП.","Enter the DAC reference output."));
  if(!(d.gain>=-100&&d.gain<=0))throw new RoutingError("gain",L("Общий уровень от −100 до 0 дБ.","Trim must be between −100 and 0 dB."));
  const names=new Set(["sum"]),taken=new Set<number>();
  const rows=d.rows.map((r,i)=>{
    const label=r.label.trim(),key=label.toLowerCase();
    if(!label||label.length>80||names.has(key))throw new RoutingError("name"+i,L("Нужны уникальные названия. SUM зарезервировано.","Use unique names. SUM is reserved."));
    names.add(key);
    const left=parse(r.left),right=parse(r.right);
    for(const [index,ch] of [...left,...right].entries()){
      if(!channel(ch)||taken.has(ch))throw new RoutingError((index<left.length?"L":"R")+i,label+L(" · проверьте выходы и повторы"," · check for invalid or repeated outputs"));
      taken.add(ch);
    }
    const active=d.side==="L"?left:right;
    if(!active.length)throw new RoutingError(d.side+i,label+L(" · укажите выход стороны "," · missing output for ")+d.side);
    if(active.includes(d.reference))throw new RoutingError("reference",label+L(" · выход референса занят измеряемой полосой"," · reference overlaps the measured band"));
    if(!valid(r.hp,r.slope))throw new RoutingError("hp"+i,label+L(" · проверьте ФВЧ защиты"," · check protective high-pass"));
    return {...r,label,left,right};
  });
  const r=physicalReference(d);
  const reference_hp=r?.hp??d.reference_hp,reference_slope=r?.slope??d.reference_slope;
  if(!valid(reference_hp,reference_slope))throw new RoutingError("reference_hp",L("Укажите ФВЧ отдельного динамика референса.","Set the reference driver high-pass."));
  return {...d,rows,reference_hp,reference_slope};
}
export function routeCheck(d:Draft,rate:number){
  try{return {value:routing(d,rate)}}catch(e){return {error:(e as Error).message,field:e instanceof RoutingError?e.field:undefined}}
}
export const referenceInput=(q:Pick<Routing,"sweep">)=>q.sweep==="R"?"L":"R";
export const chosenOutputs=(q:Routing,b:RouteRow)=>q.side==="L"?b.left:b.right;
export const preset=(name:string,row:RouteRow)=>name+" · "+row.label;

// Keep the same protective transfer in measurement, SUM and final playback.
// Do not invert it. The source for phase remains the actual measured IR.
export interface Protection{
  wavTiming?:import("./hqp-timing").WavTiming|null;
  project:string;profile:string;outputs:number[];reference:number;input:Side;side:Side;
  hp:number;slope:number;ref_hp:number;ref_slope:number;gain:number;rate:number;
}
export function protection(name:string,q:Routing,b:RouteRow,rate:number):Protection{
  return {project:name,profile:preset(name,b),outputs:[...chosenOutputs(q,b)],reference:q.reference,
    input:q.sweep,side:q.side,hp:b.hp,slope:b.slope,ref_hp:q.reference_hp,ref_slope:q.reference_slope,gain:q.gain,rate};
}
export function trustFloor(p?:Protection){
  if(!p)return 0;
  // Digital Linkwitz-Riley |H| = 1/(1 + (tan(wc/2)/tan(w/2))^N).
  // Only fit where protection attenuation is at most 1 dB.
  if(!(p.hp>=5&&p.hp<p.rate*.45&&[12,24,48].includes(p.slope)))return Infinity;
  const k=(10**(1/20)-1)**(-6/p.slope);
  return p.rate/Math.PI*Math.atan(k*Math.tan(Math.PI*p.hp/p.rate));
}
