import type {DriverModel,Geometry,Driver} from "./geometry";
import type {Draft,Side} from "./hqp";
import {L} from "./i18n";

export const modelKey=(u?:DriverModel)=>u?JSON.stringify([u.maker,u.model,u.variant??""].map(v=>v.trim().normalize("NFC").toLowerCase())):"";
export const modelTitle=(u:DriverModel)=>[u.maker,u.model,u.variant].filter(Boolean).join(" · ");
export function assignModel(d:Driver,u?:DriverModel):Driver{
  const own=d.diameter_custom||(!d.unit&&d.diameter_mm!=null&&d.diameter_mm!==u?.diameter_mm);
  const {diameter_custom,unit,...rest}=d;
  return {...rest,diameter_mm:own?d.diameter_mm:u?.diameter_mm,...(u?{unit:u,...(own?{diameter_custom:true}:{})}:{})};
}
export function sideGeometry(g:Geometry|undefined,side:Side){
  if(!g)return;
  if(g.side===side)return g;
  if(g.other?.side===side)return g.other;
}
export function recommendations(g:Geometry|undefined,d:Draft){
  const side=sideGeometry(g,d.side);
  return d.rows.map((row,i)=>{
    const heads=side?.drivers.filter(x=>x.band_id===row.id)??[];
    const opposite:Side=d.side==="L"?"R":"L";
    const ref=d.reference>0&&row[opposite==="L"?"left":"right"].trim().split(/[ ,]+/).map(Number).includes(d.reference);
    const others=ref?sideGeometry(g,opposite)?.drivers.filter(x=>x.band_id===row.id):undefined;
    const all=[...heads,...others??[]];
    const reasons=[...new Set(all.map(x=>x.unit?modelTitle(x.unit)+(x.unit.protection?" · "+x.unit.protection.source:""):L("модель не указана","missing model")))];
    const info={i,label:row.label,ref,heads:all.length,reasons,error:undefined,value:undefined};
    if(!heads.length||ref&&!others?.length)return {...info,error:L("Укажите головки в геометрии","Set drivers in geometry")+" · "+(!heads.length?d.side:opposite)};
    const rules=all.map(x=>x.unit?.protection);
    const first=rules[0];
    if(!first||rules.some(x=>!x))return {...info,error:L("Нет рекомендации для каждой головки. Укажите ФВЧ вручную.","Missing model guidance. Enter protection manually.")};
    if(rules.some(x=>x!.slope!==first.slope))return {...info,error:L("Разные крутизны. Согласуйте ФВЧ вручную.","Different slopes. Review protection manually.")};
    return {...info,value:{hp:Math.max(...rules.map(x=>x!.hp)),slope:first.slope}};
  });
}
// Bind prior measurement receipts to the exact set of models. Legacy projects
// without any models keep their b162 stamp.
export function modelStamp(g?:Geometry){
  const rows=[g,g?.other].flatMap(s=>s?.drivers.map(d=>[s.side,d.band_id,d.unit??null])??[]);
  return rows.some(r=>r[2])?JSON.stringify(rows):"";
}
