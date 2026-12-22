import { L } from "./i18n";
import { unwrap } from "solid-js/store";
export interface Bem {
  name:string; series:string;
  plane:"unknown"|"vertical"|"horizontal"|"axisymmetric";
  reference:"unknown"|"relative_axis"|"absolute";
  frequencies_hz:number[]; angles_deg:number[]; db:number[]; phase_deg:number[];
}
export const bemInfo=(m:Bem)=>({
  name:m.name,series:m.series,plane:m.plane,reference:m.reference,
  frequencies:m.frequencies_hz.length, hz:[m.frequencies_hz[0],m.frequencies_hz.at(-1)!],
  angles_deg:unwrap(m.angles_deg),
});
export function bemCurve(m:Bem,angle:number){
  const x=unwrap(m),i=x.angles_deg.indexOf(angle),n=x.frequencies_hz.length;
  if(i<0)throw Error(L("В модели нет такого угла.","Angle not present in model."));
  return {freq:x.frequencies_hz,magnitude:x.db.slice(i*n,(i+1)*n),phase:x.phase_deg.slice(i*n,(i+1)*n)};
}
const label=(s:string)=>s.trim()&&s.length<=160&&!/[\\/\u0000-\u001f\u007f-\u009f]/.test(s);
export function parseBem(text:string,name:string) {
  if(!label(name)||text.length>16*1024*1024)throw Error(L("Проверьте имя и размер CSV.","Check CSV name and size."));
  const lines=text.trim().split(/\r?\n/);
  const separator=lines[0].includes(";")?";":",";
  const split=(s:string)=>s.split(separator).map(x=>x.trim().replace(/^"([^"]*)"$/,"$1"));
  const header=split(lines.shift()!);
  const idx=(key:string)=>header.findIndex(x=>x.toLowerCase()===key.toLowerCase());
  const fi=idx("Hz"),ai=idx("angle_deg");
  const pairs=header.flatMap((s,i)=>{
    const match=s.match(/^(?:(.+)_)?dB$/i);
    if(!match)return [];
    const series=match[1]??"dB",j=idx((match[1]?match[1]+"_":"")+"phase_deg");
    return j>=0&&label(series)?[{series,i,j}]:[];
  });
  if(fi<0||ai<0||!pairs.length||pairs.length>32||
    new Set(header.map(x=>x.toLowerCase())).size!==header.length||
    new Set(pairs.map(p=>p.series.toLowerCase())).size!==pairs.length)
    throw Error(L("Нужны Hz, angle_deg и парные столбцы dB, phase_deg с одинаковым префиксом.","Expected Hz, angle_deg and matching dB, phase_deg columns."));
  if(lines.length>262144)throw Error(L("Слишком много точек BEM.","Too many BEM points."));
  const fs=new Set<number>(), angles=new Set<number>();
  const samples=new Map<string,string[]>();
  function numeric(s:string){
    const v=separator===";"?s.replace(",","."):s;
    return /^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?$/i.test(v)?Number(v):NaN;
  }
  for(const [k,line] of lines.entries()){
    const cells=split(line),f=numeric(cells[fi]??""),a=numeric(cells[ai]??"");
    if(cells.length!==header.length||!(f>=1e-6&&f<=1e7&&Math.abs(a)<=180)||
       samples.has(f+"/"+a))throw Error(L("Ошибка сетки или повтор в строке ","Invalid or duplicate grid row ")+(k+2));
    samples.set(f+"/"+a,cells); fs.add(f);angles.add(a);
  }
  if(fs.size<2||angles.size>1441||fs.size*angles.size!==samples.size)
    throw Error(L("Нужна полная сетка частот и углов без пропусков.","Missing frequencies or angles in the grid."));
  const asc=(a:number,b:number)=>a-b;
  const frequencies_hz=[...fs].sort(asc),angles_deg=[...angles].sort(asc);
  return {series:pairs.map(p=>p.series),model(series:string):Bem{
    const pair=pairs.find(p=>p.series===series);
    if(!pair)throw Error("BEM series");
    const db:number[]=[],phase_deg:number[]=[];
    for(const a of angles_deg)for(const f of frequencies_hz){
      const cells=samples.get(f+"/"+a)!;
      const m=numeric(cells[pair.i]),p=numeric(cells[pair.j]);
      if(!(Math.abs(m)<=1000&&Math.abs(p)<=1e9))throw Error(L("Проверьте значения BEM","Check BEM values")+" · "+f+" Hz / "+a+"°");
      db.push(m);phase_deg.push(p);
    }
    return {name,series,plane:"unknown",reference:"unknown",frequencies_hz,angles_deg,db,phase_deg};
  }};
}
