// Offline HQPlayer Desktop routing review. Paths in the XML are labels only.
import {STANDARD_SAMPLE_RATES} from "./types";
import {L} from "./i18n";
import type {Draft,Side} from "./hqp";

export type Line={out:number,side:Side,gain:number,process:string,delayMs?:number,file:string,folder:string,stem:string,role?:"protection"|"playback",ordinal?:number};
export type Group={lines:Line[],key:string};
export type Profile={name:string,main:boolean,disabled:boolean,groups:Group[],skipped:number[],different:number[],reason?:string,rate?:number,rateIssue?:string};
export type ImportPlan={outputs:number,profiles:Profile[]};
export const XML_LIMIT=8*1024*1024;
const children=(e:Element,tag:string)=>Array.from(e.children).filter(x=>x.tagName===tag);
const integer=(s:string|null)=>s!==null&&/^\d+$/.test(s.trim())?Number(s):NaN;
const invalid=()=>new Error(L("Нужна экспортированная матрица HQPlayer Desktop в XML.","Select an exported HQPlayer Desktop matrix XML."));
function pipeline(p:Element,out:number,side:Side,gain:number):Line{
  const process=p.getAttribute("process")??"";
  const delay=process.match(/(?:^|,)\s*delay:t=([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?=,|$)/i);
  const paths=Array.from(process.matchAll(/(?:^|,)\s*(?:"([^"]+\.wav)"|([^,"]+\.wav))\s*(?=,|$)/gi),m=>(m[1]||m[2]).replaceAll("\\","/"));
  const parts=paths.length===1?paths[0].split("/"):[];
  const file=parts.pop()??"",parent=parts.pop()??"";
  const role=parent==="playback"||parent==="protection"?parent:undefined;
  const folder=(role||parent==="export")&&parts.length?parts.pop()!:parent;
  const stem=file.replace(/\.wav$/i,"").replace(/_\d{4,6}_\d+(?:_.*)?$/,"");
  const ordinal=role&&/^\d{2}$/.test(stem)?Number(stem):undefined;
  return {out,side,gain,process,delayMs:delay?Number(delay[1])*1000:undefined,file,folder,stem,role,ordinal};
}
function profile(node:Element,outputs:number):Profile{
  const main=node.tagName==="matrix";
  const result:Profile={main,name:node.getAttribute("name")||"—",disabled:node.getAttribute("enabled")==="0",groups:[],skipped:[],different:[]};
  const grouped=new Map<string,Group>(),seen=new Set<number>();
  for(const p of children(node,"pipeline")){
    const ch=integer(p.getAttribute("channel")),source=integer(p.getAttribute("source"));
    const mix=p.hasAttribute("mixdown")?integer(p.getAttribute("mixdown")):ch;
    const gain=Number(p.getAttribute("gain")??0);
    if(!(ch>=0&&ch<128)||seen.has(ch)||!Number.isFinite(gain)){
      result.reason=L("Проверьте номера и повторы каналов в XML.","Invalid or duplicate channels in XML.");break;
    }
    seen.add(ch);
    if(gain<=-120||p.getAttribute("enabled")==="0"||p.getAttribute("mute")==="1"){
      if(ch<outputs)result.skipped.push(ch+1);
      continue;
    }
    if(mix!==ch && (ch<outputs||mix<outputs)){
      result.reason=L("Есть переназначение Mixdown. Укажите выходы вручную.","Remapped Mixdown detected. Map outputs manually.");break;
    }
    if(ch>=outputs)continue;
    if(source!==0&&source!==1){result.skipped.push(ch+1);continue}
    const line=pipeline(p,ch+1,source===0?"L":"R",gain);
    // Only identical processing can form a group. Never pair by channel parity.
    const key=line.file?line.process:"out:"+line.out;
    let group=grouped.get(key);
    if(!group){group={key,lines:[]};grouped.set(key,group)}
    group.lines.push(line);
  }
  result.groups=Array.from(grouped.values());
  if(!result.groups.length&&!result.reason)result.reason=L("Нет явных стереомаршрутов.","No explicit stereo routes.");
  return result;
}
export function readRoutingXml(xml:string):ImportPlan{
  if(xml.length>XML_LIMIT||/<!DOCTYPE|<!ENTITY|\u0000|\ufffd/i.test(xml))throw invalid();
  const doc=new DOMParser().parseFromString(xml,"application/xml");
  const root=doc.documentElement;
  if(!root||doc.querySelector("parsererror")||root.tagName!=="hqplayer")throw invalid();
  const engines=children(root,"engine");
  if(engines.length!==1)throw invalid();
  const e=engines[0],outputs=integer(e.getAttribute("channels"));
  if(!(outputs>=2&&outputs<=128))throw Error(L("Проверьте число каналов в engine (2–128).","Check engine channels (2–128)."));
  const main=children(e,"matrix"),nodes=[...main,...children(e,"matrix_profile")];
  if(main.length>1||!nodes.length)throw invalid();
  const profiles=nodes.map(m=>profile(m,outputs));
  // Read the PCM default, never the SDM bitrate. Only the selected matrix's
  // active WAVs can contradict it. Filenames alone do not establish the rate.
  const defaults=children(e,"defaults");
  const rate=defaults.length===1?integer(defaults[0].getAttribute("samplerate")):NaN;
  for(const p of profiles){
    if(p.disabled||p.reason)continue;
    if(!STANDARD_SAMPLE_RATES.includes(rate)){
      p.rateIssue=L("В XML нет однозначной поддерживаемой частоты WAV. Проверьте частоту вручную.",
        "No unambiguous supported WAV rate in XML. Check the rate manually.");
      continue;
    }
    const conflict=p.groups.some(g=>g.lines.some(l=>{
      const tag=l.file.match(/_(\d{4,6})_\d+(?:_[^.]*)?\.wav$/i);
      return tag&&Number(tag[1])!==rate;
    }));
    if(conflict)p.rateIssue=L("Частота в XML отличается от имён WAV выбранной матрицы. Проверьте частоту вручную.",
      "XML rate conflicts with this matrix’s WAV names. Check the rate manually.");
    else p.rate=rate;
  }
  // Same display name is not a stable identifier. Compare actual signal paths.
  const first=profiles[0];
  if(first.main){
    const lines=(p:Profile)=>new Map(p.groups.flatMap(g=>g.lines.map(l=>[l.out,l] as const)));
    const a=lines(first);
    for(const saved of profiles.slice(1)){
      if(first.name!==saved.name)continue;
      const b=lines(saved);
      for(let i=1;i<=outputs;i++){
        const x=a.get(i),y=b.get(i);
        if(x?.process!==y?.process||x?.side!==y?.side||x?.gain!==y?.gain){
          saved.different.push(i);if(!first.different.includes(i))first.different.push(i);
        }
      }
    }
  }
  return {outputs,profiles};
}

// Resolve speaker roles from labels, never from DAC order. The three driver
// names below are a confirmed combination, not a rule based on cone size.
const roleNames=[
  ["нч","lf","bass","woofer"],["сч","mf","mid","midrange"],["вч","hf","high","treble","tweeter"]
];
const role=(s:string)=>roleNames.findIndex(names=>names.includes(s.toLowerCase().trim()));
const stemName=(s:string)=>s.toLowerCase().trim().replace(/wall(?:[-_ ]\d+)?$/i,"");
const driverSet=["10x4","6.5m","1.3"];

export function suggestGroups(profile:Profile,d:Draft):number[]{
  const known=profile.groups.filter(g=>g.lines[0].file&&!g.lines[0].role)
      .map(g=>stemName(g.lines[0].stem));
  const confirmed=d.rows.length===3&&driverSet.every(name=>known.includes(name))&&known.every(name=>driverSet.includes(name));
  return profile.groups.map(({lines})=>{
    const a=lines[0];
    if(!a.file||profile.disabled||profile.reason||a.role==="protection")return -1;
    if(a.role==="playback"&&a.ordinal&&a.ordinal<=d.rows.length)return a.ordinal-1;
    const stem=a.stem.toLowerCase(),name=stemName(stem);
    const bandRole=confirmed?driverSet.indexOf(name):role(name);
    const matches=d.rows.map((r,i)=>{
      const s=r.label.toLowerCase().trim();
      if(!s)return -1;
      if(stem===s||name===s||(bandRole>=0&&role(s)===bandRole))return i;
      return s.length>=3&&stem.startsWith(s)&&/^[-_ ]/.test(stem.slice(s.length))?i:-1;
    }).filter(i=>i>=0);
    return matches.length===1?matches[0]:-1;
  });
}

// Resolve one unrecognised group without disturbing manual edits on other outputs.
export function assignRoute(d:Draft,g:Group,index:number):Draft{
  if(!d.rows[index])throw invalid();
  const outputs=new Set(g.lines.map(l=>l.out));
  const rows=d.rows.map(row=>{
    const clean=(field:string)=>field.split(/[ ,]+/).filter(v=>v&&!outputs.has(Number(v))).join(" ");
    return {...row,left:clean(row.left),right:clean(row.right)};
  });
  for(const l of g.lines){
    const side=l.side==="L"?"left":"right";
    rows[index][side]=[rows[index][side],l.out].join(" ").trim();
  }
  return {...d,rows};
}

export function fillRoutes(d:Draft,p:Profile):Draft{
  if(p.reason||p.disabled)return d;
  const picks=suggestGroups(p,d);
  if(!picks.some(k=>k>=0))return d;
  let out={...d,rows:d.rows.map(r=>({...r,left:"",right:""}))};
  for(const [i,k] of picks.entries())if(k>=0)out=assignRoute(out,p.groups[i],k);
  return out;
}

export function mappedBand(d:Draft,g:Group):number{
  return d.rows.findIndex(r=>g.lines.every(l=>(l.side==="L"?r.left:r.right).split(/[ ,]+/).some(v=>Number(v)===l.out)));
}
export type OutputPlan={outputs:number;rows:{id:string;label:string;left:number[];right:number[]}[]};
export function outputPlan(d:Draft):OutputPlan{
  const taken=new Set<number>();
  function channels(text:string){
    if(!text.trim())return [];
    return text.trim().split(/[ ,]+/).map(s=>{
      const n=integer(s);
      if(!Number.isInteger(n)||n<1||n>d.outputs)
        throw Error(L("Выход ","Output ")+s+L(" вне диапазона ЦАП 1–"," outside DAC range 1–")+d.outputs);
      if(taken.has(n))throw Error(L("Повтор выхода ЦАП ","Duplicate DAC output ")+n);
      taken.add(n);return n;
    });
  }
  if(!Number.isInteger(d.outputs)||d.outputs<2||d.outputs>128)throw Error(L("Укажите число выходов ЦАП.","Enter the DAC output count."));
  const rows=d.rows.map(r=>({id:r.id,label:r.label.trim(),left:channels(r.left),right:channels(r.right)}));
  if(!taken.size)throw Error(L("Назначьте выходы.","Assign outputs."));
  return {outputs:d.outputs,rows};
}
export function recallPlan(d:Draft,p:OutputPlan):Draft{
  if(d.rows.length!==p.rows.length)throw invalid();
  const mapped={...d,outputs:d.outputs||p.outputs,rows:d.rows.map(row=>{
    const r=p.rows.find(v=>v.id===row.id);
    if(!r)throw invalid();
    return {...row,left:r.left.join(" "),right:r.right.join(" ")};
  })};
  outputPlan(mapped);
  return mapped;
}
