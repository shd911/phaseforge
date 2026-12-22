import {commonWavTiming} from "../lib/hqp-timing";
import {invoke} from "@tauri-apps/api/core";
import {appState,exportSampleRate} from "../stores/bands";
import {currentProjectPath,projectDir} from "../lib/project-io";
import {fillRoutes,readRoutingXml} from "../lib/hqp-import";
import {newRouting,withSpeaker} from "../lib/hqp";
import {currentPackage,forgetPackage} from "../lib/measurement-package";
import {summary,type RewTrace} from "../lib/rew";
import {requireThat as guard,type Args} from "./schema";

interface Entry {relative:string;file_id:string;sha256:string;wav?:{rate_hz:number;frames:number;channels:number}}
export async function filesReport(){
  const p=currentPackage(),projectPath=currentProjectPath();
  guard(projectDir()&&p&&projectPath,"Select the Mac and project with the original package");
  const id=p.folder.split("/").at(-1);
  const count=appState.hqp?.rows.length??0;
  guard(id&&count>0&&count===appState.bands.length,"Package routing missing");
  const receipt=JSON.stringify(p);
  const required=["settings-with-profiles.xml","protection/ref.wav",
    ...Array.from({length:count},(_,i)=>"protection/"+String(i+1).padStart(2,"0")+".wav")];
  const hashes=p.hashes??{};
  const timing=commonWavTiming(p.wavTiming,exportSampleRate(),appState.hqp);
  const timingStatus=timing?"valid":p.wavTiming==null?"missing":"invalid";
  const complete=Array.isArray(p.channels)&&p.channels.length===count&&
    Object.keys(hashes).length===required.length&&required.every(k=>typeof hashes[k]==="string"&&/^[a-f0-9]{64}$/.test(hashes[k]));
  const {files,unavailable=[]}=await invoke<{files:Entry[];unavailable?:{relative:string}[]}>("project_files",{projectPath,offset:0,length:0});
  const rows=[];
  for(const path of required){
    const relative="HQPlayer/"+id+"/"+path;
    const file=files.find(f=>f.relative===relative);
    const expected=hashes[path];
    const base={path,expected:typeof expected==="string"&&/^[a-f0-9]{64}$/.test(expected)?expected:null,file_id:file?.file_id};
    if(unavailable.some(f=>f.relative===relative)){rows.push({...base,status:"unavailable",issues:["unavailable"]});continue}
    if(!file){rows.push({...base,status:"missing",issues:["missing"]});continue}
    if(!base.expected){rows.push({...base,status:"missing digest",issues:["missing digest"]});continue}
    try{
      const data=await invoke<Entry>("project_files",{projectPath,fileId:file.file_id,offset:0,length:0});
      const wav=data.wav;
      const issues:string[]=[];
      if(data.relative!==relative)issues.push("file changed");
      if(data.sha256!==expected)issues.push("hash mismatch");
      let format=false;
      if(path.endsWith(".wav")){
        if(!wav)issues.push("missing WAV metadata");
        else{
          if(!Number.isSafeInteger(wav.frames)||wav.frames<=0)issues.push("invalid frames");
          if(wav.channels!==1)issues.push("not mono");
          if(wav.rate_hz!==exportSampleRate())issues.push("rate mismatch");
        }
        format=issues.some(x=>x!=="file changed"&&x!=="hash mismatch");
        if(!timing)issues.push("timing "+timingStatus);
        else if(wav&&wav.frames!==timing.taps)issues.push("length mismatch");
      }
      const status=issues[0]==="file changed"||issues[0]==="hash mismatch"?issues[0]:
        format?"format mismatch":issues[0]??"ok";
      rows.push({...base,status,sha256:data.sha256,wav,issues});
    }catch{rows.push({...base,status:"unavailable",issues:["unavailable"]})}
  }
  guard(JSON.stringify(currentPackage())===receipt&&projectPath===currentProjectPath(),"Package changed");
  const frames=rows.flatMap(row=>"wav" in row&&row.wav?[row.wav.frames]:[]);
  const equal=frames.length===count+1?new Set(frames).size===1:null;
  if(equal===false)for(const row of rows){
    if(!("wav" in row)||!row.wav)continue;
    row.issues.push("unequal lengths");
    if(row.status==="ok")row.status="length mismatch";
  }
  const hashesMatch=complete&&rows.every(x=>"sha256" in x&&x.sha256===x.expected&&x.status!=="file changed");
  const matched=hashesMatch&&rows.every(x=>x.status==="ok");
  return {id,source:"local project",receipt:timing??null,timing_status:timingStatus,files:rows,complete,hashes_match:hashesMatch,
    verified:matched&&equal===true&&!!timing,equal_length:equal};
}
async function source(a:Args){
  const projectPath=currentProjectPath();
  guard(projectPath&&projectDir()&&!!a.file_id===!!a.sha256,"Select file ID and digest together");
  if(!a.file_id){
    const stored=await invoke<{xml:string;name:string;sha:string}|null>("measurement_asset",{projectPath,kind:"source"});
    guard(stored?.xml,"No template in project");return stored;
  }
  const request={projectPath,fileId:a.file_id,sha:a.sha256};
  const row=await invoke<Entry>("project_files",{...request,offset:0,length:0});
  guard(/^(plan|inbox)\/.*\.xml$/i.test(row.relative),"Select XML in plan or inbox");
  const xml=await invoke<string>("project_text",request);
  return {name:row.relative.split("/").pop()!,xml,sha:a.sha256};
}
export async function sourcePreview(a:Args){
  const {name,xml,sha}=await source(a),plan=readRoutingXml(xml);
  const profile=plan.profiles[a.profile_index??0];
  guard(profile,"Unknown profile");
  const base=newRouting(appState.bands,appState.hqp);
  const draft=withSpeaker(fillRoutes({...base,outputs:a.outputs},profile),base.side);
  return {name,sha,outputs:plan.outputs,physical_outputs:a.outputs,matched:plan.outputs===a.outputs,draft,
    profiles:plan.profiles.map(({name,rate,reason,disabled,groups})=>({name,rate,reason,disabled,
      groups:groups.map(g=>g.lines.map(({side,out,gain,delayMs})=>({side,out,gain,delayMs})))}))};
}
export async function storeSource(a:Args,check:()=>Promise<void>){
  const path=currentProjectPath(),{xml,name,sha}=await source(a);
  guard(path&&readRoutingXml(xml).outputs===a.outputs,"Physical output count differs");
  await check();
  const saved=await invoke<{sha:string}>("store_hqp_source",{projectPath:path,xml,name});
  guard(saved.sha===sha,"Check saved XML");
  forgetPackage(path);
  return {name,sha};
}
export async function savedMeasurements(){
  const saved=await invoke<{version:number;bands:{id:string;name:string;rew?:RewTrace[]}[]}>("load_project",{path:currentProjectPath()});
  return {source:"pfproj",version:saved.version,bands:saved.bands.map(b=>({band_id:b.id,name:b.name,traces:b.rew?.map(summary)??[]}))};
}
