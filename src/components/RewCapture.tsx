import {confirm as ask} from "@tauri-apps/plugin-dialog";
import {itinerary,location as seriesLocation,startSeries,runningSeries,stopSeries,series,type SeriesPlan} from "../lib/measurement-series";
import {reportedVolume,sshHost} from "../lib/player-link";
import {remoteSession} from "../lib/remote-capture";
import {bindCapture} from "../lib/capture-controls";
import SweepChooser from "./SweepChooser";
import {verifySweep} from "../lib/measurement-sweep";
import {currentProjectPath} from "../lib/project-io";
import PlayerLink from "./PlayerLink";
import {commonWavTiming} from "../lib/hqp-timing";
import {checkPackage,currentPackage,verifiedPackage,remoteProfile,remoteSelected} from "../lib/measurement-package";
import {localPlayer,autoPlayerBlock,playerTarget,agentError,playerMac} from "../lib/player-link";
import {For,Show,createSignal,onCleanup,onMount} from "solid-js";
import {invoke} from "@tauri-apps/api/core";
import {L} from "../lib/i18n";
import {acquiring as active,setAcquiring as setActive,setPlayback} from "../stores/studio";
import {projectName} from "../lib/project-io";
import {protection,preset,chosenOutputs} from "../lib/hqp";
import {appState,exportSampleRate,isDirty} from "../stores/bands";
import {listRew,reference,timingKind,rewStamp,type RewChoice,type RewList,type RewTrace} from "../lib/rew";
import {addedMeasurement,attachCapture,referenceMismatch,blockers,checkCapture,provenance,type CaptureConfig,type CaptureOptions} from "../lib/rew-capture";

export default function RewCapture(p:{
  bandId:string; options:CaptureOptions; port:number; setPort:(n:number)=>void;
  select:(id:string)=>void; choices:(id:string)=>RewChoice[];
  add:(trace:RewTrace,list:RewList)=>void; back:()=>void;
}){
  const sum=!!p.options.sum;
  const [route,setRoute]=createSignal(p.options.route),[mode,setMode]=createSignal(p.options.mode);
  const [role,setRole]=createSignal<RewChoice["role"]>(p.options.role??"primary");
  function projectMic(side?:"L"|"R"){
    const g=appState.geometry;
    return (side?[g,g?.other].find(v=>v&&(v.side??"R")===side):g)?.mic;
  }
  const initialMic=projectMic(route()==="hqp"?appState.hqp?.side:undefined);
  const [distance,setDistance]=createSignal(p.options.clear_distance?"":String(p.options.distance_cm??(initialMic?initialMic.z_mm/10:"")));
  // Distance is the confirmed depth from this tweeter. Never invent lateral coordinates.
  function measuredMic(side?:"L"|"R"){
    const mic=projectMic(side);
    return mic&&distance()?{...mic,z_mm:Number(distance())*10}:undefined;
  }
  const [config,setConfig]=createSignal<CaptureConfig>();
  const [pending,setPending]=createSignal(false),[checked,confirm]=createSignal(false);
  const [listening,setListening]=createSignal(false);
  const [error,fail]=createSignal(""),[message,report]=createSignal("");
  const [result,setResult]=createSignal<{trace:RewTrace;list:RewList}>();
  const [stopping,setStopping]=createSignal(false);
  const external=()=>route()==="hqp", auto=()=>mode()==="auto";
  const band=()=>appState.bands.find(b=>b.id===p.bandId)!;
  const plan=()=>external()?appState.hqp:undefined;
  const row=()=>plan()?.rows.find(r=>r.id===p.bandId);
  const remote=()=>external()&&playerTarget()==="remote";
  const profile=()=>remote()?(sum?"":remoteProfile(p.bandId)??""):plan()?(sum?projectName()+" · SUM":row()?preset(projectName()!,row()!):""):"";
  const [waveError,setWaveError]=createSignal("");
  const [waveHash,setWaveHash]=createSignal("");
  const verifyFile=(c:CaptureConfig)=>verifySweep(currentProjectPath(),c,exportSampleRate(),plan()?.sweep);
  const issues=()=>{
    const c=config();if(!c)return [];
    const out=blockers(c,route(),mode(),sum);
    if(external()&&waveError()&&!referenceMismatch(c))out.unshift(waveError());
    if(external()&&!plan()&&!sum)out.unshift(L("Сначала задайте выходы, защиту и опору на шаге 5.","Set routing, protection and reference in step 5."));
    if(remote()&&(sum||!remoteSelected(p.bandId)))out.unshift(sum?
      L("В измерительном XML нет Σ. Для суммы нужен отдельный проверенный тракт.","The measurement XML has no SUM. Use a separately verified path."):
      L("Проверьте пакет и выберите профиль измеряемой полосы через агент.","Verify the package and select the measured band via the agent."));
    if(external()&&auto()&&isDirty())out.push(L("Сохраните схему проекта перед автозапуском.","Save routing before automatic playback."));
    if(external()&&auto()&&!localPlayer()&&!remote())out.unshift(autoPlayerBlock());
    if(external()&&auto()&&(!plan()||!profile()))out.unshift(L("Подготовьте схему HQPlayer с защитой полос и опорой.","Prepare HQPlayer routing, driver protection and reference."));
    if(plan()&&auto()&&profile()!==c.player?.matrix)
      out.push(L("Выберите в HQPlayer профиль ","Select HQPlayer profile ")+profile()+L(" и нажмите «Обновить»."," and refresh."));
    return out;
  };
  const validPort=()=>Number.isInteger(p.port)&&p.port>=1024&&p.port<=65535;
  const validDistance=()=>!distance()||Number(distance())>0&&Number(distance())<=10000;
  const frozen=()=>active()||!!result();
  let generation=0,disposed=false,timer:number|undefined,startTime=0,run:number|undefined;
  let baseline:string[]=[],stamp="",confirmReady=false;
  const valid=(n:number)=>!disposed&&n===generation;
  const read=()=>checkCapture(p.port,route(),mode());
  let remoteRun:ReturnType<typeof remoteSession>|undefined;
  let permitted=()=>true;
  let closing:Promise<void>|undefined,finishing:typeof remoteRun,abortFinish=false;
  const stopRun=(id:number,cancel:boolean)=>{
    const session=remoteRun;remoteRun=undefined;
    abortFinish=cancel;
    return closing=(async()=>{
      let done=false;
      try{await invoke("rew_capture_finish",{id,cancel});done=true}
      finally{
        finishing=session;
        try{await session?.finish(!done||abortFinish||disposed||!permitted(),()=>abortFinish||disposed||!permitted())}
        finally{finishing=undefined;closing=undefined}
      }
    })();
  };
  onCleanup(()=>{
    if(runningSeries())stopSeries();disposed=true;setActive(false);generation++;window.clearTimeout(timer);
    abortFinish=true;
    if(finishing)void finishing.finish(true).catch(()=>{});
    if(run!==undefined)void stopRun(run,true).catch(()=>{});
  });
  function clear(){
    generation++;setPending(false);setConfig(undefined);confirm(false);fail("");report("");
  }
  async function refresh(launch=false){
    if(frozen())return;
    clear();
    if(!validPort())return;
    const n=generation;setPending(true);
    try{
      if(launch){
        await invoke("rew_launch");
        for(let i=0;i<15&&valid(n);i++){
          try{await listRew(p.port);break}catch{await new Promise(resolve=>window.setTimeout(resolve,800))}
        }
      }
      if(!valid(n))return;
      const s=await read();
      if(!valid(n))return;
      setWaveError("");setWaveHash("");
      if(external()){
        try{const wave=await verifyFile(s);if(valid(n))setWaveHash(wave.sha)}
        catch(e){if(valid(n))setWaveError(String(e))}
      }
      if(valid(n))setConfig(s);
    }catch(e){if(valid(n))fail(String(e))}
    finally{if(valid(n))setPending(false)}
  }
  onMount(()=>void refresh());
  function choose(id:string){
    p.select(id);confirm(false);fail("");report("");
  }
  function canAssign(){
    const t=result()?.trace;
    return t&&role()==="primary"&&(!t.measurement.phase?.length||
      !config()||timingKind(t)!==config()!.reference);
  }
  async function stop(reason="",retain=false){
    if(stopping())return;
    generation++;window.clearTimeout(timer);setStopping(true);setPending(false);
    const id=run;run=undefined;
    abortFinish=true;
    try{if(closing){void finishing?.finish(true);await closing}else if(id!==undefined)await stopRun(id,true);else if(remoteRun&&!pending()){const s=remoteRun;remoteRun=undefined;await s.finish(true)}}
    catch(e){reason+=L(" Проверьте остановку в REW и плеере. "," Verify playback and recording stopped. ")+String(e)}
    setActive(false);setStopping(false);setListening(false);confirm(false);if(!retain)setConfig(undefined);
    fail(reason);report(reason?"":auto()?L("Запрошена остановка. Проверьте REW.","Stop requested. Check REW."):
      L("Поиск остановлен. Если свип идёт, остановите его в источнике.","Stopped watching. Stop any running sweep at the source."));
  }
  async function begin(permission=()=>true,request?:{ticket:number;deadline:number}){
    const expected=config();
    if(frozen()||pending()||!expected||issues().length||!validDistance()||!checked())return;
    permitted=permission;
    const n=++generation;setPlayback(route());setActive(true);fail("");report(L("Сверка настроек…","Checking settings…"));
    stamp=rewStamp();confirmReady=false;
    try{
      if(external()){
        const wave=await verifyFile(expected);
        if(!valid(n))return;
        if(wave.sha!==waveHash())throw Error(L("Свип изменился. Обновите проверку.","Sweep changed. Refresh checks."));
      }
      if(remote()&&(!await checkPackage(undefined,waveHash())||!remoteSelected(p.bandId))){
        if(valid(n))await stop((playerMac()?.report?.queuePlan?L("Нажмите «Подготовить плейлист» перед замером.","Use Prepare playlist before measuring."):"")||playerMac()?.report?.queueProblem||agentError()||playerMac()?.report?.problem||L("Профиль полосы или WAV не подтверждены.","Band profile or WAV unconfirmed."),true);
        return;
      }
      if(!valid(n))return;
      const list=await listRew(p.port);
      if(!valid(n))return;
      baseline=list.measurements.map(x=>x.uuid);
      if(stamp!==rewStamp())throw Error(L("Проект изменился.","Project changed."));
      if(auto()){
        if(!permitted())throw Error("Signal permission revoked");
        const authorize=async()=>{
          if(request&&(!await invoke<boolean>("mcp_pending",{ticket:request.ticket})||Date.now()>=request.deadline))throw Error("Request expired");
          if(!valid(n)||!permitted()||stamp!==rewStamp())throw Error("Capture cancelled or changed");
        };
        await authorize();
        if(remote())remoteRun=remoteSession(profile(),Number(expected.player?.volume),waveHash());
        setPending(true);
        const id=await invoke<number>("rew_capture_start",{port:p.port,external:external(),localPlayer:external()&&localPlayer(),sum,expected,baseline,
          proof:external()?{project:currentProjectPath(),band:p.bandId,routing:plan(),sha:waveHash(),confirmed:checked(),...(remote()?{remote_profile:profile()}:{})}:null});
        if(!valid(n)){await stopRun(id,true);return}
        run=id;
        await authorize();
        if(!valid(n)||!permitted())throw Error("Capture cancelled");
        await invoke("rew_capture_commit",{id,play:false,ticket:request?.ticket??null});
        if(!valid(n))return;
        if(!permitted()||stamp!==rewStamp())throw Error("Capture permission revoked");
        setPending(false);setListening(external());
        report(external()?L("REW запущен. Ждём готовности к акустическому референсу.","REW armed. Waiting for timing reference readiness."):
          L("REW выполняет замер. Ожидаем результат.","REW measuring. Waiting for the result."));
      }else{
        const current=await read();
        if(!valid(n))return;
        if(!permitted())throw Error("Watch permission revoked");
        if(JSON.stringify(current)!==JSON.stringify(expected))throw Error(L("Настройки изменились. Обновите проверку.","Settings changed. Refresh checks."));
        report(external()?L("Ожидаю новый замер REW. Воспроизведением и защитой управляете вы.","Watching REW for a new measurement. You control playback and protection."):
          L("Нажмите Start в REW. Свип и запись выполняет REW.","Press Start in REW. REW handles both playback and recording."));
      }
      startTime=Date.now();
      timer=window.setTimeout(()=>void poll(n),250);
    }catch(e){if(valid(n)){setPending(false);await stop(String(e))}}
  }
  async function poll(n:number){
    if(!valid(n))return;
    try{
      if(!permitted())throw Error("Signal permission revoked");
      if(Date.now()-startTime>180000)throw Error(L("За 3 минуты результат не получен. Проверьте REW.","No result in 3 minutes. Check REW."));
      if(stamp!==rewStamp())throw Error(L("Проект изменился.","Project changed."));
      const list=await listRew(p.port);
      if(!valid(n))return;
      if(!permitted()||stamp!==rewStamp())throw Error("Review changed before signal");
      const uuid=addedMeasurement(baseline,list);
      if(listening()){
        if(uuid)throw Error(L("До старта HQPlayer появился посторонний замер.","Unexpected measurement before HQPlayer playback."));
        const playing=await invoke<boolean>("rew_capture_ready",{id:run,confirmed:confirmReady});
        if(!valid(n))return;
        if(playing){
          if(!permitted()||stamp!==rewStamp())throw Error("Review changed before signal");
          if(remoteRun)await remoteRun.play();
          else if(localPlayer())await invoke("rew_capture_commit",{id:run,play:true,ticket:null});
          else throw Error("Player changed");
          if(!valid(n))return;
        }
        if(playing){setListening(false);report(L("Свип воспроизводится в HQPlayer.","Playing the sweep in HQPlayer."))}
      }else if(uuid){
        const current=await checkCapture(p.port,route(),"manual");
        if(!valid(n))return;
        const settings=config()!;
        const same=(c:CaptureConfig)=>JSON.stringify([c.playback,c.reference,c.offset,c.rate,c.mic,c.input,c.wav,c.refIn,c.refOut,c.channel,c.output,c.sweep,c.level]);
        if(same(settings)!==same(current))throw Error(L("Тракт изменился. Проверьте результат в списке REW.","Route changed. Review the REW list."));
        const trace=await invoke<RewTrace>("rew_trace",{port:p.port,uuid});
        if(!valid(n))return;
        const finalList=await listRew(p.port);
        if(!valid(n))return;
        if(addedMeasurement(baseline,finalList)!==uuid)throw Error(L("Список REW изменился. Проверьте замер.","REW list changed. Check the trace."));
        if(trace.uuid!==uuid||trace.info.uuid!==uuid||stamp!==rewStamp())throw Error("REW · UUID / project changed");
        if(!permitted())throw Error("Permission revoked");
        if(run!==undefined){const id=run;run=undefined;await stopRun(id,false)}
        if(!valid(n))return;
        if(!permitted()||stamp!==rewStamp())throw Error("Capture cancelled");
        const captured=attachCapture(trace,settings,route(),mode());
        const side=plan()?.side;
        Object.assign(captured.info.studioCapture!,{side,mic_mm:measuredMic(side),stimulus_sha256:waveHash()||undefined});
        if(!sum&&plan()&&row()){
          const rate=exportSampleRate();
          const rawTiming=remote()?currentPackage()?.wavTiming:undefined;
          // Absent = old receipt. Explicit null = inconsistent, never estimate as legacy.
          const wavTiming=commonWavTiming(rawTiming,rate,plan());
          captured.info.studioCapture!.protection={...protection(projectName()!,plan()!,row()!,rate),profile:profile(),
            ...(rawTiming!==undefined?{wavTiming}:{})};
        }
        setResult({trace:captured,list});
        confirm(false);setActive(false);report("");return;
      }
      timer=window.setTimeout(()=>void poll(n),listening()?200:750);
    }catch(e){if(valid(n))await stop(String(e))}
  }
  function keep(next:boolean){
    const r=result();if(sum||!r||canAssign()||!validDistance())return;
    if(p.choices(p.bandId).length>=9){fail(L("В наборе уже 9 замеров. Освободите место в списке.","Already 9 traces. Remove one from the selection."));return}
    const source=r.trace.info.studioCapture;
    if(source)source.mic_mm=measuredMic(source.side);
    p.add({...r.trace,role:role(),distance_cm:distance()?Number(distance()):null},r.list);
    setResult(undefined);
    if(!next){p.back();return}
    const bands=appState.bands,index=bands.findIndex(b=>b.id===p.bandId);
    choose(bands[(index+1)%bands.length].id);
    void refresh();
  }
  let resumeKey="";
  const key=()=>JSON.stringify([rewStamp(),currentProjectPath(),sshHost(),playerMac()?.token,currentPackage()?.folder,currentPackage()?.sweepSha,
    role(),distance(),p.port,route(),mode(),config()?{...config(),player:null}:null]);
  const canResume=()=>{
    const last=series();
    return auto()&&!sum&&!!last&&(last.plan.points?["paused","failed","cancelled"].includes(last.state)&&
      (!!last.plan.points[0].direct===!external())&&!!config()&&!isDirty():["failed","cancelled"].includes(last.state)&&resumeKey===key())&&!pending()&&!frozen()&&
      last.completed.every(row=>p.choices(row.band_id).some(t=>t.uuid===row.uuid))&&last.completed.length<last.plan.band_ids.length;
  };
  function sequence(plan:SeriesPlan,allowed:()=>boolean,resume=false){
    if(resume&&(!canResume()||series()?.plan!==plan))throw Error("Check series, profile, WAV and retained measurements");
    const pkg=currentPackage(),token=playerMac()?.token,path=currentProjectPath(),generation=rewStamp();
    const host=sshHost().trim();
    const start=resume?series()!.completed.length:0;
    const {point,output,point_index}=seriesLocation(plan,start);
    const direct=point?.direct;
    const distanceCm=point?point.mic_mm.z_mm/10:plan.distance_cm;
    const side=point?.side;
    // Only adopt a confirmed plan after every static check has succeeded.
    const adoptDistance=!distance()||!!point;
    const sameTarget=()=>direct?!external()&&currentProjectPath()===path:remote()&&sshHost().trim()===host&&playerMac()?.token===token&&
      currentProjectPath()===path&&currentPackage()?.folder===pkg?.folder;
    const unchanged=()=>!disposed&&allowed()&&sameTarget()&&auto()&&rewStamp()===generation;
    const ready=()=>unchanged()&&Math.abs(Number(distance())-distanceCm)<1e-8;
    const muted=()=>verifiedPackage()?.active===pkg?.names[0]&&reportedVolume(verifiedPackage())===plan.master_db;
    const original=config(),bands=appState.bands.map(b=>b.id);
    const checkPoint=(c:CaptureConfig)=>{
      if(!point)return;
      const geom=appState.geometry;
      const floor=[geom,geom?.other].find(g=>g&&(g.side??"R")===point.side)?.datum?.floor_mm;
      if(floor!==undefined&&point.mic_mm.y_mm>=floor)throw Error("Check microphone height");
      if(c.reference!=="Acoustic"||c.rate!==exportSampleRate())throw Error("Verify Acoustic reference and project sample rate");
      if(direct){
        if(!output||c.output!==direct.device||c.channel!==output.channel||c.refOut!==direct.reference||
           c.level.value!==plan.master_db||c.level.unit!=="dBFS"||
           !(c.sweep.startFrequency>=output.hp_hz&&c.sweep.endFrequency>c.sweep.startFrequency)||blockers(c,"direct","auto").length)
          throw Error("Check Direct device, channel, acoustic reference, level and protected sweep");
      }else{
        const h=appState.hqp;
        if(!h||h.side!==side||h.sweep!==side||!pkg||pkg.reference!==h.reference||
          !(h.reference_hp>0)||!h.rows.every((r,i)=>r.hp>0&&chosenOutputs(h,r).length&&
           JSON.stringify(chosenOutputs(h,r))===JSON.stringify(pkg.channels[i])))throw Error("Review side, reference and protected outputs");
      }
    };
    if(original)checkPoint(original);
    if(!validDistance()||!(distanceCm>0)||!unchanged()||!adoptDistance&&!ready()||(!direct&&(!pkg?.sweepSha||!muted()))||sum||pending()||frozen()||!original||isDirty()||!(plan.master_db>=-100&&plan.master_db<=-1)||
      !plan.band_ids.slice(start).every(id=>bands.includes(id)&&p.choices(id).length+plan.band_ids.slice(start).filter(x=>x===id).length<=9))throw Error("Check MUTE, level, distance, bands, WAV and saved project");
    const reviewed=(c:CaptureConfig)=>JSON.stringify({...c,player:null});
    const originalRole=role(),port=p.port;
    const permitted=()=>ready()&&role()===originalRole&&port===p.port;
    if(adoptDistance)setDistance(String(distanceCm));
    resumeKey=key();
    let selected="";
    void startSeries(plan,{
      permit:permitted,
      select:async(id,live)=>{
        selected=id;
        if(!direct&&(!await checkPackage(undefined,pkg!.sweepSha)||!muted()||!live()))throw Error("MUTE / WAV / master");
        choose(id);
        if(!live()||!direct&&(!await checkPackage(bands.indexOf(id)+1)||!remoteSelected(id)||!live()))throw Error("Profile changed");
        await refresh();
        if(!config()||reviewed(config()!)!==reviewed(original)||issues().length||error()||
          !direct&&reportedVolume(verifiedPackage())!==plan.master_db)throw Error(error()||issues()[0]||"REW or master changed");
        checkPoint(config()!);
      },
      start:async valid=>{
        if(!valid()||p.bandId!==selected||!direct&&!remoteSelected(selected))throw Error("Band changed");
        confirm(true);await begin(()=>valid()&&p.bandId===selected);
      },
      state:()=>({active:active(),result:result()?.trace.uuid??null,error:error()}),
      evidence:()=>JSON.parse(JSON.stringify({...result()?.trace.info.studioCapture,...(point?{side,mic_mm:point.mic_mm,direct_hp_hz:output?.hp_hz}:{})})),
      retain:()=>{
        const sample=result();
        if(!sample||sum||canAssign()||p.bandId!==selected||p.choices(selected).length>=9)throw Error("Review trace before import");
        const source=sample.trace.info.studioCapture!;
        if(appState.bands.some(b=>p.choices(b.id).some(t=>t.uuid===sample.trace.uuid)))throw Error("Already retained UUID");
        if(sample.trace.ir?.sampleRate!==source.rate||timingKind(sample.trace)!=="Acoustic")throw Error("Trace rate or reference mismatch");
        if(point){
          Object.assign(source,{side,mic_mm:{...point.mic_mm},direct_hp_hz:output?.hp_hz});
        }
        p.add({...sample.trace,role:point&&point_index>0&&p.choices(selected).some(t=>t.role==="primary")&&role()==="primary"?"stored":role(),distance_cm:distanceCm},sample.list);
        setResult(undefined);
      },
      cancelFinish:()=>{abortFinish=true;void finishing?.finish(true).catch(()=>{})},
      stop:()=>stop(),
      mute:async()=>{
        if(direct)return;
        if(!sameTarget())throw Error("Player changed, verify MUTE");
        if(muted())return;
        if(!selected||!verifiedPackage()||verifiedPackage()!.active===pkg?.names[0]||!await checkPackage(0)||!sameTarget()||!muted())throw Error("MUTE unconfirmed");
      }
    },resume).then(final=>{
      if(disposed)return;
      if(final.state==="paused"){
        const next=seriesLocation(plan,final.completed.length);
        setDistance(String(next.point!.mic_mm.z_mm/10));confirm(false);
        choose(final.current!);
        void refresh();
      }else if(final.error){
        // Never assign a rejected result on the next start. The original stays in REW.
        const rejected=result()?.trace.uuid;
        setResult(undefined);confirm(false);
        fail(final.error+(rejected?" · REW UUID "+rejected:""));
      }
      else{confirm(false);p.back()}
    });
  }
  const [wiring,setWiring]=createSignal<Record<string,{channel:string;hp_hz:number}>>({});
  const [directSide,setDirectSide]=createSignal<"R"|"L">(appState.geometry?.side??"R");
  const wire=(id:string)=>wiring()[id]??{channel:"",hp_hz:0};
  function directPlan(){
    const c=config();
    if(!c||external()||!auto()||sum||!Number(distance()))throw Error("Check Direct capture");
    const g=appState.geometry;
    const mic=[g,g?.other].find(v=>v&&(v.side??"R")===directSide())?.mic;
    const ids=appState.bands.map(b=>b.id);
    return itinerary({band_ids:ids,master_db:c.level.value,distance_cm:Number(distance()),
      points:[{side:directSide(),mic_mm:{x_mm:mic?.x_mm??0,y_mm:mic?.y_mm??0,z_mm:Number(distance())*10},
        direct:{device:c.output,reference:c.refOut,outputs:ids.map(wire)}}]},true);
  }
  async function startLocal(resume=false){
    const master=external()?reportedVolume(verifiedPackage()):config()?.level.value;
    if(master===undefined||!(master>=-100&&master<=-1)){fail("Review level (−100 … −1 dB)");return}
    const previous=resume?series():undefined;
    let fresh:SeriesPlan|undefined;
    if(!previous&&!external())try{fresh=directPlan()}catch(e){fail(String(e));return}
    if(previous&&previous.plan.master_db!==master){fail("Restore confirmed level");return}
    const ids=previous?previous.plan.band_ids.slice(previous.completed.length):appState.bands.map(b=>b.id);
    const reviewed=key();
    const before=series(),original=JSON.stringify([config(),wiring(),directSide()]);
    const step=previous?seriesLocation(previous.plan,previous.completed.length):fresh?.points;
    const nextPoint=previous?seriesLocation(previous.plan,previous.completed.length).point:fresh?.points?.[0];
    const confirmedCm=nextPoint?nextPoint.mic_mm.z_mm/10:distance();
    if(await ask(JSON.stringify(step??"")+" · "+ids.map(id=>appState.bands.find(b=>b.id===id)?.name).join(" → ")+" · "+master+" dB · "+confirmedCm+" cm · "+role()+" · "+profile()+"\n"+L("Подтвердите вход, коммутацию, защиту, положение микрофона и запуск всей серии.","Confirm input, wiring, filters, microphone and all sweeps."),{title:external()?"REW · HQPlayer":"REW · Direct",kind:"warning"})){
      if(disposed||before!==series()||original!==JSON.stringify([config(),wiring(),directSide()])||reviewed!==key()||(external()?reportedVolume(verifiedPackage()):config()?.level.value)!==master){fail("Review changed");return}
      try{sequence(previous?.plan??fresh??{band_ids:ids,master_db:master,distance_cm:Number(distance())},()=>true,resume)}catch(e){fail(String(e))}
    }
  }
  bindCapture({
    series:sequence,canResume,trace:()=>result()?.trace,
    discard:()=>{if(!result()||active()||pending())throw Error("No completed capture");setResult(undefined);clear()},
    state:()=>({sum,band_id:p.bandId,route:route(),mode:mode(),role:role(),distance_cm:distance()?Number(distance()):null,
      busy:pending()||stopping(),active:active(),checked:checked(),issues:issues(),error:error()||waveError(),
      message:message(),result:result()?.trace.uuid??null,profile:profile(),wav_sha256:waveHash(),master_db:config()?.player?.volume,
      rate_hz:config()?.rate,reference:config()?.reference,input:config()?.input,output:config()?.output,channel:config()?.channel,level:config()?.level,settings:config()?{...config(),wav:config()?.wav?.split("/").pop()}:null}),
    back:()=>{if(active()||!sum&&result()||pending())throw Error("Capture active or result pending");p.back()},
    approve:()=>{if(!config()||frozen()||pending()||issues().length||!validDistance())throw Error("Review settings first");confirm(true)},
    start:async(check,request)=>{
      if(!auto()||!checked()||frozen()||pending()||!check())throw Error("Confirm automatic capture first");
      await begin(check,request);
      if(!active())throw Error(error()||"Start not confirmed");
    },
    clearConfirmation:()=>confirm(false),refresh:()=>refresh(),stop:()=>stop(),
    watch:async(allowed=()=>true)=>{
      if(auto()||!checked()||!config()||frozen()||pending()||issues().length||!validDistance())throw Error("Confirm the physical checks in Studio first");
      await begin(allowed);
      if(!active())throw Error(error()||"Not watching");
    },
    keep:()=>{
      if(active()||sum||!result()||canAssign()||!validDistance()||p.choices(p.bandId).length>=9)throw Error("Review REW result in Studio");
      keep(false);
    }
  });
  const back=()=>{if(!active())p.back()};
  return <>
    <div class="studio-line"><strong id="rew-title" class="pn-title">{sum?L("Контрольный замер суммы","Verify system sum"):L("Проведение замеров","Measure bands")}</strong>
      <div class="studio-actions"><label>REW · 127.0.0.1 <input aria-label="REW API" type="number" min="1024" max="65535" value={p.port} disabled={frozen()||pending()} onInput={e=>{p.setPort(e.currentTarget.valueAsNumber);clear()}}/></label>
      <button class="tb-btn" disabled={frozen()||pending()||!validPort()} onClick={()=>void refresh()}>{pending()?L("Проверка…","Checking…"):L("Обновить","Refresh")}</button></div>
    </div>
    <Show when={series()?.state==="paused"&&series()?.plan.points}>
      <div class="studio-warning">{L("Пауза. Проверьте микрофон от ВЧ, выход, защиту и опору. При смене стороны HQPlayer сохраните набор и подготовьте её пакет.","Paused. Check mic, output, protection and reference. Save selection and prepare matching package on HQPlayer side change.")}
        <code>{JSON.stringify(seriesLocation(series()!.plan,series()!.completed.length))}</code>
        <button class="dlg-btn" onClick={stopSeries}>{L("Отменить оставшиеся замеры","Cancel remaining captures")}</button>
        <button class="dlg-btn" disabled={!canResume()} onClick={()=>void startLocal(true)}>{L("Продолжить серию","Resume series")}</button>
      </div>
    </Show>
    <Show when={runningSeries()}><div class="studio-warning">{series()?.completed.length} / {series()?.plan.band_ids.length}
      <button class="dlg-btn" onClick={stopSeries}>{L("Остановить серию","Stop series")}</button></div></Show>
    <div class="studio-scroll capture">
      <fieldset disabled={frozen()||runningSeries()}>
        <div class="capture-choice">
          <div><strong>{L("Воспроизведение","Playback")}</strong><div class="studio-actions">
            <For each={["hqp","direct"] as const}>{r=><button class="tb-btn" aria-pressed={route()===r} onClick={()=>{setRoute(r);setPlayback(r);if(r==="hqp"&&!localPlayer()&&!remote())setMode("manual");void refresh()}}>
              {r==="hqp"?"HQPlayer":L("REW напрямую","Direct REW")}</button>}</For>
          </div></div>
          <div><strong>{L("Запуск","Start")}</strong><div class="studio-actions">
            <For each={["manual","auto"] as const}>{m=><button class="tb-btn" disabled={m==="auto"&&(sum||external()&&!localPlayer()&&!remote())} aria-pressed={mode()===m} onClick={()=>{setMode(m);void refresh()}}>
              {m==="manual"?L("Полуавтомат","Semi-auto"):L("Автомат · REW Pro","Auto · REW Pro")}</button>}</For>
          </div></div>
        </div>
        <Show when={external()}>
          <Show when={waveHash()&&!waveError()}><small>{L("Файл REW совпадает с проектом","REW file matches project")} · {exportSampleRate()} Hz</small></Show>
          <SweepChooser rew={config()?.wav} locked={frozen()||pending()} onEdit={()=>{confirm(false);setWaveError(L("Подтвердите WAV и обновите проверку.","Confirm WAV and refresh."))}} onChange={()=>void refresh()}/>
          <PlayerLink port={p.port} onEdit={()=>{confirm(false);fail("")}} onChange={()=>{if(!localPlayer()&&!remote())setMode("manual");void refresh()}}/>
          <Show when={!plan()}><div class="studio-warning">{L("Схема защиты не задана. Можно импортировать готовый замер из REW.","No protection plan. You can import existing measurements from REW.")}</div></Show>
        </Show>
        <p>{external()?L("Свип из WAV воспроизводит HQPlayer. REW записывает с акустической опорой.","HQPlayer plays a WAV. REW records with acoustic timing."):
          L("REW генерирует свип и записывает микрофон. HQPlayer не используется.","REW generates the sweep and records the microphone. HQPlayer is bypassed.")}</p>
        <Show when={!sum} fallback={<strong>Σ · {L("Контроль остаётся в REW, основные замеры сохраняются.","Verification remains in REW. Primary traces are preserved.")}</strong>}>
          <div class="studio-actions capture-bands"><For each={appState.bands}>{b=><button class="tb-btn" aria-pressed={p.bandId===b.id} onClick={()=>choose(b.id)}>
            {b.name} {p.choices(b.id).some(t=>t.role==="primary")?"✓":""}</button>}</For></div>
        </Show>
      </fieldset>
      <Show when={!sum}><div class="studio-actions capture-role">
        <label>{L("Назначение","Role")} <select value={role()} disabled={active()} onChange={e=>{setRole(e.currentTarget.value as RewChoice["role"]);confirm(false)}}>
          <option value="primary">{L("Основной","Primary")}</option><option value="support">{L("Для PEQ","Support PEQ")}</option><option value="stored">{L("Хранить","Store only")}</option>
        </select></label>
        <label>{L("Расстояние, см","Distance, cm")} <input type="number" disabled={active()} min="0.01" max="10000" step="any" placeholder="—" value={distance()} onInput={e=>{setDistance(e.currentTarget.value);confirm(false)}}/></label>
        <For each={[30,100]}>{d=><button class="tb-btn" disabled={active()} onClick={()=>{setDistance(String(d));confirm(false)}}>{d} {L("см","cm")}</button>}</For>
      </div></Show>
      <Show when={config()}>{c=><div class="capture-data">
        <div><small>{L("Микрофон","Microphone")}</small>{c().input??"—"} · {c().mic??"—"} · {c().rate} Hz</div>
        <div><small>{L("Опора в REW","Timing in REW")}</small>{c().reference} · {c().reference==="Loopback"?c().refIn:external()?"WAV":c().refOut} · {Number((c().offset*1000).toFixed(5))} ms</div>
        <div><small>{L("Воспроизведение в REW","REW playback")}</small>{c().playback} · {c().playback==="From file"?provenance(c(),"hqp",mode()).stimulus||"—":c().output+" · "+c().channel}</div>
        <div><small>{external()?"HQPlayer":L("Свип REW","REW sweep")}</small>
          {remote()?((verifiedPackage()?.sweepHash&&verifiedPackage()?.sweepHash===waveHash())?L("Плейлист проверен","Playlist checked"):L("Проверьте плейлист","Check playlist")):external()?(c().player?.matched?L("WAV подтверждён","WAV matched")+" · "+c().player?.volume+" dB · "+(c().player?.matrix??"—"):L("Проверьте WAV и матрицу","Check WAV and matrix")):
            c().sweep.startFrequency+"–"+c().sweep.endFrequency+" Hz · "+c().sweep.length+" · "+Number(c().level.value).toFixed(1)+" "+c().level.unit}</div>
      </div>}</Show>
      <Show when={plan()}>{q=><div class="studio-line">
        <strong>{L("Выберите и сверьте профиль","Select and verify profile")} · {profile()}</strong>
        <span>{q().sweep} → {sum?"Σ":chosenOutputs(q(),row()!).join(", ")} · {L("Опора","Reference")} → {q().reference}
          {!sum&&" · HP "+row()!.hp+" Hz · "+row()!.slope+" dB/oct"} · {q().gain} dB</span>
      </div>}</Show>
      <Show when={error()&&error()!==playerMac()?.report?.queueProblem&&error()!==playerMac()?.report?.problem&&error()!==agentError()}><p role="alert" class="studio-warning">{error()}</p></Show>
      <Show when={!config()&&!pending()&&!active()}><p>{L("Откройте REW, включите Preferences → API и обновите проверку.","Open REW, enable Preferences → API and refresh.")}</p>
        <button class="tb-btn" onClick={()=>void refresh(true)} disabled={!validPort()}>{L("Открыть REW","Open REW")}</button></Show>
      <For each={issues()}>{s=><p class="studio-warning">{s}</p>}</For>
      <Show when={config()&&!frozen()}>
        <p>{auto()&&remote()?L("Для серии подтвердите MUTE и выберите «Измерить все полосы». Для одного замера выберите полосу. После каждого свипа Studio проверит MUTE.","For a series, confirm MUTE and choose Measure all bands. For a single sweep, select a band. Studio verifies MUTE after each sweep."):auto()?L("Studio запустит один замер. Каналы, уровень и фильтры переключите сами до старта.","Studio triggers one sweep. Set channels, gain and filters before starting."):
          L("Сначала включите ожидание. Затем запустите замер в REW. Studio найдёт новую кривую.","Start watching first. Then measure in REW. Studio will detect the new trace.")}</p>
        <Show when={!external()}><p class="studio-warning">{L("Защита HQPlayer в обходном тракте не действует. Проверьте внешний фильтр и нижнюю границу свипа, особенно для ВЧ.","HQPlayer protection is bypassed. Verify the external high-pass and sweep start, especially for tweeters.")}</p></Show>
        <Show when={!external()&&!auto()&&!sum&&(config()?.channel?.includes("+")||config()?.output?.startsWith("Default"))}>
          <p class="studio-warning">{L("В REW выбран общий выход или устройство по умолчанию. Проверьте, что сигнал подан только на выбранную полосу.","Shared output or default device. Verify that only the target band is driven.")}</p>
        </Show>
        <Show when={!issues().length}><label class="studio-check capture-check"><input type="checkbox" checked={checked()} onChange={e=>confirm(e.currentTarget.checked)}/>
          {sum?"Σ":band().name} · {L("Микрофон установлен. Проверил выход, опору, громкость и защиту динамиков.","Mic placed. Output, reference, gain and driver protection verified.")}</label></Show>
      </Show>
      <Show when={message()}><p role="status" class="capture-status">{message()}</p></Show>
      <Show when={listening()&&!remote()}><button class="tb-btn" disabled={stopping()} onClick={()=>{confirmReady=true;report(L("Проверка WAV…","Verifying WAV…"))}}>
        {L("В REW вижу ожидание референса · Запустить HQPlayer","REW is waiting for timing · Start HQPlayer")}</button></Show>
      <Show when={result()}>{r=><div class="capture-result">
        <strong>{r().trace.measurement.name}</strong> · {r().trace.measurement.freq.length} {L("точек","points")} · {reference(r().trace)||L("опора не подтверждена","reference unverified")}
        <p>{r().trace.measurement.phase?.length?L("Фаза есть","Phase present"):L("Нет фазы","Phase missing")} · {L("Пик IR","IR peak")} {r().trace.info.timeOfIRPeakSeconds==null?"—":(r().trace.info.timeOfIRPeakSeconds!*1000).toFixed(4)+" ms"}</p>
        <Show when={!sum&&canAssign()}><p class="studio-warning">{L("Для основного замера проверьте фазу и опору. Можно сохранить как дополнительный.","Check phase and reference for a primary trace. You can keep it as a secondary trace.")}</p></Show>
        <p>{L("Проверьте уровень, перегрузку и помехи в REW. Сохраните исходную сессию MDAT.","Check levels, clipping and noise in REW. Save the original MDAT.")}</p>
      </div>}</Show>
    </div>
    <div class="studio-foot">
      <Show when={!external()&&auto()&&!sum&&!runningSeries()&&!frozen()&&series()?.state!=="paused"}>
        <details><summary>{L("Серия Direct · выходы и внешние ФВЧ","Direct series · outputs and external high-pass filters")}</summary>
          <label>{L("От ВЧ","Tweeter")} <select value={directSide()} onChange={e=>{setDirectSide(e.currentTarget.value as "L"|"R");setWiring({})}}>
            <option>R</option><option>L</option></select></label>
          <For each={appState.bands}>{b=><div class="studio-line"><strong>{b.name}</strong>
            <label>{L("Выход REW","REW channel")} <input value={wire(b.id).channel} onInput={e=>setWiring({...wiring(),[b.id]:{...wire(b.id),channel:e.currentTarget.value.trim()}})}/></label>
            <label>{L("Внешний ФВЧ, Гц","External HP, Hz")} <input type="number" min="5" max="40000" value={wire(b.id).hp_hz||""} onInput={e=>setWiring({...wiring(),[b.id]:{...wire(b.id),hp_hz:e.currentTarget.valueAsNumber}})}/></label>
          </div>}</For>
          <button class="dlg-btn" disabled={pending()||!config()} onClick={()=>void startLocal()}>{L("Проверить серию Direct","Review Direct series")}</button>
          <Show when={canResume()}><button class="dlg-btn" onClick={()=>void startLocal(true)}>{L("Продолжить серию","Resume series")}</button></Show>
        </details>
      </Show>
      <Show when={remote()&&auto()&&!sum&&!runningSeries()&&currentPackage()&&verifiedPackage()?.active===currentPackage()?.names[0]}>
        <Show when={canResume()&&series()?.state!=="paused"}><button class="dlg-btn" onClick={()=>void startLocal(true)}>{L("Продолжить серию","Resume series")}</button></Show>
        <button class="dlg-btn" disabled={series()?.state==="paused"||pending()||!config()||!Number(distance())||!validDistance()||frozen()} onClick={()=>void startLocal()}>{L("Измерить все полосы","Measure all bands")}</button>
      </Show>
      <button class="dlg-btn" disabled={active()||runningSeries()} onClick={back}>{sum?L("К шагам","Back"):L("К списку замеров","Back to measurements")}</button>
      <Show when={!active()} fallback={<button class="dlg-btn" disabled={pending()||stopping()} onClick={()=>void stop()}>{auto()?L("Остановить","Stop"):L("Прекратить поиск","Stop watching")}</button>}>
        <Show when={result()} fallback={<button class="dlg-btn dlg-btn-primary" disabled={runningSeries()||!config()||!checked()||!!issues().length||pending()||!validDistance()} onClick={()=>void begin()}>
          {auto()?L("Запустить замер","Start sweep"):L("Ждать новый замер","Watch for measurement")}</button>}>
          <div class="studio-actions"><button class="dlg-btn" onClick={()=>{setResult(undefined);void refresh()}}>{L("Повторить","Retry")}</button>
          <Show when={!sum}>
            <Show when={appState.bands.length>1}><button class="dlg-btn" disabled={!!canAssign()||!validDistance()} onClick={()=>keep(true)}>{L("В набор и далее →","Add and next →")}</button></Show>
            <button class="dlg-btn dlg-btn-primary" disabled={!!canAssign()||!validDistance()} onClick={()=>keep(false)}>{L("Добавить в набор","Add to selection")}</button>
          </Show></div>
        </Show>
      </Show>
    </div>
  </>;
}
