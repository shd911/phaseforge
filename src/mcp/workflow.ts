import {stopSeries,runningSeries,series,itinerary,location} from "../lib/measurement-series";
import {playerControl} from "../lib/remote-capture";
import {invoke} from "@tauri-apps/api/core";
import {access,revision,title} from "./model";
import {allowed,clientGrant,roleOf,hardware} from "./clients";
import {tools,requireThat as guard,type Args} from "./schema";
import {appState,exportSampleRate,geometryStamp,applyRouting,isDirty} from "../stores/bands";
import * as S from "../stores/studio";
import {currentProjectPath,projectName} from "../lib/project-io";
import {setupStatus} from "../lib/setup";
import {lastMacSnapshot,agentError,agentBusy,playerMac,playerTarget,pickRegisteredMac,registryMac,sshHost,hostValid,selectPlayer,inspectMac,reportedVolume,liveProfile,type Registry} from "../lib/player-link";
import {checkPackage,currentPackage,verifiedPackage,canRecoverMute,forgetPackage,rememberPackage,type Receipt} from "../lib/measurement-package";
import {preparePlaylist,playlistReady,sweepFile,planning} from "../lib/playlist";
import {loadSweep,inspectSweep} from "../lib/measurement-sweep";
import {rewObservation,blockers,checkCapture,referenceHint,referenceMismatch} from "../lib/rew-capture";
import {capturePanel,importPanel} from "../lib/capture-controls";
import {publicMessage,studioEvents} from "../lib/studio-events";
import {commonWavTiming,wavTimingPreview} from "../lib/hqp-timing";
import {routing,type Draft} from "../lib/hqp";
import {readRoutingXml} from "../lib/hqp-import";
import {transact} from "../components/PlayerLink";

export const workflowCommand=(name:string)=>name.startsWith("hqp_")||name.startsWith("rew_watch")||name.startsWith("rew_series_")||
  name.startsWith("rew_selection_")||(name.startsWith("rew_capture_")&&name!=="rew_capture_open"&&name!=="rew_capture_check")||name==="guide_step"||name==="guide_close";
export function capabilities(peer:string){
  return {api:1,peer,role:roleOf(peer),commands:tools.map(t=>{
    const read=t.annotations.readOnlyHint;
    return {name:t.name,read,hardware:hardware.has(t.name),permitted:allowed(peer,t.name,read)&&(read||access()==="edit")};
  })};
}
const registered=async()=> (await invoke<Registry>("player_registry")).rows.filter(r=>r.alias&&!r.reason);
export const registryNames=async()=>({players:(await registered()).map(r=>r.name)});
export function checkedRouting(d:Draft){
  guard(d.rows.length===appState.bands.length&&d.rows.every((row,i)=>row.id===appState.bands[i].id),"Supply all bands in order");
  const q=routing(d,exportSampleRate()),wav=sweepFile();
  guard(!wav||wav.rate===exportSampleRate()&&wav.sweep===q.sweep,"WAV rate or sweep channel mismatch");
  return {routing:q,rateHz:exportSampleRate()};
}
const safe=(value?:string)=>value?publicMessage(value):null;
const iso=(stamp?:number)=>stamp?new Date(stamp).toISOString():null;
export function diagnostics(peer:string){
  const mac=playerMac(),r=mac?.report,verified=verifiedPackage(),pkg=currentPackage(),s=sweepFile();
  const snapshot=rewObservation(),read=snapshot?.project===currentProjectPath()?snapshot:undefined,panel=capturePanel()?.state(),now=Date.now();
  const fresh=!!mac&&mac.edit===geometryStamp()&&now-(mac.checkedAt??0)<60000&&!agentBusy();
  const previous=!mac&&agentError()?lastMacSnapshot():undefined;
  const recentRew=!!read&&read.project===currentProjectPath()&&read.stamp===geometryStamp()&&now-read.at<60000;
  const current=read?.config,ready=playlistReady(),open=!!currentProjectPath();
  const paused=agentBusy()||planning()||S.acquiring();
  const trouble=agentError()||r?.problem;
  const actions:Record<string,{enabled:boolean;reason:string|null}>={};
  function action(key:string,why?:string|false|null){
    const reason=!open?"Open project":paused&&!["rew_watch_stop","rew_series_stop","rew_capture_stop"].includes(key)?"Operation in progress":why||null;
    actions[key]={enabled:!reason,reason:safe(reason||undefined)};
  }
  const needMac=playerTarget()!=="remote"||!hostValid()?"Select player Mac":"";
  const needPkg=needMac||(!r?"Check Mac and agent":!pkg?"Build a matching package":trouble||"");
  action("hqp_mac_check",needMac);
  action("hqp_agent_install",needMac||(!mac?"Check Mac":r?"Already installed":""));
  action("hqp_package_check",needMac||(!pkg?"Package unavailable":""));
  action("mute",needPkg||(!verified&&!canRecoverMute()?"Check package":""));
  action("band",needPkg||(!verified?"Confirm profile or MUTE":""));
  action("hqp_playlist_prepare",needPkg||(!verified?"Confirm profile":!s?"Confirm sweep WAV":""));
  action("hqp_volume",needPkg||(!verified||verified.active!==pkg?.names[0]?"Confirm MUTE":reportedVolume(verified)===undefined?"Read master gain":""));
  action("hqp_restore",needMac||(!r?.backup?"No checked backup":r.comparisonIssue));
  action("rew_capture_start",!panel||panel.mode!=="auto"?"Open automatic capture":panel.issues[0]||(!panel.checked?"Confirm physical checks":""));
  action("rew_series_start",!panel||panel.mode!=="auto"?"Open automatic REW capture":panel.route==="direct"?panel.issues[0]??"":!pkg?.sweepSha||verified?.active!==pkg.names[0]?"Verify sweep and MUTE":"");
  action("rew_watch",!panel?"Open capture":panel.mode!=="manual"?"Select manual":panel.issues[0]||(!panel.checked?"Confirm microphone, routing, level and protection":""));
  action("rew_series_stop",runningSeries()||series()?.state==="paused"?"":"No series");
  action("rew_capture_stop",!panel?.active||panel.mode!=="auto"||runningSeries()?"No standalone automatic capture":"");
  action("rew_watch_stop",!panel?.active||panel.mode!=="manual"?"No manual watch":"");
  return {
    api:1,revision:revision(),at:new Date(now).toISOString(),peer,role:roleOf(peer),actions,
    project:{name:open?title():null,dirty:isDirty(),rateHz:exportSampleRate()},
    guide:{visible:S.showSetup(),step:S.setupStep()||null,steps:10,progress:open?setupStatus(appState):null},
    measurement:{wavTiming:open?wavTimingPreview(appState.bands):[],route:S.playback(),acquiring:S.acquiring(),panel:panel?{...panel,error:safe(panel.error),message:safe(panel.message),issues:panel.issues.map(publicMessage)}:null},
    expected:{source:"project",routing:appState.hqp??null,sweep:s?{...s,name:safe(s.name)}:null,
      package:pkg?{wavTiming:commonWavTiming(pkg.wavTiming,exportSampleRate(),appState.hqp),id:pkg.folder.split("/").pop(),profiles:pkg.names,outputs:pkg.outputs,reference:pkg.reference,channels:pkg.channels,
        files:Object.keys(pkg.hashes).filter(k=>/^(settings-with-profiles\.xml|protection\/(ref|\d+)\.wav)$/.test(k))}:null},
    last_success:previous?{historical:true,at:iso(previous.checkedAt),name:previous.name,
      profile:safe(previous.report?.MatrixGetProfile?.value),master_db:reportedVolume(previous.report)??null,
      state:previous.report?.Status?.state??null,agent:previous.report?.build??null}:null,
    mac:{target:playerTarget(),selected:registryMac()?.name??mac?.name??null,checked:mac?.name??null,agent:r?.build??null,
      at:iso(mac?.checkedAt),recent:fresh,connectedAtCheck:mac?true:trouble?false:null,busy:agentBusy(),error:safe(trouble)},
    disk:{source:"settings.xml",at:iso(mac?.checkedAt),saved:r?.saved?{...r.saved,matrix:safe(r.saved.matrix)}:null,
      packageMatches:!!pkg&&pkg.folder===r?.folder&&!!r?.synced,backup:!!r?.backup},
    player:{source:"Status / State / MatrixGetProfile",at:r?.sampledAt??iso(mac?.checkedAt),recent:fresh,
      status:r?.Status?.state??null,state:r?.State?.state??null,profile:safe(r?.MatrixGetProfile?.value),stateProfile:safe(r?.State?.matrix_profile),
      consistent:r?!!liveProfile(r):null,verifiedProfile:fresh?verified?.active??null:null,canConfirmMute:fresh&&canRecoverMute(),
      masterDb:reportedVolume(r)??null,stateVolumeDb:r?.State?.volume??null,statusVolumeDb:r?.Status?.volume??null,
      activeRateHz:r?.Status?.active_rate??null,activeChannels:r?.Status?.active_channels??null,
      repeat:r?.Status?.repeat??null,random:r?.Status?.random??null,queued:r?.Status?.queued??null,transportTotal:r?.Status?.tracks_total??null},
    playlist:{source:"PlaylistGet",at:r?.playlistAt??null,count:r?.playlist?.length??null,
      items:r?.playlist?.map(t=>({...t,name:safe(t.name)}))??null,verified:fresh&&ready,problem:safe(r?.queueProblem),readyToMeasure:false},
    recovery:{comparison:r?.comparison??null,issue:safe(r?.comparisonIssue)},
    pastPlayback:r?.lastPlayback??null,
    rew:{source:"REW API",at:iso(read?.at),recent:recentRew,error:safe(read?.error),port:read?.port??null,route:read?.route??null,
      settings:current?{input:safe(current.input),mic:current.mic,rateHz:current.rate,playback:current.playback,reference:current.reference,offsetSeconds:current.offset,
        wav:safe(current.wav?.split("/").pop()),output:safe(current.output),channel:current.channel,level:current.level,
        refIn:current.refIn,refOut:current.refOut,audio:current.audio,protection:current.protection,sweep:current.sweep}:null,
      blockers:current&&read?blockers(current,read.route,read.mode):null},
    log:studioEvents(Math.max(0,studioEvents().cursor-16))
  };
}
type Check=()=>Promise<void>;
const reviewedSelections=new WeakMap<object,{peer:string;id:string;superseded:boolean}>();
const previousReview=new WeakSet<object>();
function invalidateSelection(selection:ReturnType<typeof importPanel>){
  const plan=selection?.current();
  if(plan&&typeof plan==="object")reviewedSelections.delete(plan);
}
export async function workflow(name:string,a:Args,peer:string,check:Check,confirm:(s:string)=>Promise<void>,request?:{ticket:number;deadline:number}){
  const grant=clientGrant(peer);
  const permitted=()=>!!peer&&grant===clientGrant(peer)&&access()==="edit"&&allowed(peer,name,false)&&revision()===a.revision;
  const mac=playerMac(),pkg=currentPackage(),old=verifiedPackage(),path=currentProjectPath(),panel=capturePanel(),selection=importPanel();
  const port=a.port??4735;
  const same=async()=>{
    await check();
    guard(playerMac()===mac&&pkg?.folder===currentPackage()?.folder&&path===currentProjectPath()&&!agentBusy(),"Player or project changed");
  };
  const permit=async(message:string)=>{
    await confirm((mac?.name??registryMac()?.name??"Studio")+" · "+name+"\n"+message);
    await same();
  };
  const result=()=>({diagnostics:diagnostics(peer)});
  function healthy(){
    guard(!agentError()&&!playerMac()?.report?.problem,agentError()||playerMac()?.report?.problem||"Agent unavailable");
  }
  if(name==="rew_series_stop"){guard(runningSeries()||series()?.state==="paused","No series");stopSeries();return {series:series()}}
  guard(name==="rew_capture_stop"||!planning()&&!agentBusy()&&(!S.acquiring()||name==="rew_watch_stop"||name==="rew_capture_stop"),"Measurement or agent busy");
  guard(!S.matrixWizard()&&!S.roomOpen()&&!S.geometryOpen()&&!S.bemOpen(),"Finish active draft in Studio");
  if(panel&&name!=="rew_capture_stop")guard(!panel.state().busy,"REW busy");
  if(panel&&name.startsWith("hqp_"))panel.clearConfirmation();
  switch(name){
    case "guide_close":
      guard(!S.rewBand()&&S.showSetup(),"Finish measurement or open guide first");S.setShowSetup(false);break;
    case "guide_step":
      guard(!S.rewBand(),"Finish REW first");S.startSetup(a.step);break;
    case "hqp_target":{
      guard(!panel,"Finish capture first");
      if(a.target==="remote"){
        const rows=(await registered()).filter(r=>r.name===a.registered_name);
        guard(rows.length===1,"Select an unambiguous registered name");
        await same();selectPlayer("remote");pickRegisteredMac(rows[0]);
      }else selectPlayer(a.target);
      break;
    }
    case "hqp_mac_check":
    case "hqp_agent_install":{
      guard(hostValid()&&playerTarget()==="remote","Select player Mac in Studio");
      const install=name==="hqp_agent_install";
      if(install)guard(mac&&!mac.report,"Inspect Mac first or already installed");
      const before=registryMac(),host=sshHost();
      await permit(host+"\n"+(install?"Установить агент b173 в папку пользователя?":"Прочитать состояние выбранного Mac через SSH?"));
      guard(host===sshHost()&&before===registryMac()&&hostValid()&&playerTarget()==="remote","Player changed");
      await inspectMac(install);healthy();break;
    }
    case "hqp_sweep_import":{
      guard(path&&!panel&&(!old||old.active===pkg?.names[0]),"Close capture and confirm MUTE first");
      const c=await checkCapture(port,"hqp","manual");
      guard(c.playback==="From file"&&c.wav&&c.reference==="Acoustic",referenceMismatch(c)?referenceHint():"REW · From file · Acoustic");
      const f=await inspectSweep(c.wav);
      guard(f.rate===exportSampleRate()&&c.rate===f.rate&&(!f.sweep||f.sweep===a.sweep),"Rate or channel mismatch");
      await permit("Записать копию WAV из REW в проект?\n"+f.name+" · "+f.rate+" Hz · "+a.sweep);
      await invoke("inspect_sweep",{projectPath:path,path:c.wav,sweep:a.sweep,expected:f.sha});
      const before=sweepFile(),saved=await loadSweep(path);
      guard(saved?.sha===f.sha&&saved?.sweep===a.sweep,"Verify stored WAV");
      if(before?.sha!==saved.sha||before?.sweep!==saved.sweep)forgetPackage(path);
      break;
    }
    case "hqp_routing_apply":{
      guard(path&&!panel&&(!old||old.active===pkg?.names[0]),"Close capture and confirm MUTE first");
      await loadSweep(path);
      const q=checkedRouting(a.routing).routing;
      await permit("Изменить схему проекта? Проверьте ФВЧ по моделям.\n"+JSON.stringify(q));
      guard(applyRouting(q,geometryStamp()),"Routing changed");
      forgetPackage(path);break;
    }
    case "hqp_package_build":{
      const q=appState.hqp,home=mac?.report?.home;
      guard(path&&home&&mac&&q&&projectName()&&!isDirty()&&!panel,"Save project and inspect Mac first");
      const sweep=await loadSweep(path);
      guard(sweep&&sweep.rate===exportSampleRate()&&sweep.sweep===q.sweep,"Check sweep, sample rate and routing");
      const t=await invoke<{xml:string}|null>("measurement_asset",{projectPath:path,kind:"source"});
      guard(t&&readRoutingXml(t.xml).outputs===q.outputs,"Check project XML and DAC channels");
      await permit("Создать измерительный пакет без применения?\n"+JSON.stringify(q));
      const out=await invoke<{receipt?:Receipt}>("hqp_package",{data:{project:path,name:projectName(),rate:exportSampleRate(),
        routing:JSON.parse(JSON.stringify(q)),sweep_sha:sweep.sha,remote:{home,token:mac.token},template:t.xml,confirmed:true}});
      await same();
      guard(out.receipt,"Package not confirmed");rememberPackage(path,q,exportSampleRate(),out.receipt);break;
    }
    case "hqp_package_apply":
    case "hqp_restore":{
      guard(!panel&&await transact(name==="hqp_restore",undefined,check),"Not available or cancelled");
      healthy();guard(name==="hqp_restore"?playerMac()?.report?.restored:verifiedPackage()?.active===pkg?.names[0],"Recheck package");break;
    }
    case "hqp_package_check":
      guard(pkg,"Check Mac, agent, sweep and package");
      await permit("Прочитать пакет и профили без переключения?");
      await checkPackage();healthy();break;
    case "hqp_profile":{
      guard(pkg&&mac,"Check package");
      const index=a.profile==="mute"?0:appState.bands.findIndex(b=>b.id===a.band_id)+1;
      guard(a.profile==="mute"?!a.band_id:index>0,"Select one valid band or MUTE");
      guard(old||index===0&&canRecoverMute(),"Profile unconfirmed");
      await permit("Выбрать "+pkg.names[index]+"?\nПроверьте громкость и выходы. Закройте Matrix Pipeline.");
      guard(await checkPackage(index),agentError()||playerMac()?.report?.problem||"Profile not confirmed");break;
    }
    case "hqp_playlist_check":
    case "hqp_playlist_prepare":{
      await permit("Сверить WAV проекта, REW и очередь плеера без запуска?");
      const queue=await preparePlaylist(port,async prompt=>{
        if(name==="hqp_playlist_check")return false;
        await confirm(prompt);return true;
      },check);
      const plan=verifiedPackage()?.queuePlan;
      return {...result(),queue:{ready:queue.ready,changed:queue.changed,plan:plan?{add:plan.add,remove:plan.remove}:null}};
    }
    case "hqp_stop":case "hqp_volume":{
      guard(pkg&&mac,"Inspect player first");
      if(name==="hqp_volume"){
        guard(old?.active===pkg.names[0]&&reportedVolume(old)===a.previous_db,"Confirm MUTE and current master level");
        await permit("Общая громкость HQPlayer · "+a.previous_db+" → "+a.db+" дБ. Изменить?");
        await playerControl(pkg,"volume",a.db,a.previous_db);
      }else{await permit("Остановить HQPlayer?");await playerControl(pkg,"stop")}
      break;
    }
    case "rew_series_resume":{
      const last=series();
      const direct=panel?.state().route==="direct";
      guard(last&&panel?.series&&panel.canResume?.()&&(direct||pkg&&old?.active===pkg.names[0]&&reportedVolume(old)===last.plan.master_db),"Check retained traces, MUTE and master");
      const remaining=last.plan.band_ids.slice(last.completed.length);
      if(last.plan.points)guard(JSON.stringify(last.completed.map(x=>x.uuid))===JSON.stringify(a.completed_uuids??[]),"Check retained UUIDs");
      guard(JSON.stringify(remaining)===JSON.stringify(a.remaining),"Review remaining bands and order");
      const reviewed=JSON.stringify(panel.state());
      const next=location(last.plan,last.completed.length);
      const cm=next.point?next.point.mic_mm.z_mm/10:last.plan.distance_cm;
      await permit("Продолжить замеры с первой незавершённой полосы? Сверьте микрофон, защиту и уровень.\n"+
        JSON.stringify({remaining,next,level:last.plan.master_db,routing:direct?undefined:appState.hqp})+"\n"+JSON.stringify({...panel.state(),distance_cm:cm}));
      guard(panel===capturePanel()&&series()===last&&JSON.stringify(panel.state())===reviewed,"Series changed");
      const verified=verifiedPackage();
      guard(permitted()&&panel.canResume?.()&&(direct||pkg&&verified?.active===pkg.names[0]&&reportedVolume(verified)===last.plan.master_db),"Refresh MUTE, master and series");
      panel.series(last.plan,permitted,true);return {series:series()};
    }
    case "rew_series_start":{
      const direct=panel?.state().route==="direct";
      const plan=itinerary({band_ids:a.band_ids,master_db:a.master_db,distance_cm:a.distance_cm,points:a.points},direct);
      guard(panel?.series&&(!series()?.plan.points||series()?.state!=="paused")&&(direct||pkg&&old?.active===pkg.names[0]&&reportedVolume(old)===a.master_db),"Review previous series or confirm MUTE and master");
      const reviewed=JSON.stringify(panel.state());
      await permit((direct?"REW Direct · Подтвердите внешние ФВЧ, выход, уровень dBFS и положение микрофона.":"Запустить серию с возвратом в MUTE? Проверьте вход, выходы, защиту и микрофон.")+"\n"+
        JSON.stringify({bands:a.band_ids.map((id:string)=>appState.bands.find(b=>b.id===id)?.name),level:a.master_db,cm:a.distance_cm,points:plan.points,routing:direct?undefined:appState.hqp})+"\n"+JSON.stringify({...panel.state(),distance_cm:a.distance_cm}));
      guard(panel===capturePanel()&&JSON.stringify(panel.state())===reviewed,"Series changed");
      const verified=verifiedPackage();
      guard(permitted()&&(direct||pkg&&verified?.active===pkg.names[0]&&reportedVolume(verified)===a.master_db),"Refresh MUTE and master");
      panel.series(plan,permitted);
      return {series:series()};
    }
    case "rew_capture_next":
      guard(selection?.next&&!panel,"Open REW selection");
      guard(!a.clear_distance||a.distance_cm===undefined,"Choose distance_cm or clear_distance");
      guard(!a.sum||a.mode==="manual","Sum is manual only");
      invalidateSelection(selection);
      selection.next(a.band_id,{sum:!!a.sum,route:a.route,mode:a.mode,role:a.role,distance_cm:a.distance_cm,...(a.clear_distance?{clear_distance:true}:{})});break;
    case "rew_selection_set":
      guard(selection?.replace&&!panel,"Open selection first");
      invalidateSelection(selection);
      selection.replace(a.assignments);break;
    case "rew_capture_discard":{
      guard(panel?.discard&&panel.state().result===a.uuid,"Check result UUID");
      await permit("Убрать результат из окна? Замер останется в REW. "+a.uuid);
      guard(panel===capturePanel()&&panel.state().result===a.uuid,"Result changed");
      panel.discard();break;
    }
    case "rew_capture_back":
      guard(panel?.back,"Open capture");panel.back();break;
    case "rew_capture_confirm":case "rew_capture_start":{
      const state=panel?.state(),reviewed=JSON.stringify(state);
      guard(panel&&state&&state.band_id===a.band_id&&!state.active&&!state.result&&!state.issues.length,"Review this band first");
      const start=name==="rew_capture_start";
      guard(!start||state.mode==="auto"&&state.checked,"Confirm this automatic capture first");
      await permit((start?"Запустить один свип?":"Подтверждаете вход, выходы, уровень, положение микрофона и защиту?")+"\n"+reviewed);
      guard(capturePanel()===panel&&JSON.stringify(panel.state())===reviewed,"Capture changed");
      if(start){
        guard(panel.start,"Capture unavailable");
        await panel.start(permitted,request);
      }else{guard(panel.approve,"No settings");panel.approve()}
      break;
    }
    case "rew_capture_stop":
      guard(panel?.state().active&&panel.state().mode==="auto","No automatic capture");await panel.stop();break;
    case "rew_capture_refresh":
      guard(panel&&!panel.state().result,"Open capture");await panel.refresh();break;
    case "rew_watch":
    case "rew_watch_stop":{
      const state=panel?.state(),reviewed=JSON.stringify(state);
      guard(panel&&state?.mode==="manual"&&(name==="rew_watch_stop"?state.active:state.checked&&state.band_id===a.band_id),"Confirm manual REW watch locally");
      await permit(name==="rew_watch"?"Ждать новый замер без запуска звука?":"Остановить ожидание замера?");
      guard(capturePanel()===panel&&JSON.stringify(panel.state())===reviewed,"Capture changed");
      if(name==="rew_watch")await panel.watch(permitted);else await panel.stop();
      break;
    }
    case "rew_capture_keep":case "rew_watch_keep":
      guard(panel&&panel.state().result===a.uuid,"Review this UUID first");panel.keep();break;
    case "rew_selection_preview":
      guard(selection,"Open REW selection");
      {
        invalidateSelection(selection);
        const view=await selection.preview(),plan=selection.current();
        await check();
        guard(selection===importPanel()&&plan&&plan===selection.current(),"Selection changed");
        const id=crypto.randomUUID();
        reviewedSelections.set(plan as object,{peer,id,superseded:previousReview.has(selection)});
        previousReview.add(selection);
        return {preview:view,preview_id:id};
      }
    case "rew_selection_apply":{
      const p=selection?.current(),review=reviewedSelections.get(p as object);
      guard(selection&&p&&review?.peer===peer,"Review REW selection first");
      guard(a.preview_id===review.id||(!review.superseded&&a.preview_id===undefined),"Use the latest REW preview_id");
      await permit("Применить проверенный набор замеров из окна REW с временной привязкой?");
      guard(selection===importPanel()&&p===selection.current(),"Selection changed");
      reviewedSelections.delete(p as object);selection.apply();break;
    }
    default:throw Error("Unknown workflow request");
  }
  return result();
}
