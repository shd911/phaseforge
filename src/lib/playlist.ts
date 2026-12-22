import {createSignal} from "solid-js";
import {appState,exportSampleRate} from "../stores/bands";
import {acquiring} from "../stores/studio";
import {editStamp} from "./phase-preview";
import {currentProjectPath} from "./project-io";
import {agentBusy,agentError,playerMac,playerTarget} from "./player-link";
import {checkPackage,currentPackage,verifiedPackage} from "./measurement-package";
import {observedSweep,verifySweep} from "./measurement-sweep";
import {checkCapture,referenceHint,referenceMismatch} from "./rew-capture";
import {L} from "./i18n";
import {recordStudioEvent} from "./studio-events";
const [planning,setPlanning]=createSignal(false);
export {planning};
export const sweepFile=()=>observedSweep(currentProjectPath()??"");
export const playlistReady=()=>{
  const r=verifiedPackage(),s=sweepFile();
  return !!(s&&r&&s.sha===r.sweepHash&&!r.queueProblem&&s.rate===exportSampleRate()&&s.sweep===appState.hqp?.sweep);
};
export function queuePrompt(){
  const mac=playerMac(),r=verifiedPackage(),s=sweepFile();
  const plan=r?.queuePlan;
  if(!mac||!plan||!s||!r.playlist)return "";
  return [mac.name+" · MUTE · "+r.State?.volume+" dB",
    ...r.playlist.map(t=>t.index+" · "+t.name+(plan.remove.includes(t.index)?L(" · удалить"," · remove"):L(" · оставить"," · keep"))),
    (plan.add?L("Добавить ","Add "):"")+s.name+" · "+s.rate+" Hz",
    L("Итог — один свип. Без воспроизведения. Файлы сохранятся.","Result: one sweep. No playback or file deletion.")].join("\n");
}
// Explicit two-phase action. No change until the caller has approved this exact list.
// A repeated action always starts with a fresh read, even after a lost response.
export async function preparePlaylist(port:number,permit:(prompt:string)=>Promise<boolean>,check=async()=>{}){
  const mac=playerMac(),pkg=currentPackage(),project=currentProjectPath(),stamp=editStamp();
  if(planning()||agentBusy()||acquiring()||!pkg||!project||playerTarget()!=="remote"||!verifiedPackage())
    throw Error(L("Проверьте Mac, пакет и активный профиль.","Check Mac, package and active profile."));
  setPlanning(true);
  try{
    const verify=async (who:typeof mac)=>{
      const c=await checkCapture(port,"hqp","manual");
      if(referenceMismatch(c))throw Error(referenceHint());
      const wave=await verifySweep(project,c,exportSampleRate(),appState.hqp?.sweep);
      await check();
      if(acquiring()||agentBusy()||!who||playerMac()!==who||editStamp()!==stamp||project!==currentProjectPath()||
          currentPackage()?.folder!==pkg.folder||!verifiedPackage())throw Error(L("Схема изменилась. Проверьте пакет.","Configuration changed. Check package."));
      return wave;
    };
    const s=await verify(mac);
    if(await checkPackage(undefined,s.sha))return {ready:true,changed:false};
    const preview=playerMac(),plan=verifiedPackage()?.queuePlan;
    const reason=()=>agentError()||playerMac()?.report?.problem||playerMac()?.report?.queueProblem||L("Проверьте пакет и плейлист заново.","Recheck the package and playlist.");
    if(!plan||!preview)throw Error(reason());
    const prompt=queuePrompt();
    if(!prompt||!await permit(prompt))return {ready:false,changed:false,cancelled:true};
    if((await verify(preview)).sha!==s.sha||queuePrompt()!==prompt)throw Error(reason());
    if(!await checkPackage(undefined,s.sha,plan.token))throw Error(reason());
    return {ready:true,changed:true};
  }catch(e){recordStudioEvent("playlist.prepare",e);throw e}
  finally{setPlanning(false)}
}
