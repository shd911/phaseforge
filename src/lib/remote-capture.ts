import {inspectMac,playerMac,agentBusy,agentError,reportedVolume,sshHost} from "./player-link";
import {currentPackage,verifiedPackage,checkPackage,type Receipt} from "./measurement-package";
import {exportSampleRate} from "../stores/bands";
import {invoke} from "@tauri-apps/api/core";

// Lock the destination across REW's asynchronous readiness notification.
// A failed Play response is ambiguous. Stop uses the original target even
// if the UI cleared its snapshot and must never repeat the Play request.
export function remoteSession(profile:string,db:number,sha:string){
  const pkg=currentPackage(),host=sshHost().trim(),r=verifiedPackage();
  if(!pkg||pkg.sweepSha!==sha||!profile||!pkg.names.slice(1).includes(profile)||
    r?.active!==profile||r.sweepHash!==sha||reportedVolume(r)!==db||!(db<0))throw Error("Recheck remote profile, WAV and volume");
  let attempt:Promise<void>|undefined,closed=false,completion:Promise<void>|undefined;
  let cancelled=false,stopping:Promise<void>|undefined;
  function stopOnce(){
    return stopping??=(async()=>{
      const s=await invoke<import("./player-link").MacSnapshot>("hqp_agent",{host,expected:pkg!.token,install:false,request:{receipt:pkg,action:"stop"}});
      if(s.token!==pkg!.token||s.report?.problem||s.report?.transport!=="stopped")throw Error("Stop unconfirmed");
    })();
  }
  const same=()=>playerMac()?.token===pkg.token&&host===sshHost().trim()&&currentPackage()?.folder===pkg.folder;
  return {
    play:async()=>{
      if(closed||attempt||!same()||agentBusy())throw Error("Stale or already started");
      attempt=inspectMac(false,{receipt:pkg,action:"sweep",previous:profile,expectedLevel:db,sweepHash:sha,
        sweepChannel:pkg.sweep,sweepRate:exportSampleRate()}).then(()=>{
          // The native command can resolve even when the player did not acknowledge Play.
          // Share that failure with finish(), including when both calls overlap.
          const report=playerMac()?.report;
          if(closed||!same()||report?.problem||report?.transport!=="playAcknowledged")
            throw Error(agentError()||report?.problem||"Play unconfirmed");
        });
      await attempt;
    },
    finish:(cancel:boolean,revoked=()=>false)=>{
      if(cancel)cancelled=true;
      closed=true;
      return completion??=(async()=>{
        // Settle a lost acknowledgement, then issue at most one Stop. The
        // native contact has a hard timeout. Never redirect or replay Play.
        if(attempt)await attempt.catch(()=>{cancelled=true});
        // A cancellation can arrive while the final profile check or MUTE
        // is in flight. Re-read the grant after each acknowledgement. If the
        // profile is unknown after Play, stop only the originally pinned host.
        const cancelIfNeeded=async()=>{
          if(revoked())cancelled=true;
          if(cancelled&&attempt)await stopOnce();
        };
        let muted=false,failed=false,failure:unknown;
        try{
          await cancelIfNeeded();
          if(!same()||!await checkPackage()||!same()||verifiedPackage()?.active!==profile)
            throw Error("Проверьте плеер. Профиль не подтверждён.");
          await cancelIfNeeded();
          const changed=reportedVolume(verifiedPackage())!==db;
          if(!same()||!await checkPackage(0)||!same()||verifiedPackage()?.active!==pkg.names[0])
            throw Error("Возврат MUTE не подтверждён.");
          muted=true;
          if(changed||reportedVolume(verifiedPackage())!==db)throw Error("Изменилась громкость. MUTE подтверждён.");
        }catch(error){
          failed=true;failure=error;
        }
        if(!muted)cancelled=true;
        try{await cancelIfNeeded()}
        catch(stopError){
          if(failed&&failure!==stopError)
            throw Error(String(failure)+" · "+String(stopError));
          throw stopError;
        }
        if(failed)throw failure;
      })();
    }
  };
}
export async function playerControl(receipt:Receipt,action:"volume"|"stop",level?:number,previous?:number){
  const r=verifiedPackage();
  if(agentBusy()||receipt.folder!==currentPackage()?.folder)throw Error("Player changed");
  if(action==="volume"&&(!r||r.active!==receipt.names[0]||previous===undefined||reportedVolume(r)!==previous||
    level===undefined||!Number.isFinite(level)||level< -100||level> -1))throw Error("Verify MUTE and master gain");
  const before=playerMac();
  await inspectMac(false,{receipt,action,level,expectedLevel:previous,previous:r?.active});
  const now=playerMac()?.report;
  if(playerMac()===before||!now||now.problem||now.transport!==(action==="volume"?"level":"stopped")||
    action==="volume"&&reportedVolume(now)!==level)throw Error(agentError()||now?.problem||"Player command unconfirmed");
  if(!await checkPackage()||receipt.folder!==currentPackage()?.folder||action==="volume"&&(reportedVolume(verifiedPackage())!==level||verifiedPackage()?.active!==receipt.names[0]))throw Error("Recheck profile after player command");
}
