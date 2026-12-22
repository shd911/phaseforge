import {createSignal,createResource,Show} from "solid-js";
import {open} from "@tauri-apps/plugin-dialog";
import {invoke} from "@tauri-apps/api/core";
import {L} from "../lib/i18n";
import {currentProjectPath,saveProjectInner} from "../lib/project-io";
import {appState,exportSampleRate,applyRouting,geometryStamp,isDirty} from "../stores/bands";
import {observedSweep,inspectSweep,loadSweep,sweepIssue,sweepRelative,type Sweep} from "../lib/measurement-sweep";
import {newRouting,withSpeaker,routing,type Side} from "../lib/hqp";
import {currentPackage,forgetPackage,verifiedPackage} from "../lib/measurement-package";
import {agentBusy} from "../lib/player-link";
export default function SweepChooser(p:{setup?:boolean;rew?:string|null;onChange?:()=>void;onEdit?:()=>void;locked?:boolean}){
  const [loaded,{refetch}]=createResource(currentProjectPath,async path=>{
    try{return {file:await loadSweep(path)}}catch(e){return {error:String(e)}}
  });
  const stored=()=>{const data=loaded(),s=observedSweep(currentProjectPath()??"");return s?{file:s,error:undefined}:data};
  const [candidate,stage]=createSignal<{path:string;file:Awaited<ReturnType<typeof inspectSweep>>;project:string}>();
  const [channel,select]=createSignal<Side>();
  const [busy,wait]=createSignal(false),[error,fail]=createSignal("");
  const liveBand=()=>verifiedPackage()?.active && verifiedPackage()?.active!==currentPackage()?.names[0];
  const disabled=()=>!!(p.locked||busy()||agentBusy()||!currentProjectPath()||liveBand());
  async function updateRouting(project:string,sweep:Side,side:Side){
    if(project!==currentProjectPath())return;
    const q=appState.hqp;if(!q)return;
    const draft=newRouting(appState.bands,q);
    const next=routing(withSpeaker({...draft,sweep},side),exportSampleRate());
    if(q.side===side&&q.sweep===sweep&&q.reference===next.reference)return;
    const wasDirty=isDirty();
    if(!applyRouting(next,geometryStamp()))throw Error(L("Не удалось обновить схему. Откройте каналы HQPlayer.","Review HQPlayer routing."));
    forgetPackage(project);
    if(!wasDirty&&project===currentProjectPath())await saveProjectInner();
  }
  async function changeSide(side:Side){
    const project=currentProjectPath(),wav=stored()?.file;
    if(!wav||!project||disabled()||wav.rate!==exportSampleRate())return;
    wait(true);fail("");
    try{await updateRouting(project,wav.sweep,side);p.onChange?.()}
    catch(e){fail(String(e))}finally{wait(false)}
  }
  async function choose(file?:string){
    const project=currentProjectPath();
    if(disabled()||!project)return;
    wait(true);fail("");p.onEdit?.();
    try{
      const path=file||await open({multiple:false,filters:[{name:"REW · Measurement Sweep",extensions:["wav"]}]});
      if(!path||typeof path!=="string")return;
      const found=await inspectSweep(path);
      if(currentProjectPath()!==project)return;
      stage({path,project,file:found});select(found.sweep??undefined);
    }catch(e){fail(String(e))}finally{wait(false)}
  }
  async function save(){
    const d=candidate(),sweep=channel();
    if(disabled()||!d||!sweep||d.project!==currentProjectPath()||d.file.rate!==exportSampleRate())return;
    wait(true);fail("");
    try{
      await invoke("inspect_sweep",{projectPath:d.project,path:d.path,sweep,expected:d.file.sha});
      if(d.project!==currentProjectPath())return;
      if(stored()?.file?.sha!==d.file.sha || stored()?.file?.sweep!==sweep)forgetPackage(d.project);
      stage(undefined);await refetch();
      if(d.project!==currentProjectPath())return;
      if(stored()?.file?.sha!==d.file.sha||stored()?.file?.sweep!==sweep)throw Error(L("Проверьте сохранённый WAV.","Check the saved WAV."));
      if(appState.hqp)await updateRouting(d.project,sweep,appState.hqp.side);
      p.onChange?.();
    }catch(e){fail(String(e))}finally{wait(false)}
  }
  const other=(s:Side)=>s==="L"?"R":"L";
  const folder=()=>currentPackage()?.folder.split("/HQPlayer/PF-")[0];
  return <div class="sweep-choice">
    <div class="studio-actions"><strong>WAV · {L("Свип","Sweep")}</strong>
      <button class="tb-btn" data-next-action={!candidate()&&(!stored()?.file||stored()?.file?.rate!==exportSampleRate())?L("Выберите стереофайл свипа из REW","Select a stereo REW sweep WAV"):undefined} disabled={disabled()} onClick={()=>void choose()}>{L("Выбрать WAV свипа…","Choose sweep WAV…")}</button>
      <Show when={p.rew}><button class="tb-btn" disabled={disabled()} onClick={()=>void choose(p.rew!)}>{L("Взять из REW","Use REW file")}</button></Show>
    </div>
    <Show when={liveBand()}><small>{L("Перед сменой WAV или стороны верните MUTE.","Return to MUTE before changing the WAV or side.")}</small></Show>
    <Show when={candidate()} fallback={<Show when={stored()?.file} fallback={<small>{stored()?.error||L("Нужен стереофайл Measurement Sweep с опорой. Выбор не запускает звук.","Select a stereo Measurement Sweep with timing reference. No audio starts.")}</small>}>{s=><>
      <div class="matrix-folder">{s().name} · {s().rate} Hz · {L("Свип","Sweep")} {s().sweep} · {L("Опора","Reference")} {other(s().sweep)}</div>
      <Show when={p.setup&&appState.hqp}>{q=><div class="player-choices">
        <strong>{L("Измеряем АС","Speaker")}</strong>
        {(["L","R"] as const).map(side=><button type="button" class="tb-btn" aria-pressed={q().side===side}
          disabled={disabled()||s().rate!==exportSampleRate()} onClick={()=>void changeSide(side)}>{side}</button>)}
        <span>{L("Свип","Sweep")} {s().sweep} → {q().rows.map(b=>(q().side==="R"?b.right:b.left).join("+")).join(" / ")} · {L("Опора","Reference")} {other(s().sweep)} → {q().reference}</span>
      </div>}</Show>
      <Show when={sweepIssue(s(),exportSampleRate(),appState.hqp?.sweep)}>{msg=><div class="studio-warning">{msg()}
        <Show when={p.setup&&appState.hqp&&s().rate===exportSampleRate()}><button class="tb-btn" data-next-action={L("Согласуйте схему с подтверждённым WAV","Match the confirmed WAV")} disabled={disabled()} onClick={()=>void changeSide(appState.hqp!.side)}>{L("Согласовать с WAV","Match WAV")}</button></Show>
      </div>}</Show>
      <details><summary>{L("Файл для REW и плеера","File for REW and player")}</summary>
        <div class="matrix-folder">REW · {currentProjectPath()?.replace(/[^/]+$/,"")}{sweepRelative(s())}</div>
        <Show when={folder()}><div class="matrix-folder">HQPlayer · {folder()}/{sweepRelative(s())}</div></Show>
        <small>{L("В REW выберите From file и Acoustic. После применения пакета загрузите этот же свип в очередь HQPlayer вручную.","Select From file and Acoustic in REW. Queue the same sweep in HQPlayer after applying the package.")}</small>
      </details>
    </>}</Show>}>{d=><>
      <div class="matrix-folder">{d().file.name} · {d().file.rate} Hz · 2 {L("канала","channels")}</div>
      <Show when={d().file.rate!==exportSampleRate()}><div class="studio-warning">{L("В проекте другая частота","Project rate differs")} · {exportSampleRate()} Hz</div></Show>
      <Show when={d().file.sweep} fallback={<small class="studio-warning">{L("Сигнал неоднозначен. Сверьте каналы с генератором REW и укажите их вручную.","Uncertain signal. Confirm the channels manually against REW.")}</small>}>
        <small>{L("Определено по сигналу","Detected from samples")} · {L("Свип","Sweep")} {d().file.sweep} · {L("Опора","Reference")} {other(d().file.sweep!)}</small>
      </Show>
      <details data-next-action={!channel()?L("Укажите каналы по настройкам генератора REW","Choose the channels used in REW"):undefined} open={!d().file.sweep}><summary>{L("Расширенные настройки WAV","Advanced WAV settings")}</summary>
        <div class="player-choices">
          {(["L","R"] as const).map(x=><button type="button" class="tb-btn" disabled={disabled()} aria-pressed={channel()===x} onClick={()=>select(x)}>{L("Свип","Sweep")} {x} · {L("Опора","Reference")} {other(x)}</button>)}
        </div>
      </details>
      <Show when={channel()}><small>{L("В проект","Save")} · {L("Свип","Sweep")} {channel()} · {L("Опора","Reference")} {other(channel()!)}</small></Show>
      <div class="studio-actions">
        <button data-next-action={L("Сверьте каналы и подтвердите WAV","Review the channels and confirm the WAV")} class="dlg-btn dlg-btn-primary" disabled={disabled()||!channel()||d().file.rate!==exportSampleRate()} onClick={()=>void save()}>{L("Подтвердить WAV","Confirm WAV")}</button>
        <button class="tb-btn" disabled={disabled()} data-next-action={(d().file.rate!==exportSampleRate())?L("Выберите WAV с частотой проекта","Choose a WAV at the project rate"):undefined} onClick={()=>{stage(undefined);fail("");p.onChange?.()}}>{L("Отмена","Cancel")}</button>
      </div>
    </>}</Show>
    <Show when={error()}><div role="alert" class="studio-warning">{error()}</div></Show>
  </div>
}
