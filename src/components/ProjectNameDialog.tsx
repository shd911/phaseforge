import {invoke} from "@tauri-apps/api/core";
import { createSignal, createEffect,on,untrack,For,Show } from "solid-js";
import { promptVisible, promptMode, resolvePrompt, chooseProjectParent, prepareWizard, finishWizard, projectDir, projectName, wizardSession, wizardStatus, queueWizardSave } from "../lib/project-io";
import type { ProjectPromptResult } from "../lib/project-io";
import Modal from "./Modal";
import {STANDARD_SAMPLE_RATES} from "../lib/types";
import type {WaveRate} from "../lib/setup-draft";
import {outputPlan} from "../lib/hqp-import";
import HqpImport from "./HqpImport";
import MatrixFields,{DacOutputs} from "./MatrixFields";
import {newBands,newRouting,routeCheck,type Draft} from "../lib/hqp";
import {folders,pickPlanFiles} from "../lib/project-folders";
import {showToast} from "../lib/toast";
import { L } from "../lib/i18n";

export default function ProjectNameDialog() {
  const [source,setSource]=createSignal<{name:string;xml:string}>();
  const [location,showLocation]=createSignal(false),[parent,selectParent]=createSignal("");
  const [working,setWorking]=createSignal(false),[message,report]=createSignal("");
  const [name, setName] = createSignal("");
  const [plan,files]=createSignal<string[]>([]);
  const [picking,wait]=createSignal(false);
  async function pick(){
    wait(true);
    try{const selected=await pickPlanFiles();if(promptVisible()&&selected.length)files([...new Set([...plan(),...selected])])}
    catch(e){showToast(String(e),"warn")}finally{wait(false)}
  }
  const [guide,chooseGuide]=createSignal(true);
  const [bandCount, setBandCount] = createSignal(2);

  const [wave,setWave]=createSignal<WaveRate>({rate:48000});
  const rate=()=>wave().rate;
  const [hasImport,imported]=createSignal(false),[noteOnly,saveNote]=createSignal(false);
  const [mapping,reviewMapping]=createSignal(false);
  const [draft,setDraft]=createSignal<Draft>();
  const [method,setMethod]=createSignal<"hqp"|"direct"|"later">("hqp");
  createEffect(()=>{if(!promptVisible()){setSource(undefined);showLocation(false);selectParent("");report("");files([]);imported(false);saveNote(false);setDraft(undefined);setMethod("hqp");setName("");setBandCount(2);setWave({rate:48000})}});
  const asNote=()=>hasImport()&&noteOnly()&&method()==="hqp";
  function checked():{value?:ProjectPromptResult["hqp"];note?:ProjectPromptResult["outputsNote"];error?:string}|undefined{
    if(!draft()||method()!=="hqp")return;
    if(asNote()){
      try{return {note:outputPlan(draft()!)}}catch(e){return {error:(e as Error).message}}
    }
    return routeCheck(draft()!,rate());
  }
  createEffect(on(wizardSession,session=>{
    if(!session)return;
    const d=session.initial;
    setName(projectName()??"");setBandCount(d.routing.rows.length);chooseGuide(d.guide);
    setWave({rate:d.rate,rateSource:d.rateSource});setMethod(d.method);imported(d.imported);saveNote(d.noteOnly);
    setDraft(d.routing);showLocation(false);
  }));
  createEffect(()=>{
    const routing=draft();
    if(!routing||!wizardSession())return;
    const data={routing,...wave(),method:method(),guide:guide(),imported:hasImport(),noteOnly:noteOnly()};
    untrack(()=>queueWizardSave(data));
  });
  async function chooseFolder(){
    if(working())return;
    setWorking(true);report("");
    try{
      const dir=await chooseProjectParent(name().trim());
      if(dir)selectParent(dir);
    }catch(e){report(String(e))}finally{setWorking(false)}
  }
  async function createFolder(){
    if(!parent()||working())return;
    setWorking(true);report("");
    try{
      const routing=newRouting(newBands(bandCount()));
      const created=await prepareWizard({name:name().trim(),bandCount:bandCount(),labels:routing.rows.map(r=>r.label),planFiles:plan()},
        parent(),{routing,...wave(),guide:guide(),method:"hqp",imported:false,noteOnly:false});
      if(created===false){resolvePrompt(null);return}
      if(!created)report(L("Проверьте имя и место. Существующие папки не перезаписываются.","Check the name and location. Existing folders are never overwritten."));
    }catch(e){report(String(e))}finally{setWorking(false)}
  }
  const labels=()=>draft()!.rows.map(r=>r.label.trim());
  const invalid=()=>!!checked()?.error||labels().some(v=>!v)||new Set(labels().map(v=>v.toLowerCase())).size!==labels().length;
  async function finish(later=false){
    if(working()||mapping()||(!later&&invalid()))return;
    setWorking(true);
    try{
      const src=source(),path=wizardSession()?.path;
      if(src&&path&&method()==="hqp")await invoke("store_hqp_source",{projectPath:path,name:src.name,xml:src.xml});
      await finishWizard(later?undefined:{outputsNote:checked()?.note,name:name().trim(),bandCount:bandCount(),guide:guide(),labels:labels(),sampleRate:rate(),direct:method()==="direct",hqp:checked()?.value});
    }catch(e){showToast(String(e),"warn")}finally{setWorking(false)}
  }
  function handleCreate() {
    if(picking())return;
    const v = name().trim();
    if(v&&!isSaveAs()){showLocation(true);return}
    if (v) resolvePrompt({ name: v, bandCount: bandCount(), guide: !isSaveAs()&&guide() });
  }

  function handleCancel() {
    resolvePrompt(null);
  }

  function incBands() {
    setBandCount((c) => Math.min(8, c + 1));
  }
  function decBands() {
    setBandCount((c) => Math.max(1, c - 1));
  }

  const isSaveAs = () => promptMode() === "saveAs";

  return (
    <Show when={promptVisible()}>
      <Show when={draft()} fallback={
      <Show when={!location()} fallback={
        <Modal overlayClass="pn-overlay" dialogClass="pn-dialog pf-location-dialog" titleId="location-title"
          onBackdrop={false} onEscape={()=>{if(!working())showLocation(false)}}>
          <div id="location-title" class="pn-title">{L("2 · Папка проекта","2 · Project folder")}</div>
          <p>{L("Выберите, где создать отдельную папку для проекта.","Choose a parent folder for the new project.")}</p>
          <button type="button" class="tb-btn pf-choose-folder" disabled={working()} onClick={()=>void chooseFolder()}>
            {parent()?L("Изменить расположение…","Change location…"):L("Выбрать расположение…","Choose location…")}
          </button>
          <div class="pf-destination">
            <Show when={parent()}><span>{parent().replace(/[/\\]$/,"")}/</span></Show><strong>{name().trim()}/</strong>
            <div>{name().trim()}.pfproj</div>
            <For each={folders}>{f=><div><b>{f.dir}/</b> {L(f.ru,f.en)} {f.dir==="plan"&&plan().length?" · "+plan().length:""}</div>}</For>
          </div>
          <p>{L("Сразу сохраним проект и выбранные материалы. На следующем шаге настройки каналов будут сохраняться в черновик.","Save the project and selected files now. Channel settings will autosave as a draft on the next step.")}</p>
          <Show when={message()}><p class="studio-warning" role="alert">{message()}</p></Show>
          <div class="studio-foot">
            <button class="dlg-btn" disabled={working()} onClick={()=>showLocation(false)}>{L("Назад","Back")}</button>
            <button class="dlg-btn dlg-btn-primary" disabled={working()||!parent()} onClick={()=>void createFolder()}>{L("Создать и продолжить →","Create and continue →")}</button>
          </div>
        </Modal>}>
      <Modal overlayClass="pn-overlay" dialogClass="pn-dialog" titleId="pn-dlg-title"
        onEnter={handleCreate} onEscape={handleCancel}>
          <div class="pn-title" id="pn-dlg-title">{isSaveAs() ? L("Сохранить как", "Save As") : L("Новый проект", "New project")}</div>

          <label class="pn-label" for="pn-name">{L("Название проекта", "Project name")}</label>
          <input
            ref={(el) => {
              requestAnimationFrame(() => el.focus());
            }}
            id="pn-name"
            class="pn-input"
            type="text"
            placeholder={L("Мой проект", "My project")}
            value={name()}
            onInput={(e) => setName(e.currentTarget.value)}
          />

          <Show when={!isSaveAs()}>
            <label class="pn-label" id="pn-band-count">{L("Количество полос", "Number of bands")}</label>
            <div class="pn-band-count" role="group" aria-labelledby="pn-band-count">
              <button class="pn-bc-btn" onClick={decBands} disabled={bandCount() <= 1} aria-label={L("Меньше полос", "Fewer bands")}>−</button>
              <span class="pn-bc-value">{bandCount()}</span>
              <button class="pn-bc-btn" onClick={incBands} disabled={bandCount() >= 8} aria-label={L("Больше полос", "More bands")}>+</button>
            </div>
            <div class="pf-plan-pick">
              <button class="tb-btn" disabled={picking()} onClick={()=>void pick()}>{L("1 · Ситуационный план…","1 · Room layout…")}</button>
              <Show when={plan().length} fallback={<span>{L("Можно позже","Optional")}</span>}>
                <span title={plan().join(" · ")}>{L("Файлов","Files")} · {plan().length}</span>
                <button class="tb-btn" onClick={()=>files([])}>{L("Снять выбор","Clear")}</button>
              </Show>
            </div>
            <label class="studio-check"><input type="checkbox" checked={guide()} onChange={e=>chooseGuide(e.currentTarget.checked)}/>
              {L("Открыть пошаговую настройку","Open guided setup")}</label>
          </Show>

          <div class="pn-buttons">
            <button class="dlg-btn" onClick={handleCancel}>{L("Отмена", "Cancel")}</button>
            <button
              class="dlg-btn dlg-btn-primary"
              onClick={handleCreate}
              disabled={!name().trim()}
            >{isSaveAs() ? L("Сохранить", "Save") : L("Далее →", "Next →")}</button>
          </div>
      </Modal></Show>}>
        <Modal overlayClass="pn-overlay" dialogClass="pn-dialog studio-review matrix-dlg" titleId="matrix-create" onEscape={()=>void finish(true)} onBackdrop={false}>
          <div class="studio-line"><strong id="matrix-create" class="pn-title">3 · {name()} · {L("Динамики и каналы","Drivers and outputs")}</strong>
            <span classList={{"studio-warning":wizardStatus()==="error"}} title={projectDir()??""} role="status">
              {wizardStatus()==="saving"?L("Сохранение…","Saving…"):wizardStatus()==="error"?L("Не удалось сохранить черновик","Draft save failed"):L("Черновик сохранён","Draft saved")}
            </span></div>
          <fieldset class="studio-scroll" disabled={working()}>
            <div class="studio-actions matrix-tabs">
              <button class="tb-btn" aria-pressed={method()==="hqp"} onClick={()=>setMethod("hqp")}>HQPlayer</button>
              <button class="tb-btn" aria-pressed={method()==="direct"} onClick={()=>setMethod("direct")}>{L("REW напрямую","Direct REW")}</button>
              <button class="tb-btn" aria-pressed={method()==="later"} onClick={()=>setMethod("later")}>{L("Настроить позже","Decide later")}</button>
              <label style={{"margin-left":"auto"}}>WAV · Hz{wave().rateSource==="xml"?" · XML":""} <select value={rate()} onChange={e=>setWave({rate:Number(e.currentTarget.value),rateSource:"manual"})}>
                <For each={STANDARD_SAMPLE_RATES}>{v=><option selected={rate()===v} value={v}>{v}</option>}</For>
              </select></label>
            </div>
            <Show when={method()==="hqp"}>
              <DacOutputs value={draft()!.outputs} change={outputs=>setDraft({...draft()!,outputs})}/>
              <small>{L("Копия XML со всеми настройками сохранится в plan/hqplayer. В облачной папке она синхронизируется.","A full settings copy will be saved under plan/hqplayer and synced for cloud projects.")}</small>
              <HqpImport onSource={setSource} onUndo={()=>setSource(undefined)} draft={draft()!} wave={wave()} setWave={setWave} review={reviewMapping} apply={d=>{
                if(!hasImport()&&!d.reference&&!d.rows.some(r=>r.hp))saveNote(true);
                setDraft(current=>({...current!,rows:d.rows}));imported(true);
              }}/>
              <Show when={hasImport()&&!mapping()}>
                <label class="studio-check"><input type="checkbox" checked={noteOnly()} onChange={e=>saveNote(e.currentTarget.checked)}/>
                  {L("Сохранить только карту выходов. Защиту и опору настрою позже.","Save channel map only. Set protection and reference later.")}</label>
              </Show>
            </Show>
            <fieldset disabled={mapping()}>
              <MatrixFields value={draft()!} change={setDraft} mapOnly={asNote()} namesOnly={method()!=="hqp"}/>
            </fieldset>
            <p>{asNote()?L("В plan/outputs.json сохранятся только полосы и выходы ЦАП. Экспорт и запуск замера по черновику недоступны.","Only bands and outputs go to plan/outputs.json. This draft cannot drive measurements or exports."):method()==="hqp"?L("Проверьте назначения. Защита и опора применятся после подтверждения.","Save routing with the project and prepare a package offline."):L("Схему HQPlayer можно добавить позже через меню «Проект».","HQPlayer routing remains available in the Project menu.")}</p>
          </fieldset>
          <div class="studio-foot"><button class="dlg-btn" disabled={working()||mapping()} onClick={()=>void finish(true)}>{L("Продолжить позже","Continue later")}</button>
          <Show when={!mapping()&&invalid()}><span class="studio-warning">{checked()?.error??L("Укажите разные названия.","Enter distinct names.")}</span></Show>
            <button class="dlg-btn dlg-btn-primary" disabled={working()||mapping()||invalid()} onClick={()=>void finish()}>{L("Сохранить и продолжить","Save and continue")}</button>
          </div>
        </Modal>
      </Show>
    </Show>
  );
}
