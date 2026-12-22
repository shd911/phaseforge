import {bindEditor} from "../lib/editor-snapshot";
import {publicMessage} from "../lib/studio-events";
import {loadSweep,sweepIssue,type Sweep} from "../lib/measurement-sweep";
import {For,Show,createMemo,createSignal,onMount} from "solid-js";
import {invoke} from "@tauri-apps/api/core";
import {L} from "../lib/i18n";
import {isDirty,appState,applyRouting,exportSampleRate,geometryStamp} from "../stores/bands";
import {peqWarning} from "../stores/peq-optimize";
import {openMatrixWizard} from "../stores/studio";
import {currentProjectPath,projectName,projectDir,saveProject,saveProjectInner} from "../lib/project-io";
import {chosenOutputs,newRouting,withSpeaker,preset,referenceInput,routeCheck,type Routing} from "../lib/hqp";
import {matrixFir} from "../lib/fir-export";
import {primary} from "../lib/rew";
import {playerTarget,playerMac,agentBusy} from "../lib/player-link";
import {rememberPackage,type Receipt} from "../lib/measurement-package";
import {readRoutingXml,recallPlan,type OutputPlan} from "../lib/hqp-import";
import HqpImport from "./HqpImport";
import MatrixFields,{DacOutputs} from "./MatrixFields";
import NextAction from "./NextAction";
import Modal from "./Modal";

interface Review{
  name:string;project:string;rate:number;stamp:string;routing:Routing;
  remote?:{token:string;home:string};
  fir?:Awaited<ReturnType<typeof matrixFir>>;
}
interface Written{wavTiming?:import("../lib/hqp-timing").WavTiming;receipt?:Receipt;folder:string;with_settings:boolean;names:string[]}
export default function MatrixDialog(){
  const remote=()=>playerTarget()==="remote";
  const destination=()=>{
    const m=playerMac(),home=m?.report?.home;
    return remote()&&m&&home&&!agentBusy()?{home,token:m.token}:undefined;
  };
  const [sweep,setSweep]=createSignal<Sweep>();
  const [mapping,reviewMapping]=createSignal(false);
  const [draft,setDraft]=createSignal(newRouting(appState.bands,appState.hqp));
  const [play,setPlay]=createSignal(false),[busy,wait]=createSignal(false);
  const [error,fail]=createSignal(""),[confirmed,confirm]=createSignal(false);
  type Copy={name:string;xml:string;outputs?:number};
  const [template,file]=createSignal<Copy>();
  const [projectSource,setProjectSource]=createSignal<Copy>();
  const [saved,remember]=createSignal<Copy>(),[forgetting,forget]=createSignal(false);
  const [loading,loadingTemplate]=createSignal(true);
  const mismatch=()=>!!template()?.outputs&&template()!.outputs!==draft().outputs;
  const [review,stage]=createSignal<Review>(),[done,finish]=createSignal<Written>();
  const checked=createMemo(()=>routeCheck(draft(),exportSampleRate()));
  bindEditor("matrix",()=>({routing:draft(),checking:busy()||loading(),confirmed:confirmed(),mapping:mapping(),
    project_xml:!!projectSource(),template:!!template(),output_mismatch:mismatch(),review:!!review(),created:!!done(),
    issue:publicMessage(error()||checked().error||"")}));
  const hint=(field:string)=>checked().field===field?checked().error:undefined;
  const close=()=>{if(!busy())openMatrixWizard(false)};
  const back=()=>{if(busy())return;if(!review()||done())close();else{stage(undefined);fail("");confirm(false)}};
  const name=()=>projectName()??"";
  const failed=(e:unknown)=>fail(e instanceof Error?e.message:String(e));
  onMount(async()=>{
    try{
      const projectPath=currentProjectPath();
      if(projectPath&&!appState.hqp&&projectDir()){
        try{
          const note=await invoke<OutputPlan|null>("load_output_plan",{projectPath});
          if(note&&currentProjectPath()===projectPath&&!appState.hqp)setDraft(recallPlan(draft(),note));
        }catch(e){failed(e)}
      }
      if(projectPath&&projectDir()){
        const selected=await loadSweep(projectPath).catch(e=>{failed(e);return null});
        if(selected){
          setSweep(selected);
          setDraft(d=>withSpeaker({...d,sweep:selected.sweep},d.side));
        }
        const copy=await invoke<Copy|null>("measurement_asset",{projectPath,kind:"source"});
        if(copy?.xml){
          const source={name:copy.name,xml:copy.xml,outputs:readRoutingXml(copy.xml).outputs};
          file(source);setProjectSource(source);
        }
      }
      const t=await invoke<Copy|null>("hqp_template_load");
      if(t){remember(t);if(!template())file(t)}
    }catch(e){failed(e)}finally{loadingTemplate(false)}
  });
  async function storeTemplate(clear=false){
    const copy=template();
    wait(true);fail("");
    try{
      if(clear){
        await invoke("hqp_template_forget");
        if(copy===saved())file(undefined);
        remember(undefined);
      }else if(copy){
        const t={...copy,outputs:draft().outputs};
        await invoke("hqp_template_store",{template:t});
        remember(t);file(t);
      }
      forget(false);
    }catch(e){failed(e)}finally{wait(false)}
  }
  async function select(f?:File){
    if(!f)return;forget(false);fail("");
    try{
      wait(true);
      if(!/\.xml$/i.test(f.name)||f.size>8*1024*1024)throw Error(L("Нужна экспортированная копия XML до 8 МБ.","Select a settings XML export up to 8 MB."));
      const xml=await f.text();
      if(!xml.includes("<hqplayer")||xml.includes("\ufffd"))throw Error(L("Нужна копия настроек HQPlayer в UTF-8.","Choose an HQPlayer settings export in UTF-8."));
      file({name:f.name,xml,outputs:readRoutingXml(xml).outputs});
    }catch(e){failed(e)}finally{wait(false)}
  }
  function persist(q:Routing,stamp:string){
    if(JSON.stringify(appState.hqp)!==JSON.stringify(q)&&!applyRouting(q,stamp))
      throw Error(L("Проект изменился. Откройте схему заново.","Project changed. Reopen routing."));
  }
  async function save(){
    const q=checked().value;if(!q||busy())return;
    const path=currentProjectPath();
    wait(true);fail("");
    try{
      persist(q,geometryStamp());
      if(path&&isDirty())await saveProjectInner();
      if(path===currentProjectPath()) openMatrixWizard(false);
    }catch(e){failed(e)}finally{wait(false)}
  }
  const sweepError=()=>sweep()?sweepIssue(sweep()!,exportSampleRate(),draft().sweep):"";
  const blocked=()=>sweepError()?sweepError():mismatch()?L("В XML и проекте разное число выходов. Выберите подходящий XML.","Output count mismatch. Choose a matching XML."):
    remote()&&!sweep()?L("На шаге 5 подтвердите стереофайл свипа.","Confirm a stereo sweep at step 5."):
    remote()&&!template()?L("Для создания пакета выберите полный XML настроек. Карта и ФВЧ сохранятся.","Choose a full settings XML to write the package. Routing and filters are preserved."):
    remote()&&!destination()?L("На шаге 5 проверьте Mac и установите агент.","Check the Mac and install the agent in step 5."):
    remote()&&!currentProjectPath()?.includes("/Library/CloudStorage/GoogleDrive-")?L("Нужна общая папка проекта Google Drive.","Use a project in a shared Google Drive folder."):"";
  async function preview(){
    const routing=checked().value,project=currentProjectPath();
    if(!routing||busy()||loading())return;
    fail("");wait(true);
    try{
      if(!project||!projectDir()||!name())throw Error(L("Сначала сохраните проект в папке.","Save a folder project first."));
      const rate=exportSampleRate(),stamp=geometryStamp();


      if(play()&&!remote()){
        for(const [i,b] of appState.bands.entries()){
          const x=primary(b)?.info.studioCapture?.protection,row=routing.rows[i];
          if(x&&(x.hp!==row.hp||x.slope!==row.slope||x.rate!==rate))
            throw Error(b.name+L(" · защита отличается от основного замера."," · protection differs from primary measurement."));
        }
      }
      const fir=play()&&!remote()?await matrixFir(appState.bands,peqWarning):undefined;
      if(stamp!==geometryStamp()||project!==currentProjectPath())throw Error(L("Повторите проверку.","Review again."));
      if(fir?.playback.some(x=>x.level+routing.gain>0))
        throw Error(L("Снизьте общий уровень. В одном из выходов усиление выше 0 дБ.","Reduce gain. An output exceeds 0 dB."));
      stage({routing,name:name(),project,rate,stamp,fir,remote:destination()});confirm(false);
    }catch(e){failed(e)}finally{wait(false)}
  }
  async function write(){
    const r=review();if(!r||!confirmed()||busy()||blocked())return;
    fail("");wait(true);
    try{
      if(!!r.remote!==remote()||r.remote?.token!==destination()?.token||r.stamp!==geometryStamp()||r.project!==currentProjectPath())throw Error(L("Проект изменился. Повторите проверку.","Project changed. Review again."));
      const t=template();
      if(t&&!projectSource()&&projectDir()){
        await invoke("store_hqp_source",{projectPath:r.project,name:t.name,xml:t.xml});
        setProjectSource(t);
      }
      const result=await invoke<Written>("hqp_package",{data:{project:r.project,name:r.name,rate:r.rate,routing:r.routing,
        playback:r.fir?.playback,remote:r.remote,sweep_sha:sweep()?.sha,template:template()?.xml,confirmed:true}});
      if(r.project!==currentProjectPath())throw Error(L("Проект изменился.","Project changed."));
      persist(r.routing,r.stamp);
      if(result.receipt)rememberPackage(r.project,r.routing,r.rate,result.receipt);
      finish(result);
    }catch(e){failed(e);confirm(false)}finally{wait(false)}
  }
  const xmlPicker=()=>(
          <label class="studio-actions"><input type="file" accept=".xml" hidden onChange={e=>{void select(e.currentTarget.files?.[0]);e.currentTarget.value=""}}/>
            <span data-next-action={(remote()&&(!template()||!!draft().outputs&&mismatch()))?L("Выберите экспорт настроек HQPlayer","Select exported HQPlayer settings"):undefined} class="tb-btn">{L("Выбрать копию настроек XML…","Choose settings XML copy…")}</span>
            <span>{template()&&template()===projectSource()?L("Из проекта · ","Project · "):""}{template()?.name??L("Без шаблона","No template")}</span>
          </label>
  );
  return <Modal titleId="hq-title" dialogClass="pn-dialog studio-review matrix-dlg" overlayClass="pn-overlay" onEscape={back} onBackdrop={false}>
    <div class="studio-line"><strong class="pn-title" id="hq-title">{L("HQPlayer · каналы и защита","HQPlayer · routing and protection")}</strong><span>{name()} · {exportSampleRate()} Hz</span></div>
    <NextAction/>
    <div class="studio-scroll">
      <Show when={done()} fallback={<Show when={review()} fallback={<fieldset disabled={busy()||loading()}>
        <Show when={remote()}><strong>{L("Измерительный XML · ","Measurement XML · ")}{playerMac()?.name}</strong>
          {xmlPicker()}
          <Show when={!destination()}><div class="studio-warning">{L("Шаг 5 → Другой Mac → проверьте и установите агент b173.","Step 5 → Other Mac → check and install agent b173.")}</div></Show>
          <p>{L("При импорте все выходы −200 дБ. В каждой полосе активны её выходы и опора. Для путей к WAV используется Google Drive на Mac плеера.","All outputs start at −200 dB. Each profile enables its band and timing reference. WAV paths refer to Google Drive on the player Mac.")}</p>
        </Show>
        <Show when={sweep()}>{s=><div class="matrix-folder">{s().name} · {s().rate} Hz · {L("Свип","Sweep")} {s().sweep} · {L("Опора","Reference")} {referenceInput(s())}<div class="studio-warning">{sweepError()}</div></div>}</Show>
        <DacOutputs hint={hint("outputs")} value={draft().outputs} change={outputs=>setDraft({...draft(),outputs})}/>
        <details open={!remote()}><summary>{L("Обновить карту выходов из XML","Update routing from XML")}</summary>
          <HqpImport draft={draft()} wave={{rate:exportSampleRate()}} apply={d=>{setDraft(current=>({...current,rows:d.rows}));fail("")}} template={template()} onSource={t=>file({...t,outputs:readRoutingXml(t.xml).outputs})} review={reviewMapping}/>
        </details>
        <fieldset disabled={mapping()}><MatrixFields hint={hint} confirmedSweep={sweep()?.sweep} value={draft()} change={d=>{setDraft(d);fail("")}}/></fieldset>
        <div class="matrix-export">
          <Show when={!remote()}><label class="studio-check"><input type="checkbox" checked={play()} onChange={e=>setPlay(e.currentTarget.checked)}/>
            {L("Включить SUM и прослушивание с текущими FIR","Include SUM and playback with current FIRs")}</label>
          <p>{L("Для первых замеров достаточно защитных профилей. Для SUM и прослушивания защита добавляется к фильтрам Studio один раз.","Use protection alone for initial sweeps. SUM and playback add protection to Studio filters once.")}</p></Show>
          <Show when={!remote()}>{xmlPicker()}</Show>
          <div class="studio-actions">
            <Show when={template()&&template()!==saved()}>
              <button class="tb-btn" disabled={!draft().outputs} onClick={()=>void storeTemplate()}>{saved()?L("Заменить шаблон Studio","Replace Studio template"):L("Запомнить в Studio","Remember in Studio")}</button>
            </Show>
            <Show when={template()&&!remote()}><button class="tb-btn" onClick={()=>{file(undefined);fail("");forget(false)}}>{L("Без XML для этого пакета","Skip XML this time")}</button></Show>
            <Show when={saved()}>{t=><>
              <span>{L("Шаблон Studio","Studio template")} · {t().name} · {t().outputs} {L("вых.","out")}</span>
              <Show when={template()!==t()}><button class="tb-btn" onClick={()=>{file(t());fail("");forget(false)}}>{L("Использовать","Use template")}</button></Show>
              <button class="tb-btn" onClick={()=>forgetting()?void storeTemplate(true):forget(true)}>{forgetting()?L("Подтвердить удаление из Studio","Confirm removal from Studio"):L("Забыть","Forget")}</button>
              <Show when={forgetting()}><button class="tb-btn" onClick={()=>forget(false)}>{L("Отмена","Cancel")}</button></Show>
            </>}</Show>
          </div>
          <Show when={mismatch()}><p class="studio-warning">{L("Число выходов отличается от шаблона. Выберите подходящую копию или пропустите XML.","Output count differs from template. Choose a matching copy or skip XML.")}</p></Show>
          <Show when={template()}><p>{L("Сохранённая копия останется на этом Mac для всех проектов. После смены настроек плеера обновите шаблон.","A saved copy stays on this Mac for all projects. Refresh it after changing player settings.")}</p></Show>
          <Show when={remote()} fallback={<p>{template()?L("Будет создан новый XML со всеми исходными настройками и добавленными профилями. Храните его локально.","A new settings XML includes the existing settings and added presets. Keep it private."):
            L("Без копии создаются WAV, карта выходов и фрагмент XML. Для импорта настроек нужен исходный экспорт HQPlayer.","Without a template you get WAV, a routing map and an XML fragment. A settings import needs an exported HQPlayer template.")}</p>}>
            <p>{L("Нужен экспорт настроек рабочего HQPlayer. Его копия со всеми настройками попадёт в папку проекта на Google Drive.","Supply the player settings export. Its full copy will sync to the project folder in Google Drive.")}</p>
          </Show>
        </div>

      </fieldset>}>{r=><>
        <p>{L("Источник — стерео. Измеряемая сторона","Stereo source. Measured side")} {r().routing.side} · {L("Уровень","Gain")} {r().routing.gain} dB</p>
        <Show when={r().remote}>{d=><p class="matrix-folder">{playerMac()?.name} · {d().home}/Library/CloudStorage/{r().project.normalize("NFC").split("/Library/CloudStorage/")[1]?.split("/").slice(0,-1).join("/")}/HQPlayer/PF-…/protection<br/>MUTE · {L("все выходы","all outputs")} −200 dB · {L("ФВЧ сохраняются","HP filters retained")}</p>}</Show>
        <div class="matrix-table">
          <strong>{L("Профиль","Profile")}</strong><strong>{L("Вход → ЦАП","Input → DAC")}</strong><strong>{L("Защита","Protection")}</strong>
          <For each={r().routing.rows}>{b=><>
            <span>{r().remote?b.label:preset(r().name,b)}</span><span>{r().routing.sweep} → {chosenOutputs(r().routing,b).join(", ")}</span>
            <span>{b.hp} Hz · {b.slope} dB/oct</span>
          </>}</For>
          <strong>{L("Общая опора","Shared reference")}</strong><span>{referenceInput(r().routing)} → {r().routing.reference}</span>
          <span>{r().routing.reference_hp} Hz · {r().routing.reference_slope} dB/oct</span>
        </div>
        <Show when={r().remote}><details class="matrix-advice"><summary>{L("Все выходы в MUTE и при смене полосы","All outputs in MUTE and during switching")}</summary>
          <div class="matrix-table">
            <strong>{L("ЦАП","DAC")}</strong><strong>Source Ch</strong><strong>{L("ФВЧ в MUTE","HP in MUTE")}</strong>
            <For each={Array.from({length:r().routing.outputs},(_,i)=>i+1)}>{out=>{
              const q=r().routing, row=q.rows.find(x=>[...x.left,...x.right].includes(out));
              const ref=out===q.reference, onSide=row&&chosenOutputs(q,row).includes(out);
              const input=ref||!onSide?referenceInput(q):q.sweep;
              return <><span>{out}</span><span>{row||ref?(input==="R"?"2 · R":"1 · L"):"—"}</span>
                <span>{ref?q.reference_hp+" Hz":row?row.hp+" Hz":L("Не назначен","Unused")}</span></>
            }}</For>
          </div></details></Show>
        <Show when={r().fir}>{f=><>
          <p><strong>{r().name} · SUM</strong> · {L("Все полосы выбранной стороны и референс","All selected outputs plus reference")}</p>
          <p><strong>{r().name}</strong> · {L("Прослушивание","Playback")} · {f().summary.taps} taps + {L("хвост защиты","protection tail")}</p>
          <For each={f().summary.rows}>{(b,i)=><div class="studio-line"><span>{b.bandName} · L → {r().routing.rows[i()].left.join(", ")||"—"} · R → {r().routing.rows[i()].right.join(", ")||"—"}</span>
            <span>{Number((r().routing.gain+b.hostLevelDb).toFixed(3))} dB · {(b.convolverDelayMs-Math.min(0,...f().summary.rows.map(x=>x.convolverDelayMs))).toFixed(4)} ms</span>
            <For each={b.warnings}>{s=><p class="studio-warning">{s}</p>}</For></div>}</For>
          <Show when={appState.bands.some(b=>!primary(b)?.info.studioCapture?.protection)}>
            <p class="studio-warning">{L("Не все исходные замеры подтверждают эту защиту. Сумма и фаза могут отличаться от расчёта. Проверьте их до прослушивания.","Not every primary confirms this protection. Verify measured sum and phase before listening.")}</p>
          </Show>
        </>}</Show>
        <p>{L("В папке проекта появится новый каталог HQPlayer/PF-… с абсолютными ссылками на WAV. Плеер и исходный XML останутся без изменений.",
          "A new HQPlayer/PF-… directory will contain absolute WAV paths. The player and original XML remain untouched.")}</p>
        <Show when={!remote()||template()}><p>{template()?template()!.name+" → settings-with-profiles.xml":L("Только фрагмент profiles.xml. Для импорта нужна копия настроек.","profiles.xml is a fragment only. Add a template to import settings.")}</p></Show>
        <Show when={blocked()}><div class="studio-warning" role="status">{blocked()} <button class="tb-btn" onClick={back}>{L("Вернуться к настройкам","Return to settings")}</button></div></Show>
        <label data-next-action={(!confirmed()&&!blocked())?L("Сверьте маршруты, уровень и ФВЧ. Подтвердите схему.","Review outputs, gain and filters. Confirm the routing."):undefined} class="studio-check"><input type="checkbox" checked={confirmed()} disabled={busy()||!!blocked()} onChange={e=>confirm(e.currentTarget.checked)}/>
          {L("Сверил выходы, уровень, опору и ФВЧ с установленными головками. Пакет предназначен для стереовхода.","I checked outputs, gain, timing and protection. Stereo input only.")}</label>
      </>}</Show>}>{res=><>
        <h3>{L("Пакет создан","Package written")}</h3>
        <Show when={res().wavTiming}>{t=><p>{L("Все полосы и опора","All bands and reference")} · {t().taps} {L("отсчётов","samples")} · {t().rateHz} Hz</p>}</Show>
        <p class="matrix-folder">{res().folder}</p>
        <For each={res().names}>{n=><div class="studio-line">{n}</div>}</For>
        <Show when={res().receipt} fallback={<p>{res().with_settings?L("Импортируемая копия — settings-with-profiles.xml. После импорта выберите нужный профиль вручную.","Import settings-with-profiles.xml and select the intended profile manually."):L("profiles.xml — фрагмент. Не загружайте его как файл настроек.","profiles.xml is a fragment. Do not import it as settings.")}</p>}>{pkg=><>
          <p class="matrix-folder">{pkg().folder}/settings-with-profiles.xml</p>
          <p>{L("На шаге 5 нажмите «Проверить пакет». После сверки файлов примените пакет через агент и дождитесь подтверждения MUTE.","Use Check package in step 5. When synced, apply the package via the agent and wait for confirmation of MUTE.")}</p>
        </>}</Show>
        <Show when={isDirty()} fallback={<strong>{L("Проект сохранён","Project saved")}</strong>}>
          <div class="studio-actions"><strong>{L("Проект не сохранён","Unsaved project")}</strong><button class="dlg-btn dlg-btn-primary" data-next-action={L("Сохраните схему в проекте","Save routing in the project")} disabled={busy()} onClick={async()=>{wait(true);try{await saveProject()}finally{wait(false)}}}>{L("Сохранить проект","Save project")}</button></div>
        </Show>
        <p>{L(" До подачи звука проверьте профиль и графики каналов с отключёнными усилителями.","Verify profiles and graphs with power amps disconnected.")}</p>
      </>}</Show>
    </div>
    <Show when={!done()&&!review()&&checked().error}><div class="studio-warning" role="status">{checked().error}</div></Show>
    <Show when={error()}><p class="studio-warning" role="alert">{error()}</p></Show>
    <div class="studio-foot">
      <button class="dlg-btn" data-next-action={done()?L("Нажмите «Готово» для возврата в мастер","Select Done to return to the guide"):review()&&blocked()?L("Вернитесь к настройкам","Return to settings"):undefined} disabled={busy()} onClick={back}>{done()?L("Готово","Done"):review()?L("Назад","Back"):L("Закрыть","Close")}</button>
      <Show when={!done()}><div class="studio-actions">
        <Show when={!review()}><button class="dlg-btn" disabled={mapping()||!checked().value||busy()||loading()} onClick={save}>{currentProjectPath()?L("Сохранить проект","Save project"):L("Внести в проект","Apply routing")}</button></Show>
        <button class="dlg-btn dlg-btn-primary" data-next-action={review()?L("Создайте пакет. Плеер останется без изменений.","Create the package. The player stays unchanged."):L("Проверьте схему перед сборкой","Review routing before export")} disabled={mapping()||busy()||loading()||(review()?!!blocked()||!confirmed():!checked().value)} onClick={()=>review()?void write():void preview()}>
          {busy()?L("Подготовка…","Preparing…"):review()?L("Создать пакет","Write package"):L("Проверить схему","Review routing")}</button>
      </div></Show>
    </div>
  </Modal>
}
