import {For,Show,createMemo,createSignal,onMount} from "solid-js";
import {setupStatus} from "../lib/setup";
import Modal from "./Modal";
import {appState} from "../stores/bands";
import RewCapture from "./RewCapture";
import type {CaptureOptions} from "../lib/rew-capture";
import {afterSetupAction,openRew,captureRequest,playback,acquiring} from "../stores/studio";
import {L} from "../lib/i18n";
import {showToast} from "../lib/toast";
import {bindImport} from "../lib/capture-controls";
import {summary,describePlan,listRew,prepareRew,applyRew,reference,unknownTiming,asChoice,
 type RewChoice,type RewTrace,type RewInfo,type RewList,type RewPlan} from "../lib/rew";

const [port,setPort]=createSignal(4735);
const time=(v?:number)=>v==null?"—":(v*1000).toFixed(4)+" ms";
const roleLabel=(s:string)=>s==="primary"?L("Основной","Primary"):s==="support"?L("Для PEQ","Support PEQ"):L("Хранить","Store only");
export default function RewDialog(props:{bandId:string}){
  const [capture,setCapture]=createSignal<CaptureOptions|undefined>(captureRequest());
  const samples=new Map<string,RewTrace>();
  if(capture()?.port)setPort(capture()!.port!);
  const [id,select]=createSignal(props.bandId);
  const [list,setList]=createSignal<RewList>();
  const [loading,busy]=createSignal(false);
  const [connection,warn]=createSignal(""),[error,fail]=createSignal("");
  const [draft,change]=createSignal<Record<string,RewChoice[]>>({});
  const [plan,stage]=createSignal<RewPlan>();
  const close=()=>openRew(null);
  const band=()=>appState.bands.find(b=>b.id===id())!;
  const saved=(uuid:string)=>band()?.rew?.find(t=>t.uuid===uuid);
  const choices=(key:string)=>draft()[key]??appState.bands.find(b=>b.id===key)?.rew?.map(asChoice)??[];
  const chosen=(uuid:string)=>choices(id()).find(t=>t.uuid===uuid);
  const rows=createMemo(()=>{
    const live=[...(list()?.measurements??[])];
    for(const [uuid,t] of samples)if(!live.some(x=>x.uuid===uuid))live.push(t.info);
    return [...live,...(band()?.rew??[]).filter(t=>!live.some(l=>l.uuid===t.uuid)).map(t=>t.info)];
  });
  function update(uuid:string,v:Partial<RewChoice>|null){
    const a=choices(id()).filter(t=>t.uuid!==uuid).map(t=>
      v?.role==="primary"&&t.role==="primary"?{...t,role:"stored" as const}:t);
    if(v)a.push({...chosen(uuid),uuid,role:chosen(uuid)?.role??"stored",...v});
    change(old=>({...old,[id()]:a}));
    fail("");
  }
  async function connect(){
    warn("");fail("");busy(true);
    try{setList(await listRew(port()))}catch(e){setList(undefined);warn(String(e))}
    finally{busy(false)}
  }
  onMount(()=>{if(!capture())void connect()});
  function addSample(t:RewTrace,next:RewList){
    samples.set(t.uuid,t);setList(next);warn("");update(t.uuid,asChoice(t));
  }
  function back(){
    if(capture()?.sum){close();return}
    setCapture(undefined);void connect();
  }
  async function preview(){
    fail("");busy(true);
    try{
      const rows=Object.entries(draft()).map(([band_id,traces])=>({band_id,traces}));
      stage(await prepareRew(rows,port(),samples));
    }catch(e){fail(String(e))}finally{busy(false)}
  }
  function apply(){
    const p=plan();
    if(!p||!applyRew(p)){fail(L("Проект изменился. Повторите импорт.","Project changed. Retry import."));return}
    const status=setupStatus(appState);
    if(status.phase_bands===status.bands&&!status.warnings.length)afterSetupAction(5,6);
    close();
    showToast(L("Замеры REW добавлены в проект. ⌘Z для отмены.","REW selection applied. Undo to restore previous inputs."),"info");
  }
  bindImport({
    current:()=>plan(),traces:()=>Array.from(samples.values()),
    snapshot:()=>({band_id:id(),port:port(),busy:loading(),capture:!!capture(),error:error()||connection()||null,
      available:list()?.measurements.map(t=>({uuid:t.uuid,title:t.title})),captured:Array.from(samples.values(),summary),
      bands:appState.bands.map(b=>({band_id:b.id,dirty:!!draft()[b.id],choices:choices(b.id),applied:b.rew?.map(summary)??[]})),
      warnings:plan()?.warnings??[],preview:plan()?describePlan(plan()!):null}),
    replace:rows=>{
      if(capture()||loading()||new Set(rows.map(r=>r.band_id)).size!==rows.length||rows.some(r=>!appState.bands.some(b=>b.id===r.band_id)))throw Error("Selection busy or invalid bands");
      stage(undefined);change(Object.fromEntries(rows.map(r=>[r.band_id,structuredClone(r.traces)])));fail("");
    },
    next:(bid,opt)=>{
      if(capture()||loading()||plan()||!appState.bands.some(b=>b.id===bid))throw Error("Finish selection preview first");
      select(bid);setCapture(opt);
    },
    preview:async()=>{
      if(loading()||capture())throw Error("Finish REW loading or watch first");
      stage(undefined);await preview();
      const p=plan();if(!p)throw Error(error()||"No import preview");
      return {assignments:describePlan(p),warnings:p.warnings};
    },
    apply:()=>{if(capture()||loading()||!plan())throw Error("Request a fresh preview");apply();if(error())throw Error(error())}
  });
  const range=(x:RewInfo)=>x.startFreq!=null&&x.endFreq!=null?Math.round(x.startFreq)+"–"+Math.round(x.endFreq)+" Hz":"";
  return <Modal overlayClass="pn-overlay" dialogClass="pn-dialog studio-review rew-dialog" titleId="rew-title" onEscape={()=>{if(!acquiring())capture()?back():close()}} onBackdrop={false}>
    <Show when={capture()} fallback={<>
    <div class="studio-line"><strong class="pn-title" id="rew-title">{L("Замеры из REW","REW measurements")}</strong>
      <Show when={!plan()}><div class="studio-actions">
        <button class="tb-btn" disabled={loading()} onClick={()=>setCapture({route:playback(),mode:"manual"})}>{L("Провести замер","Measure")}</button>
        <span>{list()?.version}</span>
        <label>127.0.0.1 <input aria-label={L("Порт","Port")} type="number" min="1024" max="65535"
          value={port()} disabled={loading()} onInput={e=>{setPort(e.currentTarget.valueAsNumber);setList(undefined)}}/></label>
        <button class="tb-btn" disabled={loading()||!Number.isInteger(port())||port()<1024||port()>65535} onClick={connect}>
          {L("Обновить список","Refresh list")}</button></div></Show>
    </div>
    <div class="studio-scroll">
      <Show when={!plan()} fallback={<>
        <p>{L("Проверьте привязку перед импортом. Фаза берётся из REW без вычитания времени пролёта. Задержки полос и фильтры сохранятся.",
          "Check timing before import. REW phase is used without removing flight time. Band delays and filters are retained.")}</p>
        <For each={plan()?.changes}>{row=><section class="rew-group">
          <div class="studio-line"><strong>{row.name}</strong>
            <span>{row.replace?L("Заменить основной","Replace primary"):L("Сохранить основной","Keep primary")} · {row.before??"—"} · {L("Убрать","Remove")} {row.removed}</span></div>
          <For each={row.traces}>{t=><div class="rew-item">
            <div><strong>{t.measurement.name}</strong> · {roleLabel(t.role)}
              {t.info.studioCapture&&" · "+(t.info.studioCapture.route==="hqp"?"HQPlayer":"REW")+" · "+t.info.studioCapture.channel}
              {t.distance_cm!=null&&` · ${t.distance_cm} cm`}{t.role==="support"&&` · ${Math.round(t.low??t.measurement.freq[0])}–${Math.round(t.high??t.measurement.freq.at(-1)!)} Hz`} · {t.measurement.freq.length} {L("точек","points")}
              <p>{L("Пик","Peak")} {time(t.info.timeOfIRPeakSeconds)} · {L("Сдвиг IR","IR shift")} {time(t.info.cumulativeIRShiftSeconds)}
                · {L("Начало IR","IR start")} {time(t.ir.startTime)} · {t.measurement.sample_rate??"—"} Hz</p></div>
            <span classList={{"studio-warning":unknownTiming(t)||!t.measurement.phase}}>
              {!t.measurement.phase?L("Без фазы","No phase"):unknownTiming(t)?L("Опора не подтверждена","Timing unverified"):reference(t)}</span>
          </div>}</For>
        </section>}</For>
        <For each={plan()?.warnings}>{w=><p class="studio-warning">{w}</p>}</For>
        <p>{L("Для совместного подбора фазы нужна общая опора всех основных замеров. Данные войдут в файл при сохранении проекта в формате Studio v4 или новее.",
          "Phase fitting needs a shared time reference across primary measurements. Saving the project embeds these traces in Studio v4 or newer.")}</p>
      </>}>
        <Show when={connection()}><p class="studio-warning">{connection()} · {L("Сохранённые замеры доступны без REW.","Saved traces are available offline.")}</p></Show>
        <div class="studio-actions rew-bands">
          <For each={appState.bands}>{b=><button class="tb-btn" disabled={loading()} classList={{active:b.id===id()}}
            aria-pressed={b.id===id()} onClick={()=>{select(b.id);fail("")}}>{b.name} · {choices(b.id).length}{draft()[b.id]?" *":""}</button>}</For>
        </div>
        <p>{L("Основной замер задаёт уровень и фазу. «Для PEQ» проверяет коррекцию по дополнительной АЧХ. «Хранить» оставляет замер вне расчёта.",
          "The primary supplies level and phase. Support traces inform PEQ by magnitude only. Stored traces are excluded from fitting.")}</p>
        <p>{L("Сейчас в полосе","Current input")} · <strong>{band()?.measurement?.name??"—"}</strong></p>
        <Show when={!loading()&&list()&&!list()!.measurements.length}><p>{L("Откройте замеры в REW и обновите список.","Open measurements in REW, then refresh.")}</p></Show>
        <fieldset disabled={loading()}>
        <For each={rows()}>{x=>{
          const choice=()=>chosen(x.uuid);
          const live=()=>list()?.measurements.some(y=>y.uuid===x.uuid);
          const edit=(key:"low"|"high"|"distance_cm",v:string)=>update(x.uuid,{[key]:v?Number(v):null});
          return <div class="rew-group">
            <div class="rew-item"><div title={x.uuid}>
              <strong>{x.title}</strong> {x.groupName??""} · {range(x)}
              <Show when={(samples.get(x.uuid)??saved(x.uuid))?.info.studioCapture}>{s=>
                <span> · {s().route==="direct"?"REW":"HQPlayer"} · {s().channel} · {s().reference} ({s().refChannel})</span>}</Show>
              <p>{saved(x.uuid)?L("В проекте","In project"):"REW"} · {L("Пик","Peak")} {time(x.timeOfIRPeakSeconds)} · {L("Сдвиг IR","IR shift")} {time(x.cumulativeIRShiftSeconds)}
                · {x.timingReference??saved(x.uuid)?.ir.timingReference??L("Опора неизвестна","Timing unknown")}</p>
            </div>
            <select aria-label={x.title} value={choice()?.role??""} onChange={e=>{
              const role=e.currentTarget.value as RewChoice["role"]|"";
              update(x.uuid,role?{role}:null);
            }}>
              <option value="">{saved(x.uuid)?L("Убрать","Remove"):L("Не брать","Skip")}</option>
              <For each={["primary","support","stored"]}>{r=><option value={r}>{roleLabel(r)}</option>}</For>
            </select></div>
            <Show when={choice()}><div class="studio-actions rew-params">
              <label>{L("Расстояние, см","Distance, cm")} <input type="number" min=".01" max="10000" step="any" placeholder="—" value={choice()?.distance_cm??""} onChange={e=>edit("distance_cm",e.currentTarget.value)}/></label>
              <Show when={choice()?.role==="support"}>
                <label>{L("От","From")} <input type="number" min=".01" step="any" placeholder="Hz" value={choice()?.low??""} onChange={e=>edit("low",e.currentTarget.value)}/></label>
                <label>{L("До","To")} <input type="number" min=".01" step="any" placeholder="Hz" value={choice()?.high??""} onChange={e=>edit("high",e.currentTarget.value)}/></label>
              </Show>
              <Show when={saved(x.uuid)&&live()}><label class="studio-check"><input type="checkbox" checked={!!choice()?.refresh} onChange={e=>update(x.uuid,{refresh:e.currentTarget.checked})}/>{L("Заново из REW","Reload from REW")}</label></Show>
            </div></Show>
          </div>;
        }}</For></fieldset>
      </Show>
    </div>
    <Show when={error()}><p class="studio-warning" role="alert">{error()}</p></Show>
    <div class="studio-foot">
      <button class="dlg-btn" onClick={close}>{L("Отмена","Cancel")}</button>
      <Show when={plan()} fallback={<button class="dlg-btn dlg-btn-primary" disabled={loading()||!Object.keys(draft()).length} onClick={preview}>
        {loading()?L("Чтение…","Reading…"):L("Проверить выбор","Review selection")}</button>}>
        <button class="dlg-btn" onClick={()=>{stage(undefined);fail("")}}>{L("Назад","Back")}</button>
        <button class="dlg-btn dlg-btn-primary" disabled={!!error()} onClick={apply}>{L("Применить к проекту","Apply to project")}</button>
      </Show>
    </div>
    </>}>{options=><RewCapture bandId={id()} options={options()} port={port()} setPort={setPort} select={select}
        choices={choices} add={addSample} back={back}/>}</Show>
  </Modal>
}
