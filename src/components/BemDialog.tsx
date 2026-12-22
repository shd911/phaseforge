import { createMemo,createSignal,For,Show } from "solid-js";
import { unwrap } from "solid-js/store";
import Modal from "./Modal";
import { L } from "../lib/i18n";
import { bemCurve,parseBem,type Bem } from "../lib/bem";
import { appState,applyBem,geometryStamp } from "../stores/bands";
import { openBem } from "../stores/studio";
import { showToast } from "../lib/toast";

export function Directivity(props:{model:Bem}) {
  const [angle,setAngle]=createSignal(props.model.angles_deg.includes(30)?30:props.model.angles_deg[0]);
  const [phase,showPhase]=createSignal(false);
  const curve=createMemo(()=>bemCurve(props.model,angle()));
  const chart=createMemo(()=>{
    const c=curve(),f=c.freq,y=phase()?c.phase:c.magnitude;
    const lo=Math.floor(y.reduce((a,v)=>Math.min(a,v),0)),hi=Math.max(lo+1,Math.ceil(y.reduce((a,v)=>Math.max(a,v),0)));
    const path:string[]=[];
    for(let i=0;i<f.length;i++){
      const x=60+655*Math.log(f[i]/f[0])/Math.log(f.at(-1)!/f[0]);
      const v=14+130*(hi-y[i])/(hi-lo);
      const move=!i||phase()&&Math.abs(y[i]-y[i-1])>180;
      path.push((move?"M":"L")+x.toFixed(2)+" "+v.toFixed(2));
    }
    return {path:path.join(" "),lo,hi};
  });
  return <div class="bem-plot">
    <div class="studio-actions">
      <label>{L("Угол","Angle")} <select value={angle()} onChange={e=>setAngle(Number(e.currentTarget.value))}>
        <For each={props.model.angles_deg}>{v=><option value={v} selected={angle()===v}>{v}°</option>}</For></select>
      </label>
      <button class="tb-btn" classList={{active:!phase()}} onClick={()=>showPhase(false)}>{L("Уровень","Level")} · dB</button>
      <button class="tb-btn" classList={{active:phase()}} onClick={()=>showPhase(true)}>{L("Фаза","Phase")} · °</button>
      <span>{props.model.frequencies_hz.length} × {props.model.angles_deg.length} · {L("частоты × углы","frequencies × angles")}</span>
    </div>
    <svg viewBox="0 0 742 175" role="img" aria-label={L("Расчёт BEM","BEM prediction")}>
      <path d="M60 14H715 M60 79H715 M60 144H715 M60 14V144 M715 14V144" stroke="var(--border)" fill="none"/>
      <g fill="var(--text-secondary)" font-size="12">
        <text x="52" y="18" text-anchor="end">{chart().hi}</text><text x="52" y="148" text-anchor="end">{chart().lo}</text>
        <text x="60" y="164">{curve().freq[0]} Hz</text><text x="715" y="164" text-anchor="end">{curve().freq.at(-1)} Hz</text>
      </g>
      <path d={chart().path} stroke="var(--accent)" stroke-width="2" fill="none"/>
    </svg>
  </div>;
}

export default function BemDialog(){
  const stamp=geometryStamp(),bands=()=>appState.bands;
  const [id,choose]=createSignal((bands().find(b=>b.bem)??bands()[0]).id);
  const band=()=>bands().find(b=>b.id===id())!;
  const [source,load]=createSignal<ReturnType<typeof parseBem>>();
  const [series,pick]=createSignal("");
  const [plane,orient]=createSignal<Bem["plane"]>(band().bem?.plane??"unknown");
  const [ref,normalize]=createSignal<Bem["reference"]>(band().bem?.reference??"unknown");
  const [busy,wait]=createSignal(false),[error,fail]=createSignal("");
  const [removing,remove]=createSignal(false);
  const close=()=>openBem(false);
  const selected=createMemo(()=>{
    try {
      const m=source()?source()!.model(series()):band().bem;
      return {model:m?unwrap(m):undefined,problem:""};
    } catch(e){return {model:undefined,problem:(e as Error).message}}
  });
  let input!:HTMLInputElement;
  function switchBand(key:string){
    choose(key);fail("");remove(false);
    if(!source()){orient(band().bem?.plane??"unknown");normalize(band().bem?.reference??"unknown")}
  }
  async function read(f:File){
    wait(true);fail("");remove(false);
    try {
      if(f.size>16*1024*1024)throw Error(L("CSV до 16 МБ.","CSV limit 16 MB."));
      const data=parseBem(await f.text(),f.name);
      pick(data.series[0]);load(data);orient("unknown");normalize("unknown");
    }catch(e){load(undefined);fail((e as Error).message)}
    finally {wait(false);input.value=""}
  }
  function apply(){
    const m=selected().model;
    if(!m)return;
    const ok=applyBem(id(),removing()?null:{...m,plane:plane(),reference:ref()},stamp);
    if(!ok){fail(L("Проект изменился. Откройте BEM заново.","Project changed. Reopen BEM."));return}
    close();showToast(L("Данные BEM обновлены. ⌘Z для отмены.","BEM updated. Undo to restore."),"info");
  }
  return <Modal overlayClass="pn-overlay" dialogClass="pn-dialog studio-review bem-dialog" titleId="bem-title" onEscape={close}>
    <div class="studio-line"><strong class="pn-title" id="bem-title">{L("Направленность · BEM","Directivity · BEM")}</strong>
      <input type="file" accept=".csv,text/csv" ref={input} hidden onChange={e=>{const f=e.currentTarget.files?.[0];if(f)void read(f)}}/>
      <button class="tb-btn bem-load" disabled={busy()} onClick={()=>input.click()}>{L("Загрузить CSV…","Load CSV…")}</button>
    </div>
    <div class="studio-scroll">
      <p>{L("Одна расчётная серия на полосу. Выберите столбцы уровня и фазы из одного расчёта. Эти данные не меняют замеры REW и подбор фильтров.",
        "One simulated series per band. Select level and phase from the same calculation. REW traces and filter fitting remain unchanged.")}</p>
      <div class="studio-actions">
        <label>{L("Полоса","Band")} <select disabled={busy()} value={id()} onChange={e=>switchBand(e.currentTarget.value)}>
          <For each={bands()}>{b=><option value={b.id} selected={id()===b.id}>{b.name}{b.bem?" · BEM":""}</option>}</For>
        </select></label>
        <Show when={source()}>{src=><label>{L("Серия","Series")} <select class="bem-series" disabled={busy()} value={series()} onChange={e=>pick(e.currentTarget.value)}>
          <For each={src().series}>{v=><option value={v}>{v}</option>}</For>
        </select></label>}</Show>
      </div>
      <Show when={band().bem}>{b=><p>{L("В проекте","Saved")} · {b().name} / {b().series}</p>}</Show>
      <Show when={selected().model} keyed fallback={<div class="bem-help">
        <strong>{L("Формат CSV","CSV format")}</strong>
        <code>Hz,angle_deg,P_dB,P_phase_deg,A_dB,A_phase_deg</code>
        <p>{L("Для одной серии можно использовать dB, phase_deg. Для каждого угла нужен один и тот же набор частот.","A single series may use dB, phase_deg. Every angle needs the same frequencies.")}</p>
      </div>}>{m=><>
        <div class="studio-line"><strong>{m.name} / {m.series}</strong><span>{m.angles_deg[0]}° … {m.angles_deg.at(-1)}°</span></div>
        <Directivity model={m}/>
        <div class="studio-actions">
          <label>{L("Плоскость","Plane")} <select value={plane()} onChange={e=>orient(e.currentTarget.value as Bem["plane"])}>
            <option value="unknown">{L("Не указана","Unknown")}</option><option value="horizontal">{L("Горизонтальная","Horizontal")}</option>
            <option value="vertical">{L("Вертикальная","Vertical")}</option><option value="axisymmetric">{L("Осесимметрия","Axisymmetric")}</option>
          </select></label>
          <label>{L("Нормировка","Reference")} <select value={ref()} onChange={e=>normalize(e.currentTarget.value as Bem["reference"])}>
            <option value="unknown">{L("Не указана","Unknown")}</option><option value="relative_axis">{L("Относительно оси","Relative to axis")}</option>
            <option value="absolute">{L("Абсолютная","Absolute")}</option>
          </select></label>
        </div>
        <p>{L("Укажите нормировку исходного файла. Значения остаются без пересчёта. Фаза относительно оси не содержит общего времени прихода.",
          "Identify the source normalization. Values stay unchanged. Axis-relative phase omits absolute arrival time.")}</p>
      </>}</Show>
      <Show when={error()||selected().problem}><p role="alert" class="studio-warning">{error()||selected().problem}</p></Show>
    </div>
    <div class="studio-foot">
      <button class="dlg-btn" onClick={close}>{L("Отмена","Cancel")}</button>
      <Show when={band().bem&&!source()}><button class="tb-btn" onClick={()=>remove(!removing())}>{removing()?L("Оставить","Keep"):L("Убрать BEM…","Remove BEM…")}</button></Show>
      <span>Studio v6</span>
      <button class="dlg-btn dlg-btn-primary" disabled={busy()||!selected().model||!!error()} onClick={apply}>
        {removing()?L("Удалить из полосы","Remove from band"):band().bem&&source()?L("Заменить BEM","Replace BEM"):L("Применить к проекту","Apply to project")}
      </button>
    </div>
  </Modal>;
}
