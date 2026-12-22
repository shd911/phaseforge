import {createSignal,For,Show,onMount} from "solid-js";
import Modal from "./Modal";
import SetupGuide from "./SetupGuide";
import BemDialog from "./BemDialog";
import GeometryDialog from "./GeometryDialog";
import MatrixDialog from "./MatrixDialog";
import RewDialog from "./RewDialog";
import JointReview from "./JointReview";
import {AssessmentView,FieldInput} from "./PeqAssessment";
import type {PeqField} from "../lib/peq-assessment";
import {L} from "../lib/i18n";
import {appState,exportHybridPhase,type BandState} from "../stores/bands";
import {timingWarnings} from "../lib/rew";
import RoomDialog from "./RoomDialog";
import {roomOpen,matrixWizard,fitScope,openFit,phaseEdge,openPhase,showSetup,bemOpen,geometryOpen,rewBand} from "../stores/studio";
import {previewPeq,applyPeqPreview,computing, type FitCandidate} from "../stores/peq-optimize";
import {phasePreview,applyEdits,type Comparison} from "../lib/phase-preview";
import {showToast} from "../lib/toast";
import {isLinkwitz} from "../lib/linkwitz";
import type {PeqBand} from "../lib/types";

const db=(v:number)=>v.toFixed(2);
const short=(b:BandState)=>b.name.split("·").pop()!.trim();
function Trace(props:{old:number[];next:number[];left:number;right:number}){
  const paths=()=>{
    const min=Math.floor(Math.min(...props.old,...props.next)),max=Math.max(min+1,Math.ceil(Math.max(...props.old,...props.next)));
    const d=(a:number[])=>a.map((v,i)=>(i?"L":"M")+(50+724*i/(a.length-1)).toFixed(1)+" "+(113-98*(v-min)/(max-min)).toFixed(1)).join(" ");
    return {a:d(props.old),b:d(props.next),min,max};
  };
  return <div class="studio-trace">
    <svg viewBox="0 0 800 139" role="img" aria-label={L("До и после, дБ","Before and after, dB")}>
      <g stroke="#414653" fill="none"><path d="M50 15H774 M50 64H774 M50 113H774 M412 15V113"/></g>
      <g fill="#b9c1ce" font-size="12"><text x="5" y="19">{paths().max}</text><text x="5" y="116">{paths().min}</text>
        <text x="50" y="131">{Math.round(props.left)} Hz</text><text x="774" y="131" text-anchor="end">{Math.round(props.right)} Hz</text>
        <text x="412" y="131" text-anchor="middle">{Math.round(Math.sqrt(props.left*props.right))} Hz</text>
      </g>
      <path d={paths().a} fill="none" stroke="#e2e5eb" stroke-width="2" stroke-dasharray="5 3"/>
      <path d={paths().b} fill="none" stroke="#6abbff" stroke-width="2"/>
    </svg>
  </div>
}
function FitReview(props:{id?:string}){
  const bands=()=>appState.bands.filter(b=>b.measurement&&(!props.id||b.id===props.id));
  const [rows,setRows]=createSignal<FitCandidate[]>([]),[idx,pick]=createSignal(0),[failure,fail]=createSignal("");
  const [assessed,chooseMode]=createSignal(true);
  const [field,setField]=createSignal<PeqField>(new Map());
  const hasRefs=()=>assessed()&&bands().some(b=>field().get(b.id)?.length);
  const close=()=>openFit(null);
  const chosen=()=>rows()[idx()];
  const keep=(b:BandState)=>b.peqBands.filter(p=>!p.enabled||isLinkwitz(p)).length;
  const filters=(ps:PeqBand[])=>ps.filter(p=>p.enabled).map(p=>p.freq_hz.toFixed(1)+" Hz "+(p.gain_db>0?"+":"")+p.gain_db.toFixed(1)+" dB Q"+p.q.toFixed(2)).join("  ·  ");
  async function run(){
    try{
      fail("");pick(0);const result=await previewPeq(bands(),assessed()?field():undefined);setRows(result.rows);fail(result.errors.join(" · "));
    }catch(e){fail(String(e))}
  }
  return <Modal overlayClass="pn-overlay" dialogClass="pn-dialog studio-review" titleId="fit-title" onEscape={close}>
    <div id="fit-title" class="pn-title">{L("Подбор PEQ","Fit PEQ")} · {props.id?bands()[0]?.name:L("Все полосы с замерами","All measured bands")} · {exportHybridPhase()?L("Гибрид","Hybrid"):L("Обычный","Standard")}</div>
    <div class="studio-scroll">
    <Show when={!rows().length}>
     <div class="studio-actions">
        <button class="tb-btn" disabled={computing()} classList={{active:assessed()}} onClick={()=>chooseMode(true)}>{L("С оценкой точек","Assess each filter")}</button>
        <button class="tb-btn" disabled={computing()} classList={{active:!assessed()}} onClick={()=>chooseMode(false)}>{L("Обычный подбор","Classic fit")}</button>
     </div>
     <Show when={assessed()}><p>{L("Оцениваем вклад каждой точки и звон. В спорных участках учитываем разброс дополнительных АЧХ. По одной АЧХ отделить отражения от динамика нельзя.","Check each filter and its decay against the primary and supporting responses. A single response cannot isolate reflections.")}</p></Show>
     <p>{L("Ручные активные PK и полки могут быть заменены. Изменения вступят в силу после сравнения и подтверждения.","Active manual filters and shelves may be replaced. Review before applying.")}</p>
     <For each={bands()}>{b=><><div class="studio-line"><strong>{b.name}</strong><span>{L("К замене","Replace")} {b.peqBands.length-keep(b)} · {L("Сохранить выкл. и LT","Keep off and LT")} {keep(b)}</span></div>
       <Show when={assessed()}><FieldInput band={b} busy={computing()} refs={field().get(b.id)??[]} fail={fail}
         update={refs=>setField(prev=>new Map(prev).set(b.id,refs))}/></Show>
     </>}</For>
    </Show>
    <Show when={failure()}><p role="alert" class="studio-warning">{failure()}</p></Show>
    <Show when={chosen()}>{row=><>
      <div class="studio-actions"><For each={rows()}>{(r,i)=><button class="tb-btn" classList={{active:i()===idx()}} onClick={()=>pick(i())}>{r.name}</button>}</For></div>
      <div class="studio-line"><span>{L("Кривая PEQ · текущая / вариант","PEQ response · current / proposed")}</span>
      <span>{L("Активно","Active")} {row().old.filter(p=>p.enabled).length} → {row().bands.filter(p=>p.enabled).length} · {L("макс. ошибка подбора","max fit error")} {db(row().result.max_error_db)} dB</span></div>
      <Trace old={row().a} next={row().b} left={row().left} right={row().right}/>
      <Show when={row().assessment} keyed>{a=><AssessmentView value={a}/>}</Show>
      <Show when={!row().assessment}><p>{L("Пунктир — сейчас","Dashed — current")}</p><div class="studio-formula">{filters(row().old)||"—"}</div>
      <p>{L("Голубой — вариант","Blue — proposed")}</p><div class="studio-formula">{filters(row().bands)||"—"}</div></Show>
    </>}</Show>
    </div>
    <div class="studio-foot"><button class="dlg-btn" onClick={close}>{L("Отмена","Cancel")}</button>
      <Show when={rows().length} fallback={<button class="dlg-btn dlg-btn-primary" disabled={computing()||!bands().length} onClick={run}>{computing()?L("Расчёт…","Computing…"):L("Рассчитать вариант","Calculate")}</button>}>
        <button class="dlg-btn" onClick={()=>{setRows([]);pick(0);fail("")}}>{L("К настройкам","Back to setup")}</button>
        <Show when={!hasRefs()&&!failure()} fallback={<span>{L("Только сравнение","Preview only")}</span>}>
        <button class="dlg-btn dlg-btn-primary" onClick={()=>{if(applyPeqPreview(rows()))close();else fail(L("Настройки изменены. Повторите подбор.","Settings changed. Recalculate."))}}>{L("Применить · полос","Apply · bands")} {rows().length}</button></Show>
      </Show>
    </div>
  </Modal>
}

function PhaseReview(props:{id:string}){
  const [data,setData]=createSignal<Comparison>(),[err,setErr]=createSignal(""),[pick,setPick]=createSignal(0),[confirmed,confirm]=createSignal(false);
  const close=()=>openPhase(null),i=()=>appState.bands.findIndex(b=>b.id===props.id);
  const pair=()=>appState.bands.slice(i(),i()+2);
  onMount(()=>{phasePreview(props.id).then(setData).catch(e=>setErr(String(e)))});
  const selected=()=>data()?.items[pick()];
  const current=()=>data()!.items[0];
  const delay=(c:Comparison["items"][number])=>Math.round((c.edits[1].delay-c.edits[0].delay)*1e6);
  return <Modal overlayClass="pn-overlay" dialogClass="pn-dialog studio-review" titleId="phase-title" onEscape={close}>
    <div class="pn-title" id="phase-title">{L("Согласование фазы","Phase alignment")} · {pair().map(short).join(" + ")} · {data()?.hz.toFixed(0)??"…"} Hz</div>
    <div class="studio-scroll">
    <For each={timingWarnings(pair())}>{s=><div class="studio-warning">{s}</div>}</For>
    <Show when={err()}><p class="studio-warning" role="alert">{err()}</p></Show>
    <Show when={data()} fallback={!err()?<p>{L("Синтез WAV и сравнение вариантов…","Synthesizing WAV and comparing…")}</p>:null}>{d=><>
      <p>{L("Замеры × итоговые FIR с уровнями хоста. Светлый пунктир — исходная сумма пары, синий — выбранный вариант. Частоты вне замеров исключены.","Measurements × final FIR at host gains. Dashed — original pair, blue — selected pair. Outside measured range excluded.")}</p>
      <Trace old={current().report.curves} next={selected()!.report.curves} left={d().frequencies[0]} right={d().frequencies.at(-1)!}/>
      <table class="studio-results"><thead><tr><th>{L("Вариант","Variant")}</th><th>Δt µs</th><th>Δφ RMS °</th><th>{L("Потери","Loss")} dB</th><th>Σ dB</th><th>{L("ГВЗ","GD")} ms</th><th>{L("Фон до пика, дБ · Н / В / Σ","Pre-floor dB · L / H / Σ")}</th></tr></thead>
      <tbody><For each={d().items}>{(c,j)=><tr classList={{chosen:j()===pick()}} onClick={()=>setPick(j())}>
        <td><button class="tb-btn" aria-pressed={j()===pick()} onClick={()=>setPick(j())}>{c.label}{c.warning?" *":""}</button></td>
        <td>{delay(c)}</td><td>{c.report.rms.toFixed(1)}</td><td>{c.report.loss.toFixed(3)}</td><td>{db(c.report.sum)}</td><td>{c.report.gd.toFixed(3)}</td>
        <td>{c.report.pre.map(v=>v==null?"—":Math.round(v)).join(" / ")}</td></tr>}</For></tbody></table>
      <p>{L("Δt — верхняя минус нижняя. Потери относительно синфазной пары во всём перекрытии. Σ и ГВЗ на разделе. Фон до пика за пределами двух периодов, относительно своего пика. Это оценка по замерам, не порог слышимости.","Δt = upper minus lower. Loss vs in-phase over the overlap. Sum and GD at crossover. Pre-floor beyond two cycles relative to peak, not audibility.")}</p>
      <div class="studio-line"><strong>{selected()!.label}</strong><span>{selected()!.edits.map((e,j)=>short(pair()[j])+" "+(e.delay*1000).toFixed(3)+" ms").join(" · ")}</span></div>
      <p>{L("Рост потерь соседних стыков","Neighbour loss increase")} {selected()!.report.unknown?L("не все проверены","incomplete"):db(selected()!.report.neighbor)+" dB"} · {L("Варианты с фазой включают подбор задержки.","Phase variants include delay fitting.")}</p>
      <Show when={pick()>1}>
        <p>{L("Дополнительный выигрыш за счёт фазы относительно задержки","Incremental gain over delay alone")} {(d().items[1].report.loss-selected()!.report.loss).toFixed(3)} dB</p>
      </Show>
      <Show when={selected()?.warning||d().limit||d().items.slice(1).every(c=>c.warning)}>
        <div class="studio-warning">{d().limit?L("Достигнута граница поиска. Перепроверьте задержки.","Delay search reached its bound. Check delays."):selected()?.warning||L("Существенного выигрыша без оговорок нет. Оставьте исходный.","No clear improvement. Keep the original.")}</div>
      </Show>
      <Show when={d().errors.length}><p class="studio-warning">{d().errors.join(" · ")}</p></Show>
      <Show when={d().removed}>
        <div class="studio-warning">{L("Из замеров вычтено время пролёта. При раздельном выравнивании по пику физическая задержка между динамиками могла потеряться.","Flight times were removed. Independent peak alignment may erase relative acoustic timing.")}</div>
      </Show>
      <label class="studio-check"><input type="checkbox" checked={confirmed()} onChange={e=>confirm(e.currentTarget.checked)}/>{L("Я проверил общую временную опору и относительные уровни двух замеров. ","I verified a common time reference and relative levels. ")}</label>
      <p>{L("При добавлении фазового FIR проект сохраняется в формате Studio v3 или новее. Для отката используйте ⌘Z.","FIR phase edits save as Studio v3 or later. Undo with ⌘Z.")}</p>
    </>}</Show>
    </div>
    <div class="studio-foot"><button class="dlg-btn" onClick={close}>{L("Оставить исходный","Keep current")}</button>
    <button class="dlg-btn dlg-btn-primary" disabled={!confirmed()||!pick()||!!data()?.limit} onClick={()=>{
      if(selected()&&applyEdits(selected()!.edits,data()!.key)){close();showToast(L("Согласование применено · ⌘Z для отмены","Alignment applied · ⌘Z to undo"),"info")}
      else setErr(L("Данные изменены. Повторите расчёт.","Data changed. Recalculate."));
    }}>{L("Применить вариант","Apply variant")}</button></div>
  </Modal>
}
export default function StudioDialogs(){
  return <>
    <Show when={showSetup()&&!matrixWizard()&&!geometryOpen()&&!rewBand()&&!fitScope()&&!roomOpen()&&!bemOpen()}><SetupGuide/></Show>
    <Show when={matrixWizard()}><MatrixDialog/></Show>
    <Show when={roomOpen()}><RoomDialog/></Show>
    <Show when={bemOpen()}><BemDialog/></Show>
    <Show when={geometryOpen()}><GeometryDialog/></Show><Show when={rewBand()} keyed>{id=><RewDialog bandId={id}/>}</Show><Show when={fitScope()} keyed>{v=>v.joint?<JointReview/>:<FitReview id={v.id}/>}</Show>
    <Show when={phaseEdge()} keyed>{v=><PhaseReview id={v}/>}</Show></>;
}
