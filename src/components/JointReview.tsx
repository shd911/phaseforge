import {createSignal, For, Show} from "solid-js";
import {timingWarnings} from "../lib/rew";
import {GeometrySummary} from "./GeometryDialog";
import Modal from "./Modal";
import {FieldInput, PointTable} from "./PeqAssessment";
import {L} from "../lib/i18n";
import {jointPreview,type JointPreview} from "../lib/joint-preview";
import type {PeqField} from "../lib/peq-assessment";
import {appState} from "../stores/bands";
import {openFit} from "../stores/studio";
import {editStamp} from "../lib/phase-preview";
import {showToast} from "../lib/toast";
import {computing,applyJointPreview} from "../stores/peq-optimize";

const n=(v:number)=>v.toFixed(3);
const pair=(a:number,b:number)=>a.toFixed(5)+" → "+b.toFixed(5);
export default function JointReview(){
  const [field,setField]=createSignal<PeqField>(new Map());
  const [error,fail]=createSignal(""),[data,setData]=createSignal<JointPreview>();
  const close=()=>openFit(null);
  let stamp="";
  const canApply=(d:JointPreview)=>!!d.current&&!d.temporary.some(xs=>xs.length);
  function apply(){
    const d=data();
    if(!d||!canApply(d)||!applyJointPreview(stamp,d.selected.bands,d.temporary)){
      fail(L("Настройки изменились. Повторите подбор.","Settings changed. Recalculate."));
      return;
    }
    close();
    showToast(L("PEQ, задержки и фаза применены. Можно отменить одним шагом.","Applied PEQ, delays and phase. Undo restores all bands."),"info");
  }
  async function run(){
    fail("");stamp=editStamp();
    try{setData(await jointPreview([...appState.bands],field()))}catch(e){fail(String(e))}
  }
  return <Modal overlayClass="pn-overlay" dialogClass="pn-dialog studio-review" titleId="joint-title" onEscape={close}>
    <div id="joint-title" class="pn-title">{L("PEQ + фаза · ±20 мкс","PEQ + phase · ±20 µs")}</div>
    <div class="studio-scroll">
      <p>{L("Проверьте общую временную опору замеров. Раздельное вычитание времени пролёта может изменить взаимную фазу.",
        "Verify the timing reference. Removing flight time independently can change relative phase.")}</p>
      <Show when={appState.geometry}>{g=><details class="geo-joint">
        <summary>{L("Геометрия АС · межцентровые расстояния","Speaker geometry · centre spacing")}</summary>
        <p>{g().drivers.map((d,i)=>"№"+(i+1)+" "+appState.bands.find(b=>b.id===d.band_id)?.name).join(" · ")}</p>
        <GeometrySummary geometry={g()}/>
        <p>{L("Разность путей приведена для проверки. В фазу замера она повторно не добавляется.",
          "Path differences are for review only. They are not added again to the measured phase.")}</p>
      </details>}</Show>
      <Show when={!data()}><For each={timingWarnings(appState.bands)}>{s=><p class="studio-warning">{s}</p>}</For></Show>
      <Show when={error()}><p role="alert" class="studio-warning">{error()}</p></Show>
      <Show when={data()} keyed fallback={<>
        <p>{L("Подберём PEQ, задержки и фазу FIR для всех полос с допуском ±20 мкс на каждом разделе. Для всех соседних полос нужна измеренная фаза по обе стороны раздела. Дополнительные АЧХ необязательны.",
          "Fit PEQ, delays and FIR phase across all bands with ±20 µs relative timing uncertainty per crossover. Adjacent bands require measured phase across each crossover. Extra traces are optional.")}</p>
        <For each={appState.bands}>{b=><FieldInput band={b} busy={computing()} refs={field().get(b.id)??[]} fail={fail}
          update={v=>setField(prev=>new Map(prev).set(b.id,v))}/>}</For>
      </>}>{d=>{
        const a=d.current??d.nominal,b=d.selected,t=d.timing,before=d.current?.timing??t.nominal;
        return <>
          <div class="studio-line"><strong>{L("Разброс суммы","Sum deviation")} · σ {n(a.sigma)} → {n(b.sigma)} dB</strong>
            <span>{L("Вариантов","Plans")} {d.tested+t.tested} · FIR {d.firCount} · {L("отсев по хвосту","tail vetoes")} {d.tailRejected+t.tailRejected}</span></div>
          <Show when={!d.current}><p class="studio-warning">{L("Исходные FIR недоступны. Слева подбор без допуска. Только сравнение.","Original FIRs unavailable. Nominal fit shown on the left. Preview only.")}</p></Show>
          <Show when={d.temporary.some(xs=>xs.length)}><p class="studio-warning">{L("Файлы из окна подбора действуют только для сравнения. Замеры из REW остаются в проекте.","Extra files supplied here are for preview only. REW traces remain in the project.")}</p></Show>
          <p><strong>{d.current?L("Проект → предложение. ","Project → proposal. "):""}</strong>{L("Потери сложения в дБ. Чем меньше, тем лучше. Максимумы учитывают весь интервал ±20 мкс.",
            "Cancellation in dB, lower is better. Maxima cover the full ±20 µs interval.")}</p>
          <table class="studio-results"><thead><tr><th>Hz</th><th>{L("Центр без ошибки","Nominal centre")}</th>
            <th>{L("Центр ±20 мкс","Centre ±20 µs")}</th><th>{L("Макс. ±⅙ окт. и ±20 мкс","Max ±⅙ oct. and ±20 µs")}</th>
            <th>Δφ °</th><th>{L("Вес","Weight")}</th></tr></thead>
            <tbody><For each={b.joints}>{(j,i)=>{
              const o=a.joints[i()],u=before.joints[i()],v=t.selected.joints[i()];
              return <tr><td>{j.hz.toFixed(1)}</td><td>{pair(o.center,j.center)}</td><td>{pair(u.center,v.center)}</td>
                <td><strong>{pair(u.worst,v.worst)}</strong></td><td>{o.delta.toFixed(2)} → {j.delta.toFixed(2)}</td><td>{j.trust.toFixed(2)}</td></tr>
            }}</For></tbody>
          </table>
          <details class="fit-field"><summary>{L("Где максимум потерь и что будет при ±20 мкс на каждый замер","Peak locations and ±20 µs per measurement")}</summary>
            <p>{L("Положительная ошибка означает, что верхняя полоса запаздывает. При независимой ошибке каждого замера до ±20 мкс разница доходит до ±40 мкс. Это дополнительная проверка.",
              "Positive means the higher band is late. Independent ±20 µs errors per measurement can add up to ±40 µs relative error. This is an additional check.")}</p>
            <table class="studio-results"><thead><tr><th>Hz</th><th>{L("Новый пик, Гц / мкс","New peak, Hz / µs")}</th><th>{L("Перекрытие без ошибки","Nominal overlap")}</th><th>{L("Макс. ±⅙ окт. и ±40 мкс","Max ±⅙ oct. and ±40 µs")}</th></tr></thead>
              <tbody><For each={t.selected.joints}>{(v,i)=><tr><td>{v.hz.toFixed(1)}</td><td>{v.atHz.toFixed(1)} / {v.atUs.toFixed(2)}</td>
                <td>{pair(a.joints[i()].loss,b.joints[i()].loss)}</td><td>{pair(before.independent[i()].worst,t.selected.independent[i()].worst)}</td>
              </tr>}</For></tbody>
            </table>
          </details>
          <details class="fit-field"><summary>{L("Влияние допуска ±20 мкс на подбор","Effect of the ±20 µs tolerance")}</summary>
            <p>{L("Максимальные потери в зоне раздела при ±20 мкс для двух вариантов подбора. Слева подбор без учёта ошибки, справа устойчивый.",
              "Maximum losses with ±20 µs relative error for the nominal fit (left) and robust fit (right).")}</p>
            <For each={t.selected.joints}>{(v,i)=><p>{v.hz.toFixed(1)} Hz · {pair(t.nominal.joints[i()].worst,v.worst)} dB</p>}</For>
          </details>
          <p>{L("Вес отражает согласие АЧХ при разных сглаживаниях и стабильность фазы. Для дополнительных замеров учитывается расхождение. Это не вероятность.",
            "Weight reflects response stability across smoothing scales, local phase variation and agreement with additional traces. It is not a probability.")}</p>
          <table class="studio-results"><thead><tr><th>{L("Полоса","Band")}</th><th>PEQ</th><th>σ dB</th><th>Δt ms</th><th>{L("До пика −60, мс","Pre −60, ms")}</th><th>{L("Фон, дБ","Floor, dB")}</th></tr></thead>
            <tbody><For each={b.bands}>{(v,i)=>{
              const o=a.bands[i()];
              return <tr><td>{v.name}</td><td>{o.audit.points.length} → {v.audit.points.length}</td><td>{n(o.audit.sigma_db)} → {n(v.audit.sigma_db)}</td>
                <td>{n(1000*o.delay)} → {n(1000*v.delay)}</td><td>{n(o.fir.pre_ms)} → {n(v.fir.pre_ms)}</td>
                <td>{o.fir.floor_db.toFixed(1)} → {v.fir.floor_db.toFixed(1)}</td></tr>
            }}</For></tbody>
          </table>
          <For each={b.bands}>{(v,i)=><details class="fit-field">
            <summary>{v.name} · PEQ {a.bands[i()].audit.points.length} → {v.audit.points.length} · φ FIR {a.bands[i()].trims.length} → {v.trims.length}</summary>
            <For each={v.trims}>{t=><p>{t.hz.toFixed(1)} Hz · {t.offset.toFixed(2)}° · {t.slope.toFixed(2)}°/{L("окт.","oct.")}</p>}</For>
            <strong>{L("Совместный подбор","Joint fit")}</strong><PointTable points={v.audit.points} phase={true}/>
            <strong>{d.current?L("В проекте","In project"):L("Без допуска","Nominal")}</strong>
            <For each={a.bands[i()].trims}>{t=><p>{t.hz.toFixed(1)} Hz · {t.offset.toFixed(2)}° · {t.slope.toFixed(2)}°/{L("окт.","oct.")}</p>}</For>
            <PointTable points={a.bands[i()].audit.points} phase={true}/>
          </details>}</For>
          <Show when={d.limits.length}><p class="studio-warning">{L("Достигнут предел задержки","Delay limit reached")} · {d.limits.join(", ")} Hz</p></Show>
          <Show when={d.issues.length}><p class="studio-warning">{d.issues.join(" · ")}</p></Show>
        </>
      }}</Show>
    </div>
    <div class="studio-foot"><button class="dlg-btn" onClick={close}>{L("Закрыть без изменений","Close without changes")}</button>
      <Show when={!data()} fallback={<>
        <button class="dlg-btn" onClick={()=>{fail("");setData(undefined)}}>{L("К настройкам","Back to setup")}</button>
        <Show when={data()&&canApply(data()!)}><button class="dlg-btn dlg-btn-primary" disabled={computing()||!!error()} onClick={apply}>
          {L("Применить ко всем полосам","Apply to all bands")}</button></Show>
      </>}>
        <button class="dlg-btn dlg-btn-primary" disabled={computing()} onClick={run}>{computing()?L("Расчёт…","Computing…"):L("Рассчитать","Calculate")}</button>
      </Show>
    </div>
  </Modal>
}
