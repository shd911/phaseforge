import { createSignal, For, Index, Show } from "solid-js";
import { open } from "@tauri-apps/plugin-dialog";
import { invoke } from "@tauri-apps/api/core";
import { L } from "../lib/i18n";
import type { Measurement } from "../lib/types";
import type { BandState } from "../stores/bands";
import type { PeqAssessment, PeqPoint, PeqReference } from "../lib/peq-assessment";
import { NET_STRICT, NET_TOLERANT, RING_STRICT_X, RING_TOLERANT_X } from "../lib/peq-quality";

const fmt = (x: number | null, places=2) => x == null ? "—" : x.toFixed(places);
const signed = (x: number, places=2) => (x>0 ? "+" : "")+fmt(x, places);

export function FieldInput(p: {
  band: BandState; refs: PeqReference[]; busy: boolean;
  update: (refs: PeqReference[]) => void; fail: (msg:string) => void;
}) {
  const [loading,setLoading]=createSignal(false);
  const saved=()=>p.band.rew?.filter(x=>x.role==="support")??[];
  async function add(kind: PeqReference["kind"]) {
    setLoading(true);
    try {
      const file = await open({ multiple:false, filters:[{name:"REW / FRD",extensions:["txt","frd"]}] });
      if(!file) return;
      const m = await invoke<Measurement>("import_measurement", {path:file});
      const hp=p.band.target?.high_pass?.freq_hz ?? 20, lp=p.band.target?.low_pass?.freq_hz ?? 20000;
      const low = Math.ceil(Math.max(m.freq[0],hp,kind==="manufacturer" ? Math.sqrt(hp*lp) : 0));
      const high = Math.floor(Math.min(m.freq[m.freq.length-1],lp));
      const axes=p.refs.filter(r=>r.kind==="axis");
      p.update([...p.refs,{name:m.name,kind,low,high,freq:m.freq,magnitude:m.magnitude,
        distance_cm:kind==="manufacturer" ? undefined : axes.length===0 ? 30 : 100}]);
      p.fail("");
    } catch(e) { p.fail(String(e)); } finally { setLoading(false); }
  }
  const set=(i:number,x:Partial<PeqReference>)=>p.update(p.refs.map((r,j)=>i===j?{...r,...x}:r));
  return <details class="fit-field">
    <summary>{L("Поле замеров","Measurement field")} · {p.band.name} · +{p.refs.length+saved().length}</summary>
    <For each={saved()}>{t=><p>REW · {t.measurement.name} · {L("в проекте","saved in project")}</p>}</For>
    <p>{L("Основной замер задаёт фазу и уровень. Укажите реальные расстояния и рабочие границы дополнительных АЧХ. Паспорт в щите влияет только внутри заданного диапазона, максимум на 0,6 дБ. Дополнительные файлы из этого окна действуют только для сравнения. Замеры REW хранятся в проекте.",
      "The primary trace supplies phase and level. Check distances and trust ranges. Baffle data shifts the estimate by at most 0.6 dB in its range. Temporary references are preview only.")}</p>
    <fieldset disabled={p.busy||loading()}>
      <div class="studio-actions">
        <button class="tb-btn" disabled={p.refs.length+saved().length>=8} onClick={()=>add("axis")}>{L("+ На оси","+ On axis")}</button>
        <button class="tb-btn" disabled={p.refs.length+saved().length>=8||p.refs.some(r=>r.kind==="manufacturer")} onClick={()=>add("manufacturer")}>{L("+ АЧХ в щите","+ Baffle data")}</button>
        <span>REW / FRD · {L("до 8 файлов","up to 8 files")}</span>
      </div>
      <Index each={p.refs}>{(r,i)=><div class="studio-line">
        <span>{r().name}</span>
        <Show when={r().kind==="axis"} fallback={<b>{L("Щит","Baffle")}</b>}>
          <label><input type="number" min="0.1" value={r().distance_cm} onChange={e=>set(i,{distance_cm:e.currentTarget.valueAsNumber})}/> {L("см","cm")}</label>
        </Show>
        <label>{L("От","From")} <input type="number" min="1" value={r().low} onChange={e=>set(i,{low:e.currentTarget.valueAsNumber})}/> Hz</label>
        <label>{L("До","To")} <input type="number" min="1" value={r().high} onChange={e=>set(i,{high:e.currentTarget.valueAsNumber})}/> Hz</label>
        <button class="tb-btn" onClick={()=>p.update(p.refs.filter((_,j)=>j!==i))}>{L("Убрать","Remove")}</button>
      </div>}</Index>
    </fieldset>
  </details>
}
function pointVerdict(x:PeqPoint,phase:boolean){
  if(x.over_budget)return L("Хвост > ½ FIR","Tail > ½ FIR");
  if(x.net_ratio!==null && x.net_ratio>NET_TOLERANT || !phase&&x.ear_ratio>RING_TOLERANT_X)return L("Долгий звон","Long decay");
  if(x.net_ratio!==null && x.net_ratio>NET_STRICT || !phase&&x.ear_ratio>RING_STRICT_X)return L("Проверить звон","Review decay");
  if(x.fixed)return L("LT · сохранён","LT · fixed");
  if(x.measured_delta_db!=null && x.measured_delta_db<(x.penalty_db??0))return L("Нет поддержки","Unsupported");
  if((x.delta_rms_db??0)<=0)return L("Мешает","Adverse");
  if((x.delta_min_db??0)<=0)return L("Неустойчиво","Unstable");
  if(x.measured_delta_db!=null && x.measured_delta_db<(x.penalty_db??0))return L("Нет поддержки","Unsupported");
  if((x.delta_rms_db??0)<(x.penalty_db??0))return L("Малый вклад","Marginal");
  return L("Полезна","Useful");
}
export function PointTable(p:{points:PeqPoint[];phase:boolean}) {
  const field=()=>p.points.some(x=>x.measured_delta_db!=null);
  return <div class="fit-points">
    <table class="studio-results"><thead><tr>
      <th>Hz</th><th>dB</th><th>Q</th><th>{L("Вклад","Gain")} dB</th><th>min … max</th><Show when={field()}><th>{L("Замеры","Measured")}</th></Show>
      <th>{L("Порог","Cost")}</th><th>−60 / −100 ms</th><th>Δt₂₀ / Δt₃₀ ms</th><th>{L("Оценка","Verdict")}</th>
    </tr></thead><tbody>
      <For each={p.points}>{x=><tr>
        <td>{fmt(x.band.freq_hz,1)}</td><td>{signed(x.band.gain_db)}</td><td>{fmt(x.band.q)}</td>
        <td>{fmt(x.delta_rms_db,3)}</td><td>{x.fixed?"—":fmt(x.delta_min_db,3)+" … "+fmt(x.delta_max_db,3)}</td>
        <Show when={field()}><td>{fmt(x.measured_delta_db,3)}</td></Show><td>{fmt(x.penalty_db,3)}</td><td>{fmt(x.ms60)} / {fmt(x.ms100)}</td>
        <td>{x.decay?x.decay.withMs.map((v,i)=>signed(v-x.decay!.withoutMs[i])).join(" / "):p.phase?L("Край","Edge"):L("Нет фазы","No phase")}</td>
        <td classList={{"studio-warning": x.over_budget || (x.net_ratio??0)>NET_STRICT || (!p.phase&&x.ear_ratio>1) || (!x.fixed&&(x.delta_min_db??0)<=0)}}>{pointVerdict(x,p.phase)}</td>
      </tr>}</For>
    </tbody></table>
  </div>
}

export function AssessmentView(p:{value:PeqAssessment}){
  const a=()=>p.value;
  return <div class="fit-analysis">
    <p>{L("Вклад — рост взвешенной ошибки без точки. Диапазон показывает чувствительность к сглаживанию. Положительное Δt означает более долгое затухание с точкой. Лимит до −100 дБ",
      "Contribution is the weighted error increase on removal. Range reflects smoothing sensitivity. Positive Δt means slower decay. Limit to −100 dB")} {fmt(a().budget_ms,1)} ms.</p>
    <Show when={!a().phase_available}><p class="studio-warning">{L("Нет фазы. Доступна только проверка самого фильтра.","No phase. Filter-only decay check.")}</p></Show>
    <Show when={a().references.length}>
      <details class="fit-field"><summary>{L("Согласование замеров","Aligned traces")}</summary>
        <For each={a().references}>{r=><div class="studio-line"><span>{r.name} · {r.kind==="axis"?r.distance_cm+" cm":r.kind==="repeat"?L("Повтор","Repeat"):L("Щит","Baffle")}</span><span>{fmt(r.low,0)}–{fmt(r.high,0)} Hz · {signed(r.offset_db)} dB · {L("расхождение","deviation")} {fmt(r.disagreement_db)} dB</span></div>}</For>
        <table class="studio-results"><thead><tr><th>Hz</th><th>{L("Основной","Primary")} dB</th><th>{L("Оценка","Estimate")} dB</th><th>{L("Разброс","Spread")} dB</th></tr></thead>
          <tbody><For each={a().estimates}>{r=><tr><For each={r}>{v=><td>{fmt(v)}</td>}</For></tr>}</For></tbody>
        </table>
      </details>
    </Show>
    <For each={["selected","classic","current"] as const}>{k=>{
      const data=()=>a()[k];
      const label=k==="selected"?L("С оценкой","Assessed"):k==="classic"?L("Обычный подбор","Classic fit"):L("В проекте","Project");
      return <details class="fit-field" open={k==="selected"}>
        <summary>{label} · {data().points.length} · σ {fmt(data().sigma_db,3)} dB · RMS {fmt(data().rms_db,3)} dB · {a().passband.map(v=>fmt(v,0)).join("–")} Hz</summary>
        <PointTable points={data().points} phase={a().phase_available}/>
      </details>
    }}</For>
    <Show when={a().rejected.length}><details class="fit-field"><summary>{L("Отсеяно по звону","Rejected for decay")} · {a().rejected.length}</summary><PointTable points={a().rejected} phase={a().phase_available}/></details></Show>
  </div>
}
