import {createSignal,For,Show,Index,onCleanup,batch} from "solid-js";
import {invoke} from "@tauri-apps/api/core";
import {L} from "../lib/i18n";
import {readRoutingXml,assignRoute,fillRoutes,mappedBand,XML_LIMIT,type ImportPlan} from "../lib/hqp-import";
import type {WaveRate} from "../lib/setup-draft";
import type {Draft} from "../lib/hqp";

type Source={name:string;xml:string};
const number=(n:number)=>n.toLocaleString(L("ru-RU","en-US"),{useGrouping:false,maximumFractionDigits:4}).replace("-","−");

export default function HqpImport(props:{draft:Draft;apply:(d:Draft)=>void;wave?:WaveRate;setWave?:(v:WaveRate)=>void;template?:Source;onSource?:(copy:Source)=>void;onUndo?:()=>void;review?:(pending:boolean)=>void}){
  let disposed=false,picker!:HTMLInputElement;
  onCleanup(()=>{disposed=true;props.review?.(false)});
  const [file,setFile]=createSignal<{plan:ImportPlan;name:string;position:number}>();
  const [busy,wait]=createSignal(false),[error,fail]=createSignal("");
  let previousWave:WaveRate|undefined;
  const [before,remember]=createSignal<Draft["rows"]>();
  // Only explicit file/profile selection writes to the working form. Editing the
  // physical output count cannot re-run matching or change a manual correction.
  function choose(plan:ImportPlan,name:string,position:number){
    const p=plan.profiles[position],d=props.draft;
    if(!before()){remember(d.rows);previousWave=props.wave}
    const base={...d,rows:d.rows.map((r,i)=>({...r,left:before()![i].left,right:before()![i].right}))};
    batch(()=>{
      setFile({plan,name,position});fail("");
      props.apply(fillRoutes(base,p));
      if(previousWave&&props.wave?.rateSource!=="manual")
        props.setWave?.(p.rate?{rate:p.rate,rateSource:"xml"}:previousWave);
    });
  }
  function undo(){
    const d=props.draft;
    props.apply({...d,rows:d.rows.map((r,i)=>({...r,left:before()![i].left,right:before()![i].right}))});
    if(previousWave&&props.wave?.rateSource!=="manual")props.setWave?.(previousWave);
    props.onUndo?.();previousWave=undefined;setFile(undefined);remember(undefined);fail("");
  }
  async function load(f?:File){
    if(busy())return;
    fail("");wait(true);props.review?.(true);
    try{
      if(f&&(!/\.xml$/i.test(f.name)||f.size>XML_LIMIT))throw Error(L("Нужен XML до 8 МБ.","Select an XML file up to 8 MB."));
      const t=f?{name:f.name,xml:await f.text()}:props.template??await invoke<Source|null>("hqp_template_load");
      if(disposed)return;
      if(!t)throw Error(L("Шаблон ещё не сохранён. Выберите XML.","No saved template. Choose an XML file."));
      choose(readRoutingXml(t.xml),t.name,0);props.onSource?.(t);
    }catch(e){if(!disposed)fail(e instanceof Error?e.message:String(e))}
    finally{wait(false);if(!disposed)props.review?.(false)}
  }
  return <div class="matrix-form hqp-import">
    <div class="studio-actions">
      <input type="file" hidden accept=".xml" ref={picker} onChange={e=>{const f=e.currentTarget.files?.[0];e.currentTarget.value="";if(f)void load(f)}}/>
      <button type="button" class="tb-btn" disabled={busy()} onClick={()=>picker.click()}>{L("Каналы из XML HQPlayer…","Import HQPlayer routing…")}</button>
      <button type="button" class="tb-btn" disabled={busy()} onClick={()=>void load()}>{props.template?L("Из выбранного XML","Use selected XML"):L("Из шаблона Studio","Use Studio template")}</button>
      <Show when={file()}>{s=><span class="route-file">{s().name} · {L("Каналов в XML","XML channels")} {s().plan.outputs}</span>}</Show>
    </div>
    <Show when={file()}>{s=><div class="route-review">
      <div class="studio-line">
        <label>{L("Матрица","Matrix")}
          <select disabled={busy()} aria-label={L("Профиль из XML","XML profile")} onChange={e=>choose(s().plan,s().name,Number(e.currentTarget.value))}>
            <For each={s().plan.profiles}>{(p,i)=><option selected={s().position===i()} value={i()}>{p.main?L("Основная","Main"):L("Пресет ","Preset ")+i()} · {p.name}</option>}</For>
          </select>
        </label>
        <button type="button" class="tb-btn" disabled={busy()} onClick={undo}>{L("Отменить импорт","Undo import")}</button>
      </div>
      <Show when={s().plan.profiles[s().position]} keyed>{p=>{
        const direct=p.groups.flatMap(g=>g.lines.filter(l=>!l.process.trim()).map(l=>l.out));
        const unmatched=()=>p.groups.filter(g=>g.lines[0].process.trim()&&mappedBand(props.draft,g)<0);
        return <>
          <Show when={p.rateIssue}><p class="studio-warning">{p.rateIssue}</p></Show>
          <Show when={p.rate&&p.rate!==props.wave?.rate&&props.wave}>
            <div class="studio-line">
              <span class="studio-warning">{L("В XML","XML")} · {p.rate} {L("Гц","Hz")}</span>
              <Show when={props.setWave}><button class="tb-btn" type="button" disabled={busy()}
                onClick={()=>props.setWave?.({rate:p.rate!,rateSource:"xml"})}>{L("Взять частоту из XML","Use XML rate")}</button></Show>
            </div>
          </Show>
          <Show when={p.different.length}><p class="studio-warning">{L("Одноимённые матрицы различаются на выходах ","Same-name matrices differ on outputs ")+p.different.join(", ")}</p></Show>
          <Show when={p.disabled||p.reason} fallback={<>
            <Show when={direct.length}><p class="studio-warning">{L("Без обработки в XML","Unprocessed in XML")} · {direct.join(", ")}. {L("Проверьте сигнал в плеере.","Check the player output.")}</p></Show>
            <Show when={unmatched().length} fallback={<p>{L("Каналы указаны в таблице полос. Сверьте L/R.","Check L/R assignments in the band table.")}</p>}>
              <p>{L("Выберите полосу для нераспознанных выходов.","Choose a band for unmatched outputs.")}</p>
              <For each={unmatched()}>{g=><label class="route-pick">
                {g.lines[0].stem||L("Обработка","Processing")} · {g.lines.map(l=>l.side+" → "+l.out).join(" / ")}
                <select aria-label={L("Назначение ЦАП ","Assign DAC ")+g.lines.map(l=>l.out).join(", ")}
                  onChange={e=>{const k=Number(e.currentTarget.value);if(k>=0)props.apply(assignRoute(props.draft,g,k))}}>
                  <option value="-1">{L("Пропустить","Skip")}</option>
                  <Index each={props.draft.rows}>{(r,k)=><option value={k}>{k+1} · {r().label}</option>}</Index>
                </select>
              </label>}</For>
            </Show>
          </>}>
            <p class="studio-warning">{p.reason||L("Матрица выключена. Назначения не импортированы.","Matrix disabled. No assignments imported.")}</p>
          </Show>
          <details><summary>{L("Подробности XML","XML details")}</summary>
            <table class="route-grid" aria-label={L("Маршруты из XML","XML routes")}>
              <colgroup><col style={{width:"24%"}}/><col/><col style={{width:"16%"}}/><col style={{width:"19%"}}/></colgroup>
              <thead><tr><th>{L("Вход → ЦАП","Input → DAC")}</th><th>{L("Фильтр в XML","XML filter")}</th>
                <th>{L("Уровень, дБ","Gain, dB")}</th><th>{L("Задержка, мс","Delay, ms")}</th></tr></thead>
              <tbody><For each={p.groups}>{g=>{
                const a=g.lines[0],sameGain=g.lines.every(l=>l.gain===a.gain);
                return <tr>
                  <td>{g.lines.map(l=>l.side+" → "+l.out).join(" / ")}</td>
                  <td title={a.file||undefined}>{a.file?a.stem:a.process?L("Другая обработка","Other processing"):L("Без обработки","No processing")}<small>{a.folder}</small></td>
                  <td>{sameGain?number(a.gain):g.lines.map(l=>number(l.gain)).join(" / ")}</td>
                  <td>{a.delayMs===undefined?"—":number(a.delayMs)}</td>
                </tr>
              }}</For></tbody>
            </table>
            <Show when={p.skipped.length}><p>{L("Пропущены отключённые, с уровнем ≤ −120 дБ или вне L/R","Skipped muted, ≤ −120 dB or non-stereo")} · {p.skipped.join(", ")}</p></Show>
            <p>{L("Уровни, задержки и FIR показаны для справки. Плеер остаётся без изменений.","Gain, delay and FIR are for reference only. The player remains unchanged.")}</p>
          </details>
        </>
      }}</Show>
    </div>}</Show>
    <Show when={error()}><p role="alert" class="studio-warning">{error()}</p></Show>
  </div>
}
