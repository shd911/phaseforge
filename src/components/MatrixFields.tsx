import {recommendations} from "../lib/driver-model";
import {appState} from "../stores/bands";
import {createMemo,For,Index,Show} from "solid-js";
import {L} from "../lib/i18n";
import {physicalReference,referenceInput,withSpeaker,type Draft,type Side} from "../lib/hqp";

function Slope(p:{value:number;set:(v:number)=>void}){
  return <select aria-label={L("Крутизна, дБ/окт","Slope, dB/oct")} onChange={e=>p.set(Number(e.currentTarget.value))}>
    <For each={[12,24,48]}>{n=><option value={n} selected={p.value===n}>{n}</option>}</For>
  </select>
}
export function DacOutputs(p:{hint?:string;value:number;change:(n:number)=>void}){
  return <div class="matrix-form"><div class="matrix-facts">
    <label>{L("Количество каналов ЦАП","Physical DAC outputs")} <input data-next-action={p.hint} type="number" required min="2" max="128" step="1"
      placeholder="2–128" value={p.value||""} onInput={e=>p.change(e.currentTarget.valueAsNumber||0)}
      onChange={e=>{const n=e.currentTarget.valueAsNumber||0;if(n!==p.value)p.change(n)}}/></label>
    <span>{L("Введите вручную. Число каналов в XML может отличаться.","Enter manually. The XML channel count may differ.")}</span>
  </div></div>
}

export default function MatrixFields(p:{hint?:(field:string)=>string|undefined;value:Draft;change:(d:Draft)=>void;namesOnly?:boolean;mapOnly?:boolean;confirmedSweep?:Side}){
  const d=()=>p.value,set=(v:Partial<Draft>)=>p.change({...d(),...v});
  function row(i:number,v:Partial<Draft["rows"][number]>){
    set({rows:d().rows.map((r,k)=>k===i?{...r,...v}:r)});
  }
  const ref=()=>physicalReference(d());
  const proposals=createMemo(()=>recommendations(appState.geometry,d()));
  const opposite=()=>d().side==="L"?"R":"L";
  return <div class="matrix-form">
    <Show when={!p.namesOnly}>
      <Show when={!p.mapOnly}>
        <div class="matrix-facts">
        <label>{L("Измеряем АС","Speaker")} <select value={d().side} onChange={e=>p.change(withSpeaker(d(),e.currentTarget.value as Side))}><option>L</option><option>R</option></select></label>
        <Show when={p.confirmedSweep} fallback={<details>
          <summary>{L("Расширенные настройки WAV","Advanced WAV settings")}</summary>
          <label>{L("Свип в WAV","Sweep in WAV")} <select value={d().sweep} onChange={e=>set({sweep:e.currentTarget.value as Side})}><option>L</option><option>R</option></select></label>
        </details>}><span>{L("Свип","Sweep")} {d().sweep} · {L("Опора","Reference")} {referenceInput(d())}</span></Show>
        <label>{L("Общий уровень, дБ","Common gain, dB")} <input data-next-action={p.hint?.("gain")} type="number" step=".1" min="-100" max="0" value={Number.isFinite(d().gain)?d().gain:""} onInput={e=>set({gain:e.currentTarget.valueAsNumber})}/></label>
        </div>
      </Show>
      <p>{L("Нумерация с 1. Для нескольких усилителей одной полосы введите выходы через пробел. Неиспользуемую сторону оставьте пустой.",
        "Number from 1. Separate outputs for the same band with spaces. Leave an unused side blank.")}</p>
    </Show>
    <div class="matrix-grid" classList={{namesOnly:p.namesOnly,mapOnly:p.mapOnly}}>
      <strong>{L("Полоса / динамик","Band / driver")}</strong>
      <Show when={!p.namesOnly}><strong>{L("ЦАП · L","DAC · L")}</strong><strong>{L("ЦАП · R","DAC · R")}</strong><Show when={!p.mapOnly}><strong>{L("ФВЧ, Гц","HP, Hz")}</strong><strong>{L("дБ/окт","dB/oct")}</strong></Show></Show>
      <Index each={d().rows}>{(r,i)=><>
        <input data-next-action={p.hint?.("name"+i)} aria-label={L("Динамик ","Driver ")+(i+1)} maxlength={80} value={r().label} onInput={e=>row(i,{label:e.currentTarget.value})}/>
        <Show when={!p.namesOnly}>
          <input data-next-action={p.hint?.("L"+i)} aria-label={"L "+(i+1)} value={r().left} onInput={e=>row(i,{left:e.currentTarget.value})}/>
          <input data-next-action={p.hint?.("R"+i)} aria-label={"R "+(i+1)} value={r().right} onInput={e=>row(i,{right:e.currentTarget.value})}/>
          <Show when={!p.mapOnly}>
          <input data-next-action={p.hint?.("hp"+i)} aria-label={"HP "+(i+1)} type="number" min="5" step="any" value={r().hp||""} onInput={e=>row(i,{hp:e.currentTarget.valueAsNumber||0})}/>
          <Slope value={r().slope} set={slope=>row(i,{slope})}/>
          </Show>
        </Show>
      </>}</Index>
    </div>
    <Show when={!p.namesOnly&&!p.mapOnly}>
      <div class="matrix-ref">
        <strong>{L("Акустическая опора","Acoustic reference")} · WAV {referenceInput(d())}</strong>
        <label>{L("Выход ЦАП","DAC out")} <input data-next-action={p.hint?.("reference")} type="number" min="1" max={d().outputs||128} value={d().reference||""} onInput={e=>set({reference:e.currentTarget.valueAsNumber||0})}/></label>
        <Show when={ref()} fallback={<>
          <label>{L("ФВЧ, Гц","HP, Hz")} <input data-next-action={p.hint?.("reference_hp")} type="number" min="5" step="any" value={d().reference_hp||""} onInput={e=>set({reference_hp:e.currentTarget.valueAsNumber||0})}/></label>
          <Slope value={d().reference_slope} set={reference_slope=>set({reference_slope})}/>
        </>}>{r=><span>{opposite()} · {r().label} · {r().hp?r().hp+" Hz":L("заполните ФВЧ в строке ","enter HP for ")+r().label} · {r().slope} {L("дБ/окт","dB/oct")}</span>}</Show>
      </div>
      <Show when={appState.geometry?.drivers.length}>
        <details class="matrix-advice" open={proposals().some(x=>x.value)}>
          <summary>{L("Защита по моделям","Driver protection")} · {d().side}</summary>
          <For each={proposals()}>{r=><div>
            <strong>{r.label}{r.ref?" + "+opposite()+" · "+L("опора","reference"):""}</strong> · {r.heads} {L("гол.","drivers")}
            <Show when={r.value} fallback={<small> · {r.error}</small>}>{v=><>
              <span> · {d().rows[r.i].hp?d().rows[r.i].hp+" / "+d().rows[r.i].slope:"—"} → {v().hp} Hz · {v().slope} dB/oct</span>
              <button type="button" class="tb-btn" disabled={v().hp===d().rows[r.i].hp&&v().slope===d().rows[r.i].slope}
                onClick={()=>row(r.i,v())}>{L("Подставить","Use")}</button>
            </>}</Show>
            <small>{r.reasons.join(" · ")}</small>
          </div>}</For>
          <small>{L("Основание — данные модели в геометрии. При одинаковом порядке выбран максимальный ФВЧ. Проверьте уровень, корпус, начало свипа и влияние защиты у раздела.","Based on model data in geometry. Highest cutoff at the same slope. Check level, enclosure, sweep start and crossover response.")}</small>
        </details>
      </Show>
      <p>{L("ФВЧ Linkwitz–Riley. Укажите допустимую защиту по данным каждой головки. Уровень в матрице не ограничивает мощность усилителя.",
        "Linkwitz–Riley high-pass. Verify protection for each driver. Matrix gain does not limit amplifier power.")}</p>
    </Show>
  </div>
}
