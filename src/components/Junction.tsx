import {Show,For} from "solid-js";
import {appState, setPhaseTrims, type BandState} from "../stores/bands";
import {edge, setEdge,openPhase} from "../stores/studio";
import {historyGroup} from "../stores/history";
import {BandFilterBlock,NestedCrossoversToggle} from "./ControlPanel";
import {edgeKey} from "../lib/phase-preview";
import {L} from "../lib/i18n";

export function junction(){
  const k=appState.bands.findIndex(b=>b.id===edge());
  const a=appState.bands[k],b=appState.bands[k+1];
  return a&&b?{a,b}:null;
}
export const driver=(b:BandState)=>b.name.split("·").at(-1)!.trim();
export function Junction(){
  return <Show when={junction()}>{pair=>{
    const a=()=>pair().a,b=()=>pair().b,key=()=>edgeKey(a(),b());
    const diff=()=>Math.round(1e6*(b().alignmentDelay-a().alignmentDelay));
    const linked=()=>a().linkedToNext&&a().target.low_pass&&b().target.high_pass;
    const moved=()=>[a(),b()].some(v=>v.phaseTrims?.some(t=>t.edge===key() &&
      Math.abs(t.hz-Math.sqrt((a().target.low_pass?.freq_hz??0)*(b().target.high_pass?.freq_hz??0)))>0.5));
    const edited=()=>[a(),b()].some(v=>v.phaseTrims?.some(t=>t.edge===key()));
    return <div class="studio-junction">
      <div class="studio-line"><strong>{L("Раздел","Crossover")}</strong><button class="tb-btn" onClick={()=>setEdge(null)}>{L("Вся сумма","Full sum")} ×</button></div>
      <div class="studio-pair">{driver(a())} + {driver(b())}</div>
      <div class="studio-line"><span>Δt · {driver(b())} − {driver(a())}</span><strong>{diff()>0?"+":""}{diff()} µs</strong></div>
      <div class="studio-xo" data-studio-edge={a().id}>
        <BandFilterBlock bandId={a().id} side="lp" title={linked()?L("Раздел","Crossover"):undefined} mergedNextBandId={linked()?b().id:undefined}/>
        <Show when={!linked()}><BandFilterBlock bandId={b().id} side="hp"/></Show>
      </div>
      <button class="tb-btn primary" disabled={!a().target.low_pass||!b().target.high_pass} onClick={()=>openPhase(a().id)}>{L("Сравнить согласование фазы…","Compare phase alignment…")}</button>
      <Show when={edited()}>
        <Show when={moved()}>
          <div class="studio-warning">{L("Раздел сдвинут. Коррекция осталась на прежней частоте. Пересчитайте или снимите её.","Crossover moved. Recalculate or remove the phase correction at the previous frequency.")}</div>
        </Show>
        <For each={[a(),b()]}>{v=><For each={v.phaseTrims?.filter(t=>t.edge===key())}>{t=>
          <div class="studio-line"><span>φ FIR · {driver(v)}</span><span>{t.hz.toFixed(0)} Hz · {t.offset.toFixed(1)}°</span></div>
        }</For>}</For>
        <button class="tb-btn" onClick={()=>historyGroup("Remove phase trim",()=>{
          for(const v of [a(),b()]) if(v.phaseTrims?.some(t=>t.edge===key()))setPhaseTrims(v.id,v.phaseTrims.filter(t=>t.edge!==key()));
        })}>{L("Снять фазовую коррекцию стыка","Remove crossover phase trim")}</button>
      </Show>
      <div class="studio-extra"><NestedCrossoversToggle showWarning/></div>
    </div>;
  }}</Show>;
}
