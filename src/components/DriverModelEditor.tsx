import {createSignal,For,Show} from "solid-js";
import {modelKey,modelTitle} from "../lib/driver-model";
import type {DriverModel} from "../lib/geometry";
import {L} from "../lib/i18n";

export default function DriverModelEditor(p:{index:number;model?:DriverModel;diameter:string;custom?:boolean;
  catalog:DriverModel[];save:(model?:DriverModel)=>void;cancel:()=>void}){
  const [maker,setMaker]=createSignal(p.model?.maker??"");
  const [model,setModel]=createSignal(p.model?.model??"");
  const [variant,setVariant]=createSignal(p.model?.variant??"");
  const [dia,setDia]=createSignal(String(p.model?.diameter_mm??(p.model?"":p.diameter)));
  const [hp,setHp]=createSignal(String(p.model?.protection?.hp??""));
  const [slope,setSlope]=createSignal(p.model?.protection?.slope??24);
  const [source,setSource]=createSignal(p.model?.protection?.source??"");
  const [error,fail]=createSignal("");
  const key=()=>modelKey({maker:maker(),model:model(),variant:variant()});
  let last=key();
  function lookup(){
    if(key()===last)return;
    last=key();
    const match=p.catalog.find(x=>modelKey(x)===key());
    setDia(String(match?.diameter_mm??(!p.model&&!match?p.diameter:"")));
    setHp(String(match?.protection?.hp??""));setSlope(match?.protection?.slope??24);
    setSource(match?.protection?.source??"");fail("");
  }
  function save(){
    const diameter_mm=dia().trim()?Number(dia().replace(",",".")):undefined;
    const hz=Number(hp().replace(",","."));
    if(!maker().trim()||!model().trim()||diameter_mm!=null&&!(diameter_mm>0&&diameter_mm<=100000))
      return fail(L("Укажите производителя, модель и проверьте Ø.","Enter a manufacturer, model and valid diameter."));
    if((hp().trim()||source().trim())&&(!(hz>=5&&hz<=40000)||!source().trim()))
      return fail(L("Для рекомендации укажите частоту и основание.","Provide both cutoff and source for a recommendation."));
    p.save({maker:maker().trim(),model:model().trim(),...(variant().trim()?{variant:variant().trim()}:{}),diameter_mm,
      ...(hz?{protection:{hp:hz,slope:slope(),source:source().trim()}}:{})});
  }
  return <div class="driver-card">
    <Show when={p.catalog.length}>
      <label>{L("Из проекта","From this project")}
        <select value={key()} onChange={e=>{
          const u=p.catalog.find(x=>modelKey(x)===e.currentTarget.value);
          setMaker(u?.maker??"");setModel(u?.model??"");setVariant(u?.variant??"");lookup();
        }}>
          <option value="">{L("Новая модель…","New model…")}</option>
          <For each={p.catalog}>{m=><option value={modelKey(m)} selected={key()===modelKey(m)}>{modelTitle(m)}</option>}</For>
        </select>
      </label>
    </Show>
    <div class="driver-grid">
      <label>{L("Производитель","Manufacturer")}<input maxLength={120} value={maker()} onInput={e=>{setMaker(e.currentTarget.value);lookup()}}/></label>
      <label>{L("Модель / артикул","Model / part number")}<input maxLength={120} value={model()} onInput={e=>{setModel(e.currentTarget.value);lookup()}}/></label>
      <label>{L("Исполнение","Variant")}<input maxLength={120} placeholder="—" value={variant()} onInput={e=>{setVariant(e.currentTarget.value);lookup()}}/></label>
      <label>{L("Наружный Ø, мм","Outer Ø, mm")}<input inputmode="decimal" value={dia()} onInput={e=>setDia(e.currentTarget.value)}/></label>
    </div>
    <small>{L("Общий Ø для L и R. У ВЧ измеряйте фланец вместе с волноводом. Индивидуальные обмеры остаются.","Shared across both sides. Measure the tweeter flange including the waveguide. Individual measurements are kept.")}</small>
    <details open={!!p.model?.protection}>
      <summary>{L("Рекомендация ФВЧ для замера","Measurement protection guidance")}</summary>
      <small>{L("По желанию. Введите проверенный режим именно для замера. Учитывайте оформление, уровень и начало свипа. Условия паспортного теста и рабочий раздел могут отличаться.","Optional. Enter a verified measurement setting for the enclosure, level and sweep start. Test conditions and crossover may differ.")}</small>
      <div class="driver-grid">
        <label>{L("ФВЧ LR, Гц","LR HP, Hz")}<input inputmode="decimal" value={hp()} onInput={e=>setHp(e.currentTarget.value)}/></label>
        <label>{L("дБ/окт","dB/oct")}<select value={slope()} onChange={e=>setSlope(Number(e.currentTarget.value))}>{[12,24,48].map(x=><option selected={x===slope()}>{x}</option>)}</select></label>
        <label style={{"grid-column":"1 / -1"}}>{L("Источник и условия","Source and conditions")}<input maxLength={240} value={source()} onInput={e=>setSource(e.currentTarget.value)}/></label>
      </div>
    </details>
    <Show when={error()}><span class="studio-warning">{error()}</span></Show>
    <div class="studio-actions">
      <button class="tb-btn" type="button" onClick={save}>{L("Сохранить модель","Save model")}</button>
      <button class="tb-btn" type="button" onClick={p.cancel}>{L("Отмена","Cancel")}</button>
      <Show when={p.model}><button class="tb-btn" type="button" onClick={()=>p.save()}>{L("Отвязать модель","Unlink model")}</button></Show>
    </div>
  </div>
}
