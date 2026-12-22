import {bindEditor} from "../lib/editor-snapshot";
import {publicMessage} from "../lib/studio-events";
import { batch, createMemo, createSignal, For, Index, Show } from "solid-js";
import { createStore, reconcile } from "solid-js/store";
import DriverModelEditor from "./DriverModelEditor";
import {modelKey,modelTitle,assignModel} from "../lib/driver-model";
import type {DriverModel} from "../lib/geometry";
import {readFace} from "../lib/face-photo";
import PhotoEditor,{type Placement} from "./FacePhoto";
import Modal from "./Modal";
import { L } from "../lib/i18n";
import { appState, applyGeometry, geometryStamp } from "../stores/bands";
import { afterSetupAction, openGeometry } from "../stores/studio";
import { showToast } from "../lib/toast";
import {
  cabinetReady, facePoint, framed, heightMetres, modernGeometry, shiftOrigin, type Datum, type SpeakerSide, emptyGeometry, geometryReport, maxDrivers, placeAt, validateGeometry,
  type Direction, type Geometry, type Driver,
} from "../lib/geometry";

const field = (x?: number) => x == null ? "" : String(x);
const parse = (s:string) => {
  const t=s.trim().replace(",",".");
  return !t ? undefined : /^[-+]?(?:\d+\.?\d*|\.\d+)$/.test(t) ? Number(t) : NaN;
};
const fmt = (v:number) => Number(v.toFixed(2)).toString();
const row = (band:string,d?:Driver):Placement => ({
  unit:d?.unit,custom:d?.diameter_custom,
  band, x:field(d?.x_mm), y:field(d?.y_mm), z:field(d?.z_mm), diameter:field(d?.diameter_mm),
});

function Face(props:{geometry:Geometry}) {
  const view = createMemo(()=>{
    const g=props.geometry;
    const fixed=framed(g)&&g.width_mm&&g.height_mm;
    const points=g.drivers.map(d=>({...facePoint(g,d),r:(d.diameter_mm??0)/2}));
    const loX=fixed?0:Math.min(0,...points.map(d=>d.x_mm-d.r));
    const loY=fixed?0:Math.min(0,...points.map(d=>d.y_mm-d.r));
    const w=fixed?g.width_mm!:Math.max(1,...points.map(d=>d.x_mm+d.r),0)-loX;
    const h=fixed?g.height_mm!:Math.max(1,...points.map(d=>d.y_mm+d.r),0)-loY;
    const scale=Math.min(194/w,278/h);
    return {w:w*scale,h:h*scale,scale,x:(248-w*scale)/2,y:(328-h*scale)/2,loX,loY,fixed};
  });
  const full=()=>view().fixed;
  const xy=(p:Driver)=>{const q=facePoint(props.geometry,p),v=view();
    return 'translate('+((q.x_mm-v.loX)*v.scale)+' '+((q.y_mm-v.loY)*v.scale)+')'};
  return <aside class="geo-face">
    <strong>{L("Вид спереди","Front view")}</strong>
    <svg viewBox="0 0 248 328" role="img" aria-label={L("Щит и центры динамиков","Baffle and driver centres")}>
      <g transform={`translate(${view().x} ${view().y})`}>
        <Show when={full()}>
          <rect width={view().w} height={view().h} fill="var(--bg-surface)" stroke="var(--text-muted)"/>
        </Show>
        <Show when={props.geometry.datum?.row!==undefined?props.geometry.drivers[props.geometry.datum!.row!]:undefined} keyed>{p=>{

          return <g transform={xy(p)} stroke="var(--accent)" opacity=".6">
            <path d="M-250 0H250 M0 -340V340" stroke-dasharray="3 5" />
            <circle r="13" fill="none"/>
          </g>;
        }}</Show>
        <For each={props.geometry.drivers}>{(d,i)=>{
          const color=()=>appState.bands.find(b=>b.id===d.band_id)?.color??"var(--accent)";
          return <g transform={xy(d)}>
            <Show when={d.diameter_mm}>{dia=><circle r={dia()*view().scale/2} stroke={color()} fill={color()} fill-opacity=".15"/>}</Show>
            <circle r="9" fill="var(--bg-input)" stroke={color()}/>
            <text y="4" fill="var(--text-primary)" text-anchor="middle" font-size="11">{i()+1}</text>
          </g>;
        }}</For>
      </g>
    </svg>
    <span>{full()?props.geometry.width_mm+" × "+props.geometry.height_mm+" mm":L("Положение центров · без контура щита","Centres only · no baffle outline")}</span>
  </aside>;
}

export function GeometrySummary(props:{geometry:Geometry}){
  const r=createMemo(()=>geometryReport(props.geometry));
  const hasMic=()=>!!props.geometry.mic;
  return <div class="geo-summary">
    <Show when={props.geometry.datum?.floor_mm}>
      <p>{L("Высота над полом","Height above floor")} · {props.geometry.drivers.map((d,i)=>"№"+(i+1)+" "+fmt(1000*heightMetres(props.geometry,d)!)+L(" мм"," mm")).join(" · ")}
        <Show when={props.geometry.mic}>{m=>L(" · Капсюль "," · Capsule ")+fmt(1000*heightMetres(props.geometry,m())!)+L(" мм"," mm")}</Show>
      </p>
    </Show>
    <Show when={r().pairs.length}>
      <table class="studio-results"><thead><tr>
        <th>{L("Центры","Centres")}</th><th>XY · mm</th><th>XYZ · mm</th>
        <Show when={hasMic()}><th>Δr · mm</th><th>Δt · µs</th></Show>
      </tr></thead><tbody>
        <For each={r().pairs}>{p=><tr>
          <td>№{p.from} → №{p.to}</td><td>{fmt(p.planar_mm)}</td><td>{fmt(p.spatial_mm)}</td>
          <Show when={hasMic()}><td>{fmt(p.path_delta_mm!)}</td><td>{fmt(p.path_delta_us!)}</td></Show>
        </tr>}</For>
      </tbody></table>
    </Show>
    <Show when={r().paths_mm}>{paths=><p>
      {L("До микрофона","Mic distances")} · {paths().map((v,i)=>"№"+(i+1)+" "+fmt(v)+" mm").join(" · ")}
      <br/>{L("Δt > 0 означает, что от второго центра путь длиннее. Расчёт при 343 м/с.","Positive Δt means a longer path from the second centre. Calculated at 343 m/s.")}
    </p>}</Show>
    <Show when={r().over_edge.length}><p class="studio-warning">{L("Выход за край щита","Outside baffle")} · {r().over_edge.join(", ")}</p></Show>
    <Show when={r().pairs.some(p=>p.projected_overlap)}><p class="studio-warning">{L("Перекрытие на виде спереди","Overlap in front view")} · {r().pairs.filter(p=>p.projected_overlap).map(p=>p.from+"–"+p.to).join(", ")}</p></Show>
  </div>;
}

export default function GeometryDialog() {
  const saved=appState.geometry, stamp=geometryStamp();
  const values=(g?:Geometry)=>({
    width:field(g?.width_mm),height:field(g?.height_mm),depth:field(g?.depth_mm),
    wall:!!g?.in_wall,floor:field(g?.datum?.floor_mm),
    datum:g?.datum?{...g.datum}:undefined as Datum|undefined,
    mx:field(g?.mic?.x_mm),my:field(g?.mic?.y_mm),mz:field(g?.mic?.z_mm),
    drivers:(g?.drivers??[]).map(d=>row(d.band_id,d)),
  });
  const [draft,set]=createStore(values(saved));
  const [reference,attach]=createSignal(saved?.reference_jpeg);
  const [uploading,upload]=createSignal(false);
  const [editing,edit]=createSignal<number>();
  let imageFile!:HTMLInputElement;
  const [photo,setPhoto]=createSignal(saved?.photo);
  const [side,setSide]=createSignal<SpeakerSide>(saved?.side??appState.hqp?.side??"R");
  const [other,keepOther]=createSignal<Geometry|undefined>(saved?.other);
  const [sideChosen,markSide]=createSignal(!!saved?.side);
  const [tweeter,chooseTweeter]=createSignal(appState.bands.find(b=>/^(вч|hf|tweeter)$/i.test(b.name.trim()))?.id??appState.bands.at(-1)?.id??"");
  const isZero=(i:number)=>draft.datum?.row===i;
  const relative=()=>!!draft.datum;
  const unit=()=>L("мм","mm");
  const [editingPhoto,editPhoto]=createSignal(false);
  const validSize=(v:number|undefined)=>v!=null&&v>=.000001&&v<=100000;
  const canMark=()=>[parse(draft.width),parse(draft.height)].every(validSize);
  // Unsaved placeholders such as zero depth must not prevent in-wall mounting.
  // Keep the raw inputs in the draft for switching back to a cabinet.
  const cabinetSize=(input:string)=>{
    const v=parse(input);
    return draft.wall&&!validSize(v)?undefined:v;
  };
  const [pair,pick]=createSignal(1);
  const [spacing,space]=createSignal("");
  const [direction,point]=createSignal<Direction>("up");
  const [problem,fail]=createSignal("");
  bindEditor("geometry",()=>({side:side(),units:"mm",fields:draft,reference:!!reference(),calibrated:!!photo(),
    editing_photo:editingPhoto(),editing_row:editing()??null,tweeter_band:tweeter(),busy:uploading(),issue:publicMessage(problem())}));
  const close=()=>{if(uploading())return;if(editing()!=null)edit(undefined);else openGeometry(false)};
  async function loadPhoto(file?:File){
    if(!file||uploading())return;
    upload(true);fail("");
    try{attach(await readFace(file))}catch(e){fail(String(e))}finally{upload(false)}
  }
  const catalog=createMemo(()=>{
    const models=new Map<string,DriverModel>();
    for(const d of [...(other()?.drivers??[]),...draft.drivers])if(d.unit)models.set(modelKey(d.unit),d.unit);
    return [...models.values()];
  });
  function bind(i:number,u?:DriverModel){
    const key=modelKey(u);
    const update=(d:Placement,j:number)=>{
      if(j!==i&&(!key||modelKey(d.unit)!==key))return d;
      const assigned=assignModel({band_id:d.band,x_mm:0,y_mm:0,z_mm:0,unit:d.unit,diameter_mm:parse(d.diameter),diameter_custom:d.custom},u);
      return {...d,unit:u,diameter:field(assigned.diameter_mm),custom:assigned.diameter_custom};
    };
    batch(()=>{
      set("drivers",rows=>rows.map(update));
      const g=other();
      if(g&&u)keepOther({...g,drivers:g.drivers.map(d=>modelKey(d.unit)===key?assignModel(d,u):d)});
      edit(undefined);fail("");
    });
  }
  function size(i:number,text:string){
    const d=draft.drivers[i],u=d.unit;
    if(!u||d.custom){set("drivers",i,"diameter",text);return}
    const diameter_mm=parse(text),key=modelKey(u);
    const shared={...u,diameter_mm};
    batch(()=>{
      set("drivers",rows=>rows.map(r=>modelKey(r.unit)===key?{...r,unit:shared,diameter:r.custom?r.diameter:text}:r));
      const g=other();
      if(g)keepOther({...g,drivers:g.drivers.map(r=>modelKey(r.unit)===key?assignModel(r,shared):r)});
    });
  }
  const check=createMemo(()=>{
    const g:Geometry={
      ...(reference()?{reference_jpeg:reference()}:{}),
      ...(photo()?{photo:photo()}:{}),
      ...(draft.wall?{in_wall:true}:{}),
      ...(draft.datum?{datum:{...draft.datum,floor_mm:parse(draft.floor)}}:{}),
      ...(draft.wall||draft.datum||sideChosen()||other()?{side:side()}:{}),
      width_mm:cabinetSize(draft.width),height_mm:cabinetSize(draft.height),depth_mm:cabinetSize(draft.depth),
      mic:[draft.mx,draft.my,draft.mz].some(s=>s.trim())?{
        x_mm:parse(draft.mx)??NaN,y_mm:parse(draft.my)??NaN,z_mm:parse(draft.mz)??NaN,
      }:undefined,
      drivers:draft.drivers.map(d=>({
        ...(d.unit?{unit:{...d.unit},...(d.custom?{diameter_custom:true}:{})}:{}),
        band_id:d.band,x_mm:parse(d.x)??NaN,y_mm:parse(d.y)??NaN,
        z_mm:parse(d.z)??0,diameter_mm:parse(d.diameter),
      })),
    };
    if(photo()&&!canMark())return {error:L("Для разметки фото нужны ширина и высота щита.","Photo calibration needs width and height."),data:null};
    if(emptyGeometry(g))return {error:"",data:null};
    try {
      validateGeometry(g,appState.bands.map(b=>b.id));
      return {error:"",data:g};
    } catch(e) {return {error:(e as Error).message,data:null}}
  });
  // Switch only after validating this side. Keep the opposite mic and
  // driver positions independent. Neither action writes to the live project.
  function restore(g?:Geometry){
    set(reconcile(values(g)));attach(g?.reference_jpeg);setPhoto(g?.photo);space("");fail("");pick(1);
  }
  function changeSide(next:SpeakerSide){
    if(next===side()||uploading()||editing()!=null)return;
    const current=check().data,previous=other();
    if(check().error||spacing()){fail(check().error||L("Завершите ввод расстояния.","Finish entering the spacing."));return}
    batch(()=>{
      keepOther(current?{...current,side:side()}:undefined);
      markSide(true);setSide(next);
      restore(previous??(draft.wall?{in_wall:true,drivers:[]}:undefined));
    });
  }
  function addOrigin(){
    if(!tweeter()||draft.drivers.length||!draft.wall||photo()||draft.mz)return;
    batch(()=>{
      set("drivers",[{...row(tweeter()),x:"0",y:"0",z:"0"}]);
      set("datum",{row:0});fail("");
    });
  }
  function origin(index:number){
    const current=check().data;
    if(!current||spacing())return;
    try{
      const next=shiftOrigin(current,index);
      validateGeometry(next,appState.bands.map(b=>b.id));
      batch(()=>restore(next));
    }catch(e){fail((e as Error).message)}
  }
  // Keep the last valid front view while a new row is incomplete.
  const sketch=createMemo<Geometry|null>(prev=>check().error?prev:check().data,null);
  const currentSpacing=()=>{
    const i=pair(),a=draft.drivers[i-1],b=draft.drivers[i];
    if(!a||!b)return "";
    const value=Math.hypot((parse(a.x)??NaN)-(parse(b.x)??NaN),(parse(a.y)??NaN)-(parse(b.y)??NaN));
    return Number.isFinite(value)?fmt(value)+" mm":"";
  };
  function add() {
    const band=appState.bands.find(b=>!draft.drivers.some(d=>d.band===b.id))??appState.bands[0];
    if(!band)return;
    set("drivers",rows=>[...rows,row(band.id)]);
    pick(Math.max(1,draft.drivers.length-1));
    space("");fail("");
  }
  function remove(i:number) {
    const ref=draft.datum?.row;
    if(ref===i&&draft.drivers.length>1)return;
    if(ref!==undefined&&i<=ref)set("datum","row",i===ref?undefined:ref-1);
    set("drivers",rows=>rows.filter((_,j)=>i!==j));
    pick(Math.max(1,Math.min(pair(),draft.drivers.length-1)));
    space("");fail("");
  }
  function place(){
    const k=pair(),a=draft.drivers[k-1];
    if(isZero(k))return;
    try{
      const p=placeAt({x_mm:parse(a.x)??NaN,y_mm:parse(a.y)??NaN},parse(spacing())??NaN,direction());
      if(!draft.wall&&!draft.datum&&(p.x_mm<0||p.y_mm<0||p.x_mm>(parse(draft.width)??100000)||p.y_mm>(parse(draft.height)??100000)))
        throw Error(L("Центр выходит за щит. Проверьте направление и размер.","Centre outside baffle. Check direction and size."));
      set("drivers",k,{x:field(p.x_mm),y:field(p.y_mm)});
      space("");fail("");
    }catch(e){fail((e as Error).message)}
  }
  function apply(){
    const v=check();
    if (v.error || (!v.data&&!saved))return;
    const active=v.data?{...v.data,...(other()?{other:other()}:{} )}:other()??null;
    const snapshot=active?JSON.parse(JSON.stringify(active)) as Geometry:null;
    if(!applyGeometry(snapshot,stamp)){
      fail(L("Проект изменился. Откройте геометрию заново.","Project changed. Reopen geometry."));
      return;
    }
    if(v.data&&cabinetReady(v.data)){
      const complete=v.data.mic&&appState.bands.every(b=>v.data!.drivers.some(d=>d.band_id===b.id));
      afterSetupAction(4,complete?5:4);afterSetupAction(3,complete?5:4);
    }
    close();
    showToast(L("Геометрия обновлена. ⌘Z для отмены.","Geometry updated. Undo to restore."),"info");
  }
  const box=(key:"width"|"height"|"depth"|"mx"|"my"|"mz",label:string)=>
    <label>{label}, {unit()}<input inputmode="decimal" aria-label={label} placeholder="—" value={draft[key]}
      onInput={e=>{set(key,e.currentTarget.value);fail("")}}/></label>;
  return <Modal overlayClass="pn-overlay" dialogClass="pn-dialog studio-review geo-dialog" titleId="geo-title" onEscape={close} onBackdrop={false}>
    <div class="studio-line">
      <strong class="pn-title" id="geo-title">{L("Геометрия АС","Speaker geometry")}</strong>
      <span>{L("Все размеры в мм","All dimensions in mm")}</span>
    </div>
    <div class="studio-scroll geo-layout">
      <div class="geo-edit">
        <div class="geo-mode">
          <label class="studio-check"><input type="checkbox" checked={draft.wall}
            onChange={e=>{set("wall",e.currentTarget.checked);fail("")}}/>{L("АС встроена в стену","In-wall speaker")}</label>
          <div class="geo-sides" role="group" aria-label={L("Сторона АС","Speaker side")}>
            <For each={["L","R"] as const}>{s=><button type="button" class="tb-btn" aria-pressed={side()===s}
              disabled={uploading()||editing()!=null} onClick={()=>changeSide(s)}>{s==="R"?L("R · Правая","R · Right"):L("L · Левая","L · Left")}</button>}</For>
          </div>
        </div>
        <div class="studio-actions geo-photo">
          <input type="file" hidden accept="image/jpeg,image/png" ref={imageFile} onChange={e=>{void loadPhoto(e.currentTarget.files?.[0]);e.currentTarget.value=""}}/>
          <button type="button" class="tb-btn" disabled={uploading()} onClick={()=>imageFile.click()}>{reference()?L("Заменить фото…","Replace photo…"):L("Добавить фото…","Add photo…")}</button>
          <small>{side()} · {L("Для ориентира, без расчёта размеров","Reference only, no scaling")}</small>
          <Show when={reference()}><button type="button" class="tb-btn" onClick={()=>attach(undefined)}>{L("Убрать фото","Remove photo")}</button></Show>
        </div>
        <Show when={reference()}>{jpeg=><details class="geo-reference" open>
          <summary>{L("Фото АС","Speaker photo")} · {side()}</summary>
          <img src={"data:image/jpeg;base64,"+jpeg()} alt={L("Ориентир для обмеров","Survey reference")}/>
        </details>}</Show>
        <Show when={!draft.wall||(photo()&&!canMark())}>
          <div class="geo-dims">
            {box("width",L("Ширина","Width"))}{box("height",L("Высота","Height"))}{box("depth",L("Глубина","Depth"))}
          </div>
          <Show when={!relative()}><div class="studio-actions geo-photo">
            <button class="tb-btn" disabled={editing()!=null||!canMark()} onClick={()=>editPhoto(true)}>
              {photo()?L("Открыть разметку фото","Open photo layout"):L("Центры по фото…","Locate centres from photo…")}</button>
            <Show when={photo()} fallback={<span>{canMark()?L("По желанию","Optional"):L("Укажите ширину и высоту","Enter width and height")}</span>}>
              <button class="tb-btn" onClick={()=>setPhoto(undefined)}>{L("Убрать фото, оставить центры","Remove photo, keep centres")}</button>
            </Show>
          </div></Show>
        </Show>
        <Show when={draft.wall&&!draft.drivers.length}>
          <div class="geo-start">
            <label>{L("Ноль координат","Origin")} <select aria-label={L("Полоса ВЧ","Tweeter band")} onChange={e=>chooseTweeter(e.currentTarget.value)}>
              <For each={appState.bands}>{b=><option value={b.id} selected={b.id===tweeter()}>{b.name}</option>}</For>
            </select></label>
            <button class="tb-btn" disabled={!tweeter()||!!photo()||!!draft.mz} onClick={addOrigin}>{L("Задать центр ВЧ (0, 0, 0)","Set tweeter centre (0, 0, 0)")}</button>
          </div>
        </Show>
        <Show when={draft.drivers.length}>
          <div class="geo-start">
            <label>{L("Ноль координат","Origin")}
              <select aria-label={L("Ноль координат","Origin")} disabled={editing()!=null||!!check().error||!!spacing()}
                onChange={e=>{const el=e.currentTarget;origin(Number(el.value));el.value=String(draft.datum?.row??-1)}}>
                <Show when={draft.datum?.row===undefined}><option value="-1" disabled selected>{relative()?L("Укажите ВЧ","Select tweeter"):L("Край щита","Baffle corner")}</option></Show>
                <Index each={draft.drivers}>{(d,i)=><option value={i} selected={isZero(i)}>№{i+1} · {appState.bands.find(b=>b.id===d().band)?.name}</option>}</Index>
              </select>
            </label>
            <Show when={relative()}>
              <label>{L("От центра ВЧ до пола, мм","Tweeter to floor, mm")}
                <input aria-label={L("От центра ВЧ до пола, мм","Tweeter to floor, mm")} class="geo-floor" inputmode="decimal" value={draft.floor} placeholder="—"
                  onInput={e=>{set("floor",e.currentTarget.value);fail("")}}/></label>
            </Show>
          </div>
        </Show>
        <Show when={!draft.wall&&draft.datum&&!draft.datum.corner_mm}>
          <p>{L("Края щита не привязаны к ВЧ. Показаны только центры.","Baffle edges are not located relative to the tweeter. Showing centres only.")}</p>
        </Show>
        <Show when={!draft.wall||draft.drivers.length||!!photo()||!!draft.mz}>
        <div class="studio-line"><strong>{L("Динамики","Drivers")}</strong>
          <button class="tb-btn geo-add" disabled={draft.drivers.length>=maxDrivers||editing()!=null} onClick={add}>{L("+ Динамик","+ Driver")}</button>
        </div>
        <p>{relative()?L("От ВЧ · X вправо, Y вниз, Z к слушателю. Левее и выше вводите со знаком минус.","From tweeter · X right, Y down, Z towards listener. Negative left and up."):L("X от левого края, Y от верхнего. Z от плоскости щита к слушателю, по умолчанию 0. Ø по внешней кромке.","X from left, Y from top. Z from baffle toward listener, default 0. Ø is the outer diameter.")}</p>
        <Show when={draft.drivers.length}>
          <div class="geo-row geo-keys"><span>№</span><span>{L("Полоса","Band")}</span>
            <span>X, {unit()}</span><span>Y, {unit()}</span><span>Z, {unit()}</span><span>Ø, {unit()}</span></div>
          <Index each={draft.drivers}>{(d,i)=><div class="geo-row">
            <strong title={isZero(i)?L("Ноль координат","Origin"):undefined} style={{color:appState.bands.find(b=>b.id===d().band)?.color}}>{i+1}</strong>
            <select aria-label={L("Полоса","Band")+" "+(i+1)} value={d().band} onChange={e=>set("drivers",i,"band",e.currentTarget.value)}>
              <For each={appState.bands}>{b=><option value={b.id} selected={b.id===d().band}>{b.name}</option>}</For>
            </select>
            <For each={["x","y","z","diameter"] as const}>{k=>
              <input title={isZero(i)&&k!=="diameter"?L("Ноль координат","Origin"):undefined} readOnly={isZero(i)&&k!=="diameter"} aria-label={k+" "+(i+1)} inputmode="decimal" value={d()[k]} placeholder={k==="z"?"0":"—"}
                onInput={e=>{if(k==="diameter")size(i,e.currentTarget.value);else set("drivers",i,k,e.currentTarget.value);fail("")}}/>}</For>
            <button class="tb-btn" disabled={editing()!=null||isZero(i)&&(draft.drivers.length>1||!!draft.floor||!!draft.mz)} aria-label={L("Удалить динамик","Remove driver")+" "+(i+1)} onClick={()=>remove(i)}>×</button>
            <div class="driver-model">
              <button type="button" class="tb-btn" disabled={editing()!=null} onClick={()=>edit(i)}>{d().unit?modelTitle(d().unit!):L("+ Производитель и модель","+ Manufacturer and model")}</button>
              <Show when={d().unit}><label><input type="checkbox" checked={!!d().custom} onChange={e=>{
                const custom=e.currentTarget.checked;set("drivers",i,{custom,...(!custom?{diameter:field(d().unit?.diameter_mm)}:{})});
              }}/>{L("Свой Ø","Own Ø")}</label></Show>
            </div>
            <Show when={editing()===i}><DriverModelEditor index={i} model={d().unit} diameter={d().diameter} custom={d().custom}
              catalog={catalog()} save={u=>bind(i,u)} cancel={()=>edit(undefined)}/></Show>
          </div>}</Index>
        </Show>
        </Show>
        <Show when={draft.drivers.length>1}>
          <details class="geo-place" open={!relative()}>
            <summary>{L("Задать по межцентровому расстоянию","Place by centre spacing")}</summary>
            <strong>{L("Межцентровое, мм","Centre spacing, mm")}</strong>
            <Show when={currentSpacing()}><span class="geo-current"> · XY {currentSpacing()}</span></Show>
            <div class="studio-actions">
              <select aria-label={L("Пара","Pair")} value={pair()} onChange={e=>pick(Number(e.currentTarget.value))}>
                <For each={draft.drivers.slice(1)}>{(_,i)=><option selected={pair()===i()+1} value={i()+1}>№{i()+1} → №{i()+2}</option>}</For>
              </select>
              <input inputmode="decimal" aria-label={L("Межцентровое","Centre spacing")} value={spacing()} placeholder="mm" onInput={e=>{space(e.currentTarget.value);fail("")}}/>
              <select aria-label={L("Направление","Direction")} value={direction()} onChange={e=>point(e.currentTarget.value as Direction)}>
                <option value="up">{L("↑ Выше","↑ Above")}</option><option value="down">{L("↓ Ниже","↓ Below")}</option>
                <option value="right">{L("→ Правее","→ Right")}</option><option value="left">{L("← Левее","← Left")}</option>
              </select>
              <button class="tb-btn geo-position" disabled={!spacing()||isZero(pair())} onClick={place}>{L("Задать X и Y","Set X and Y")} №{pair()+1}</button>
            </div>
            <p>{L("Перемещает второй центр по одной оси от первого. Для диагонали введите X и Y в таблице.","Moves the second centre along one axis from the first. For a diagonal use X and Y above.")}</p>
          </details>
        </Show>
        <Show when={!draft.wall||!!draft.drivers.length||!!draft.mz}>
        <details open={!!draft.mz||relative()}><summary>{L("Общая позиция микрофона","Common microphone position")}</summary>
          <div class="geo-dims">{box("mx","X")}{box("my","Y")}{box("mz","Z")}</div>
          <p>{relative()?L("От центра ВЧ до капсюля. Z — перпендикуляр в комнату, а не наклонная дальность.","From the tweeter to the capsule. Z is the perpendicular distance into the room."):L("Те же оси. Z — расстояние от плоскости щита. Оставьте поля пустыми, если позиции замеров различаются.","Same axes. Z is the perpendicular distance from the baffle. Leave blank for different measurement positions.")}</p>
        </details>
        </Show>
        <Show when={check().data}>{g=><GeometrySummary geometry={g()}/>}</Show>
      </div>
      <Show when={sketch()&&(!draft.wall||draft.drivers.length)?sketch():null} fallback={<div class="geo-face geo-placeholder">{draft.wall?L("Для встройки габариты не нужны. Центры можно указать на шаге 4.","No cabinet size needed. Set centres in step 4."):L("Введите габариты щита или координаты центра для построения схемы.","Enter dimensions or driver coordinates to see the layout.")}</div>}>
        {g=><div class="geo-pane"><Face geometry={g()}/><Show when={check().error}>
          <p>{L("Последняя корректная схема","Last valid layout")}</p>
        </Show></div>}
      </Show>
    </div>
    <Show when={problem()||check().error||!!spacing()}><p role="alert" class="studio-warning">{problem()||check().error||L("Задайте X и Y кнопкой рядом с расстоянием или очистите поле.","Use Set X and Y or clear the spacing input.")}</p></Show>
    <p>{modernGeometry(check().data)?L("Стороны сохраняются отдельно. Задержки и фаза не меняются.","Sides are stored separately. Delays and phase stay unchanged."):L("Геометрия не меняет задержки и фазу.","Geometry does not change delay or phase.")}</p>
    <div class="studio-foot"><button class="dlg-btn" onClick={close}>{L("Отмена","Cancel")}</button>
      <button class="dlg-btn dlg-btn-primary" disabled={uploading()||editing()!=null||!!check().error||(!check().data&&(!saved||!!other()))||!!spacing()} onClick={apply}>
        {saved&&!check().data&&!check().error?L("Убрать геометрию","Remove geometry"):L("Применить к проекту","Apply to project")}
      </button></div>
    <Show when={editingPhoto()}>
      <PhotoEditor width={parse(draft.width)!} height={parse(draft.height)!} photo={photo()} drivers={draft.drivers}
        close={()=>editPhoto(false)} accept={(p,drivers)=>{
          setPhoto(p);set("drivers",drivers);space("");pick(1);fail("");editPhoto(false);
        }}/>
    </Show>
  </Modal>;
}
