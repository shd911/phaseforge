import {createMemo,createSignal,For,Show} from "solid-js";
import Modal from "./Modal";
import {appState} from "../stores/bands";
import {L} from "../lib/i18n";
import {calibration,readFace,type FacePhoto,type UV} from "../lib/face-photo";
import {maxDrivers} from "../lib/geometry";

export type Placement={unit?:import("../lib/geometry").DriverModel;custom?:boolean;band:string;x:string;y:string;z:string;diameter:string};
type Props={width:number;height:number;photo?:FacePhoto;drivers:Placement[];
  accept:(photo:FacePhoto,drivers:Placement[])=>void;close:()=>void};
const asNum=(s:string)=>s.trim()?Number(s.replace(",",".")):NaN;
export default function PhotoEditor(props:Props){
  const [jpeg,setJpeg]=createSignal(props.photo?.jpeg??"");
  const [corners,mark]=createSignal<UV[]>(props.photo?.corners??[]);
  const [rows,change]=createSignal<Placement[]>(props.drivers.map(r=>({...r})));
  const [undo,remember]=createSignal<Placement[][]>([]);
  const [target,select]=createSignal("");
  const [busy,loading]=createSignal(false),[error,fail]=createSignal("");
  const bands=()=>appState.bands;
  const next=()=>{
    const missing=rows().findIndex(d=>!Number.isFinite(asNum(d.x))||!Number.isFinite(asNum(d.y)));
    if(missing>=0)return String(missing);
    return "+"+(bands().find(b=>!rows().some(d=>d.band===b.id))??bands()[0])?.id;
  };
  const current=()=>target()||next();
  const transform=createMemo(()=>corners().length===4?calibration(corners()):null);
  const prompts=()=>[L("Левый верхний","Top left"),L("Правый верхний","Top right"),L("Правый нижний","Bottom right"),L("Левый нижний","Bottom left")];
  let input!:HTMLInputElement;
  async function load(f:File) {
    fail("");loading(true);
    try {setJpeg(await readFace(f));mark([]);remember([]);select("")}
    catch(e){fail(String(e))}
    finally{loading(false);input.value=""}
  }
  function click(p:UV) {
    fail("");
    try {
      const map=transform();
      if(!map){
        const points=[...corners(),p];
        if(points.length===4)calibration(points);
        mark(points);return;
      }
      const [u,v]=map.face(p);
      const pos={x:String(Number((u*props.width).toFixed(1))),y:String(Number((v*props.height).toFixed(1)))};
      const key=current(),adding=key.startsWith("+");
      if(adding&&rows().length>=maxDrivers)throw Error(L("До 64 динамиков.","Up to 64 drivers."));
      const before=rows();
      remember(prev=>[...prev.slice(-63),before]);
      change(adding?[...before,{band:key.slice(1),z:"",diameter:"",...pos}]:
        before.map((r,i)=>i===Number(key)?{...r,...pos}:r));
      select("");
    }catch(e){fail((e as Error).message)}
  }
  const dots=createMemo(()=>{
    const t=transform();
    if(!t)return [];
    return rows().flatMap((d,i)=>{
      const x=asNum(d.x)/props.width,y=asNum(d.y)/props.height;
      if(!(x>=0&&x<=1&&y>=0&&y<=1))return [];
      const [u,v]=t.image(x,y);
      return [{u,v,i,color:bands().find(b=>b.id===d.band)?.color}];
    });
  });
  return <Modal overlayClass="pn-overlay pn-overlay-nested" dialogClass="pn-dialog studio-review photo-editor"
      titleId="photo-title" onEscape={props.close} onBackdrop={false}>
    <div class="studio-line">
      <strong class="pn-title" id="photo-title">{L("Центры по фото","Locate centres on a photo")}</strong>
      <span>{props.width} × {props.height} mm</span>
      <input hidden ref={input} type="file" accept="image/jpeg,image/png" onChange={e=>{
        const f=e.currentTarget.files?.[0];if(f)void load(f);
      }}/>
      <button class="tb-btn" disabled={busy()} onClick={()=>input.click()}>{jpeg()?L("Сменить фото","Replace photo"):L("Выбрать JPEG или PNG","Choose JPEG or PNG")}</button>
    </div>
    <div class="studio-scroll">
      <p>{L("Снимите щит спереди. Отметьте его углы по часовой стрелке, затем центры. Разметка даёт оценку X и Y на плоскости щита. Сверьте её с реальным размером.",
        "Use a front photo. Mark corners clockwise, then driver centres. Check the estimated X and Y against physical dimensions.")}</p>
      <Show when={jpeg()} fallback={<button class="photo-empty" disabled={busy()} onClick={()=>input.click()}>
        {L("Добавить фото щита","Add a baffle photo")} · JPEG / PNG</button>}>
        <div class="studio-actions photo-controls">
          <Show when={transform()} fallback={<>
            <strong>{corners().length+1}/4 · {prompts()[corners().length]}</strong>
            <button class="tb-btn" disabled={!corners().length} onClick={()=>{mark(corners().slice(0,-1));fail("")}}>{L("Назад","Back")}</button>
          </>}>
            <span>{L("Щёлкните по центру","Click a centre")}</span>
            <select aria-label={L("Динамик на фото","Photo driver")} value={current()} onChange={e=>select(e.currentTarget.value)}>
              <For each={rows()}>{(r,i)=><option value={i()} selected={current()===String(i())}>№{i()+1} · {bands().find(b=>b.id===r.band)?.name}</option>}</For>
              <For each={bands()}>{b=><option value={"+"+b.id} selected={current()==="+"+b.id}>+ {b.name}</option>}</For>
            </select>
            <button class="tb-btn" disabled={!undo().length} onClick={()=>{change(undo().at(-1)!);remember(undo().slice(0,-1));select("");fail("")}}>{L("Отменить точку","Undo point")}</button>
            <button class="tb-btn" onClick={()=>{mark([]);fail("")}}>{L("Заново углы","Reset corners")}</button>
          </Show>
        </div>
        <div class="photo-back"><div class="photo-image">
          <img src={"data:image/jpeg;base64,"+jpeg()} alt={L("Фото щита","Baffle")} draggable={false} onClick={e=>{
            const b=e.currentTarget.getBoundingClientRect();
            if(!busy())click([(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height]);
          }}/>
          <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
            <polyline fill="none" stroke="#fbc778" stroke-width="2" vector-effect="non-scaling-stroke"
              points={[...corners(),...(transform()?[corners()[0]]:[])].map(p=>p.join(",")).join(" ")}/>
          </svg>
          <For each={corners()}>{(p,i)=><span style={{left:p[0]*100+"%",top:p[1]*100+"%"}}>{i()+1}</span>}</For>
          <For each={dots()}>{p=><span class="photo-driver" style={{left:p.u*100+"%",top:p.v*100+"%","border-color":p.color}}>№{p.i+1}</span>}</For>
        </div></div>
        <Show when={transform()}><p>{rows().map((d,i)=>"№"+(i+1)+" "+(bands().find(b=>b.id===d.band)?.name??"")+" · "+(d.x||"—")+" × "+(d.y||"—")+" mm").join("   /   ")}</p></Show>
      </Show>
    </div>
    <Show when={error()}><div role="alert" class="studio-warning">{error()}</div></Show>
    <div class="studio-foot"><button class="dlg-btn" onClick={props.close}>{L("Отмена","Cancel")}</button>
      <button class="dlg-btn dlg-btn-primary" disabled={!transform()||busy()} onClick={()=>props.accept({jpeg:jpeg(),corners:corners()},rows())}>
        {L("Перенести в геометрию","Use in geometry")}</button>
    </div>
  </Modal>;
}
