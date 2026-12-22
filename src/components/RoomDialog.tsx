import {For,Show,createMemo,createSignal} from "solid-js";
import {unwrap} from "solid-js/store";
import Modal from "./Modal";
import {L} from "../lib/i18n";
import {timingWarnings} from "../lib/rew";
import {assignedRoom,withAssignment,traceRef,sensitivities,micFromBaffle,previewRoom,traces,type Room,type XYZ,type Result} from "../lib/fdtd";
import {appState,applyRoom,geometryStamp} from "../stores/bands";
import {heightMetres,modernGeometry} from "../lib/geometry";
import {openRoom} from "../stores/studio";

const blue="#6eb8ff",gold="#f7ba68",mint="#55d6b0";
const faces=()=>[L("Левая","Left"),L("Правая","Right"),L("За АС","Behind speaker"),L("За слушателем","Rear"),L("Пол","Floor"),L("Потолок","Ceiling")];
const blank=():XYZ=>[NaN,NaN,NaN];
function initial():Room{
  return appState.room?structuredClone(unwrap(appState.room)):
    {size:blank(),source:blank(),mic:blank(),alpha:[.15,.15,.15,.15,.15,.15],limit_hz:200};
}
function distance(a:XYZ,b:XYZ){return Math.hypot(...a.map((x,i)=>x-b[i]))}
function Plan(p:{r:Room}){
  const scale=()=>Math.min(284/p.r.size[0],192/p.r.size[1]);
  const w=()=>p.r.size[0]*scale(),h=()=>p.r.size[1]*scale();
  const valid=(v:XYZ)=>v.every((x,i)=>Number.isFinite(x)&&x>=0&&x<=p.r.size[i]);
  const point=(v:XYZ)=>[v[0]*scale(),v[1]*scale()];
  return <div class="room-plan">
    <strong>{L("Вид сверху","Top view")}</strong>
    <Show when={p.r.size.every(x=>x>=1&&x<=30)} fallback={<p>{L("Введите размеры комнаты в метрах.","Enter dimensions in metres.")}</p>}>
      <svg viewBox="-18 -18 320 234" role="img" aria-label={L("Положение АС и микрофонов","Speaker and microphone positions")}>
        <g transform={"translate("+(284-w())/2+" "+(192-h())/2+")"}>
          <rect width={w()} height={h()} fill="none" stroke="var(--text-secondary)"/>
          <text x={w()/2} y="-6" text-anchor="middle" fill="var(--text-secondary)" font-size="11">{p.r.size[0]} m</text>
          <text x="-5" y={h()/2} text-anchor="middle" transform={"rotate(-90 -5 "+h()/2+")"} fill="var(--text-secondary)" font-size="11">{p.r.size[1]} m</text>
          <For each={[p.r.mic,p.r.second]}>{v=><Show when={v&&valid(v)&&valid(p.r.source)}>
            <line x1={point(p.r.source)[0]} y1={point(p.r.source)[1]} x2={point(v!)[0]} y2={point(v!)[1]} stroke="var(--text-secondary)" stroke-dasharray="4 4"/>
          </Show>}</For>
          <For each={[p.r.source,p.r.mic,p.r.second]}>{(v,i)=><Show when={v&&valid(v)}>
            <circle cx={point(v!)[0]} cy={point(v!)[1]} r="9" fill={[gold,blue,mint][i()]}/>
            <text x={point(v!)[0]} y={point(v!)[1]+4} text-anchor="middle" font-weight="600" font-size="11" fill="#14202e">{"SAB"[i()]}</text>
          </Show>}</For>
        </g>
      </svg>
      <div class="studio-actions"><For each={[p.r.mic,p.r.second]}>{(v,i)=><Show when={v&&valid(v)&&valid(p.r.source)}>
        <span style={{color:i()?mint:blue}}>S → {"AB"[i()]} · {distance(p.r.source,v!).toFixed(2)} m</span>
      </Show>}</For></div>
    </Show>
  </div>
}

function Plot(p:{result:Result}){
  const [tab,select]=createSignal<"a"|"b"|"delta">("a");
  const [cursor,move]=createSignal<number>();
  const c=()=>p.result[tab()]!,f=p.result.freq;
  const start=f[0],end=f.at(-1)!;
  const x=(v:number)=>50+796*Math.log(v/start)/Math.log(end/start);
  const limit=createMemo(()=>Math.ceil(Math.max(9,...c().model.map(Math.abs),...c().measured.map(x=>Math.abs(x??0)))/6)*6);
  const y=(v:number)=>112-100*v/limit();
  const path=(values:(number|null)[])=>values.map((v,i)=>v==null?"":(values[i-1]==null?"M":"L")+x(f[i]).toFixed(2)+" "+y(v).toFixed(2)).join(" ");
  const fmt=(v:number|null)=>v==null?"—":v.toFixed(1);
  const overlay=()=>tab()==="a"?p.result.trace_a:tab()==="b"?p.result.trace_b:p.result.trace_a&&p.result.trace_b;
  const nearest=(hz:number)=>Math.max(0,Math.min(f.length-1,Math.round((hz-start)/(f[1]-start))));
  const label=(v:string)=>v==="repeated"?L("Повторён","Repeated"):v==="unstable"?L("Разброс","Unstable"):v==="insufficient"?L("Мало данных","Insufficient"):L("Без повтора","Single");
  const reflections=()=>tab()==="a"?p.result.reflections_a:p.result.reflections_b;
  return <>
    <div class="studio-line">
      <div class="studio-actions matrix-tabs">
        <For each={p.result.b?["a","b","delta"] as const:["a"] as const}>{k=>
          <button class="tb-btn" aria-pressed={tab()===k} onClick={()=>{move(undefined);select(k)}}>{k==="delta"?L("Разность B − A","Difference B − A"):L("Точка ","Point ")+k.toUpperCase()}</button>
        }</For>
      </div>
      <div class="studio-actions">
        <span style={{color:blue}}>━ FDTD</span><Show when={c().overlap}><span style={{color:gold}}>━ {L("Замер","Measured")}</span></Show>
        <Show when={cursor()!==undefined} fallback={<span>{L("Относительно медианы","Relative to median")} · dB</span>}>
          <span>{fmt(f[cursor()!])} Hz · {fmt(c().model[cursor()!])} / {fmt(c().measured[cursor()!])} dB</span>
        </Show>
      </div>
    </div>
    <svg class="room-graph" role="img" aria-label={L("АЧХ комнаты и замер","Room response and measurement")} viewBox="0 0 868 245"
      onPointerLeave={()=>move(undefined)} onPointerMove={e=>{
        const box=e.currentTarget.getBoundingClientRect();
        const u=((e.clientX-box.left)*868/box.width-50)/796;
        move(Math.min(f.length-1,Math.max(0,Math.round((start*(end/start)**u-start)/(f[1]-start)))));
      }}>
      <g font-size="12" fill="var(--text-secondary)">
        <For each={[-1,-.5,0,.5,1]}>{v=><>
          <path d={"M50 "+y(v*limit())+"h796"} stroke={v?"var(--border)":"var(--text-secondary)"} opacity=".7"/>
          <text x="41" y={y(v*limit())+4} text-anchor="end">{v*limit()}</text>
        </>}</For>
        <For each={[20,30,40,50,63,80,100,120,160,200,250,300,400].filter(v=>v<=p.result.room.limit_hz)}>{v=><>
          <path d={"M"+x(v)+" 12v200"} stroke="var(--border)"/><text x={x(v)} y="233" text-anchor="middle">{v}</text>
        </>}</For>
        <text x="28" y="233" text-anchor="end">Hz</text>
      </g>
      <path d={path(c().model)} fill="none" stroke={blue} stroke-width="2.25"/>
      <path d={path(c().measured)} fill="none" stroke={gold} stroke-width="1.8"/>
      <For each={c().points.filter(q=>c().measured[nearest(q.hz)]!=null)}>{q=><circle cx={x(q.hz)} cy={y(c().measured[nearest(q.hz)]??0)} r="3.5"
        fill={q.status==="repeated"?mint:gold} stroke="var(--bg-input)" stroke-width="1">
        <title>{q.hz.toFixed(1)} Hz · {q.prominence_db.toFixed(2)} dB</title></circle>}</For>
      <Show when={cursor()!==undefined}><path d={"M"+x(f[cursor()!])+" 12v200"} stroke="var(--text-secondary)" stroke-dasharray="3 3"/></Show>
    </svg>
    <Show when={!c().overlap}><p class="studio-warning">{overlay()?L("Нет достаточного перекрытия с достоверным диапазоном замера. Проверьте границы и защиту.","Insufficient overlap with trusted measurement range. Check limits and protection."):L("Только модель. Для наложения выберите замер для каждой показанной позиции.","Model only. Select a trace for each displayed position to overlay.")}</p></Show>
    <p>{tab()==="delta"?L("B − A показывает изменение формы АЧХ при переносе микрофона. Сравнивайте одну полосу при неизменных фильтрах, усилении и направлении АС.","B − A shows the shape change between positions. Use the same band, filters, gain and speaker orientation."):L("У каждой кривой вычтена медиана общего диапазона. Замер включает сам динамик. Совпадение частот — повод проверить другую точку.","Each curve is centred over the shared range. Measurements include the driver. Check coincidences at another position.")}</p>
    <div class="room-split">
      <div>
        <Show when={c().overlap}>
          <strong>{L("Замер","Measured")} · ≥ {c().threshold_db} dB · {c().points.length}</strong>
          <Show when={c().points.length} fallback={<p>{L("Перепадов выше порога нет. Это не исключает влияния комнаты.","No extrema reach the threshold. Room effects are still possible.")}</p>}>
            <table class="studio-results room-observed"><thead><tr>
              <th>{L("Замер","Measured")} · Hz</th><th>Δ dB</th><th>FDTD · Hz</th>
              <Show when={tab()==="a"&&p.result.repeat_a}><th>{L("Повтор A′","Repeat A′")}</th></Show>
            </tr></thead>
            <tbody><For each={c().points}>{q=><tr onMouseEnter={()=>move(nearest(q.hz))} onMouseLeave={()=>move(undefined)}>
              <td>{q.kind==="peak"?L("Пик","Peak"):L("Провал","Dip")} · {fmt(q.hz)}</td>
              <td>{q.prominence_db.toFixed(2)}</td>
              <td style={{color:q.model_hz?blue:undefined}}>{fmt(q.model_hz)}</td>
              <Show when={tab()==="a"&&p.result.repeat_a}><td style={{color:q.status==="repeated"?mint:undefined}}>{label(q.status)}{q.disagreement_db!=null?" · "+q.disagreement_db.toFixed(2)+" dB":""}</td></Show>
            </tr>}</For></tbody></table>
          </Show>
          <p>{tab()==="delta"?L("Медиана абсолютной ошибки изменения формы B − A","Median absolute error of the B − A shape")+" · "+c().median_abs_error_db?.toFixed(2)+" dB":tab()==="b"?L("Сравните изменения с точкой A на вкладке «Разность B − A».","Compare with A in the B − A tab."):p.result.repeat_a?L("A′ показывает локальный разброс после выравнивания уровня. Метка «Повторён» требует тот же экстремум и перепад от двух величин разброса в обоих замерах.","A′ shows local differences after level matching. Repeated requires matching extrema above twice the local variation in both traces."):L("Один замер показывает кандидатов. Для проверки повторите A без перемещения микрофона.","One trace gives candidates. Repeat A without moving the microphone to check them.")}</p>
        </Show>
        <details open={!c().overlap}><summary>{L("Расчёт FDTD · сильнейшие","FDTD · most prominent")} · {c().features.length}/{c().model_count}</summary>
        <Show when={c().features.length} fallback={<p>{L("Нет локального перепада ≥3 дБ с обеих сторон.","No local change ≥3 dB on both sides.")}</p>}>
          <table class="studio-results"><thead><tr><th>FDTD · Hz</th><th>{L("Перепад","Prominence")} · dB</th><th>{L("Рядом в замере","Nearby measured")} · Hz</th></tr></thead>
          <tbody><For each={c().features}>{q=><tr onMouseEnter={()=>move(f.indexOf(q.hz))} onMouseLeave={()=>move(undefined)}>
            <td>{q.kind==="peak"?L("Пик","Peak"):L("Провал","Dip")} · {fmt(q.hz)}</td><td>{fmt(q.prominence_db)}</td>
            <td style={{color:q.measured_hz?gold:undefined}}>{fmt(q.measured_hz)}</td>
          </tr>}</For></tbody></table>
        </Show>
        </details>
        <p>{L("Сверены все пики и провалы модели от 3 дБ. Допуск по частоте ±3,1 Гц или ±3%, берётся большее.","All model extrema ≥3 dB checked. Tolerance ±3.1 Hz or ±3%, whichever is larger.")}</p>
      </div>
      <div>
        <Show when={tab()!=="delta"} fallback={<p>{L("Если провал меняется вместе с положением микрофона и модель показывает такую же перемену, проверьте влияние комнаты до коррекции PEQ.","If a dip moves with the microphone and the model follows it, check room effects before applying EQ.")}</p>}>
          <strong>{L("Первые отражения · по геометрии","First reflections · geometric")}</strong>
          <table class="studio-results"><thead><tr><th>{L("Поверхность","Surface")}</th><th>Δt · ms</th><th>½λ · Hz</th></tr></thead><tbody>
            <For each={reflections()}>{q=><tr><td>{faces()[q.face]}</td><td>{q.ms.toFixed(2)}</td><td>{fmt(q.first_hz)}</td></tr>}</For>
          </tbody></table>
          <p>{L("Время после прямого звука и частота противофазы одного отражения. Глубина провала зависит от уровня отражения.","Excess time and first opposite-phase frequency for each path. Dip depth depends on reflection level.")}</p>
        </Show>
        <p>{p.result.grid.grid.join(" × ")} · Δt {p.result.grid.dt_us.toFixed(1)} μs · {p.result.grid.seconds.toFixed(2)} s · 343 m/s</p>
      </div>
    </div>
  </>
}

export default function RoomDialog(){
  const stamp=geometryStamp();
  const [id,pick]=createSignal((appState.bands.find(b=>b.id===appState.activeBandId)??appState.bands[0]).id);
  const band=()=>appState.bands.find(b=>b.id===id())!;
  const options=createMemo(()=>traces(band()));
  const start=assignedRoom(initial(),id());
  const [room,change]=createSignal<Room>(!start.plan&&appState.room?.links?.length?{...start.room,source:blank()}:start.room);
  const [a,setA]=createSignal(start.plan?.a??options()[0]?.key??""),[b,setB]=createSignal(start.plan?.b??"");
  const [repeat,setRepeat]=createSignal(start.plan?.repeat??"");
  const [threshold,setThreshold]=createSignal(start.plan?.threshold_db??1);
  const [removing,remove]=createSignal(false);
  const version=()=>example()&&!appState.room?.links?.length&&!a()&&threshold()===1?"v8":"v9";
  const [result,view]=createSignal<Result>(),[error,fail]=createSignal(""),[busy,wait]=createSignal(false);
  const [example,mark]=createSignal(false);
  const [driver,choose]=createSignal(0);
  const drivers=()=>appState.geometry?.drivers.filter(d=>d.band_id===id())??[];
  const height=()=>heightMetres(appState.geometry,drivers()[driver()]);
  function fromSpeaker(){
    const d=drivers()[driver()],g=appState.geometry;
    if(!d||!g)return;
    const source:XYZ=[room().source[0],room().source[1],height()??room().source[2]];
    const mic=g.mic&&source.every(Number.isFinite)?micFromBaffle(source,d,g.mic):undefined;
    reset({source,...(mic?{mic}:{})});
  }
  let body!:HTMLDivElement;
  const close=()=>{if(!busy())openRoom(false)};
  const reset=(v:Partial<Room>)=>{change({...room(),...v});fail("");remove(false)};
  function switchBand(key:string){
    pick(key);choose(0);fail("");remove(false);
    const {plan}=assignedRoom(initial(),key);
    const {size,alpha,limit_hz}=room();
    if(plan){
      change({size,alpha,limit_hz,source:plan.source,mic:plan.mic,second:plan.second});
      mark(false);
    }else if(!example())change({...room(),source:blank()});
    setA(plan?.a??options()[0]?.key??"");setB(plan?.b??"");setRepeat(plan?.repeat??"");setThreshold(plan?.threshold_db??1);
  }
  const save=(v?:Room)=>{
    if(applyRoom(v,stamp))close();else fail(L("Проект изменился. Откройте расчёт заново.","Project changed. Reopen FDTD."));
  };
  const run=async()=>{
    if(busy())return;
    const r=room();
    if(![...r.size,...r.source,...r.mic,...r.second??[],...r.alpha].every(Number.isFinite)){
      fail(L("Заполните размеры, координаты и коэффициенты поглощения.","Fill dimensions, coordinates and absorption."));return;
    }
    wait(true);fail("");
    try{
      const data=await previewRoom({...r,links:appState.room?.links},band(),a(),b(),threshold(),repeat());
      if(stamp!==geometryStamp())throw Error(L("Проект изменился. Откройте расчёт заново.","Project changed. Reopen FDTD."));
      view(data);body.scrollTop=0;
    }catch(e){fail(e instanceof Error?e.message:String(e))}finally{wait(false)}
  };
  const coord=(key:"source"|"size"|"mic"|"second",label:string)=><>
    <span>{label}</span>
    <For each={["X","Y","Z"]}>{(axis,i)=><input type="number" min={key==="size"?1:0} max="30" step=".01" aria-label={label+" "+axis}
      value={Number.isFinite(room()[key]![i()])?room()[key]![i()]:""} onInput={e=>{
        const v:XYZ=[...room()[key]!];v[i()]=e.currentTarget.valueAsNumber;reset({[key]:v});
      }}/>}</For>
  </>;
  const selectTrace=(slot:"A"|"A′"|"B")=>{
    const selected=()=>slot==="A"?a():slot==="B"?b():repeat();
    const used=(key:string)=>key!==selected()&&[a(),b(),repeat()].includes(key);
    return <label>{slot==="A′"?L("Повтор","Repeat"):L("Замер","Trace")} {slot}
      <select disabled={!options().length} value={selected()} onChange={e=>{
        const key=e.currentTarget.value;fail("");
        if(slot==="A"){setA(key);setB("");setRepeat("")}
        else if(slot==="B")setB(key);else setRepeat(key);
      }}>
        <Show when={slot!=="A"||!options().length}><option value="" selected={!selected()}>{slot==="A′"?L("Нет","None"):L("Только модель","Model only")}</option></Show>
        <For each={options()}>{t=><option value={t.key} selected={t.key===selected()} disabled={slot!=="A"&&used(t.key)}>{t.label}{t.distance?" · "+t.distance+" cm":""}{traceRef(t)?" · "+traceRef(t):""}</option>}</For>
      </select>
    </label>;
  };
  const apply=()=>{
    const v=result();if(!v)return;
    if(version()==="v8"){save(v.room);return}
    save(withAssignment(v.room,appState.room,id(),v.trace_a??undefined,v.trace_b??undefined,v.repeat_a??undefined,v.threshold_db));
  };
  const flow=()=>result()?L("Назад","Back"):L("Закрыть","Close");
  const back=()=>{if(!busy()){if(result()){view(undefined);body.scrollTop=0}else close()}};
  return <Modal titleId="room-title" overlayClass="pn-overlay" dialogClass="pn-dialog studio-review matrix-dlg room-dialog" onEscape={back} onBackdrop={false}>
    <div class="studio-line"><strong class="pn-title" id="room-title">{L("Комната и замеры","Room and measurements")} · FDTD 3D</strong>
      <span>{example()?L("Пример · ","Example · "):""}{result()?band().name+" · ":""}20–{room().limit_hz} Hz</span>
    </div>
    <div class="studio-scroll" ref={body}>
      <Show when={result()} keyed fallback={<fieldset class="matrix-form" disabled={busy()}>
        <div class="studio-actions room-options">
          <label>{L("Полоса","Band")} <select value={id()} onChange={e=>{
            switchBand(e.currentTarget.value);
          }}><For each={appState.bands}>{x=><option value={x.id} selected={id()===x.id}>{x.name}</option>}</For></select></label>
          {selectTrace("A")}
          {selectTrace("A′")}
          <Show when={room().second}>{selectTrace("B")}</Show>
        </div>
        <div class="room-instructions">
          <strong>{L("Замер у стены","Wall measurement")}</strong>
          <p>{L("Снимите A и повтор A′ без перемещения. Затем перенесите только микрофон в B. Для A′ и B в окне импорта REW выберите «Хранить». Не меняйте свип, уровень, референс и защиту.","Capture A and A′ without moving. Then move only the microphone to B. Store A′ and B without PEQ. Keep sweep, level, reference and protection unchanged.")}</p>
          <For each={timingWarnings(appState.bands)}>{v=><p class="studio-warning">{v}</p>}</For>
        </div>
        <div class="room-split">
          <div>
            <div class="room-coords">
              <strong>{L("В метрах","Metres")}</strong><strong>X</strong><strong>Y</strong><strong>Z</strong>
              {coord("size",L("Размеры","Room"))}
              {coord("source",L("Источник S","Source S"))}
              {coord("mic",L("Микрофон A","Mic A"))}
              <Show when={room().second}>{coord("second",L("Микрофон B","Mic B"))}</Show>
            </div>
            <p>{L("X от левой стены, Y от стены за АС, Z от пола. Смотрите на АС. S — центр одного источника.","X from the left facing the speaker, Y from the wall behind it, Z above floor. S is one source centre.")}</p>
            <Show when={drivers().length&&(appState.geometry?.mic||height()!==undefined)}>
              <div class="studio-actions">
                <Show when={drivers().length>1}><select aria-label="Driver" value={driver()} onChange={e=>choose(+e.currentTarget.value)}>
                  <For each={drivers()}>{(d,i)=><option value={i()} selected={driver()===i()}>S №{appState.geometry!.drivers.indexOf(d)+1}</option>}</For>
                </select></Show>
                <button class="tb-btn room-from-speaker" disabled={height()===undefined&&!room().source.every(Number.isFinite)} onClick={fromSpeaker}>
                  {appState.geometry?.side} {height()!==undefined?L("Взять высоту S","Use source height")+" · "+height()+" m":L("A из геометрии АС · без разворота","A from baffle · no rotation")}
                  {height()!==undefined&&appState.geometry?.mic&&room().source.slice(0,2).every(Number.isFinite)?L(" · A из геометрии АС"," · Mic A from speaker"):""}
                </button>
              </div>
              <p>{L("Для вертикальной АС без разворота. Укажите X и Y источника, чтобы перенести также капсюль A. Отступ от бетона задайте отдельно.",
                "For an upright speaker without rotation. Enter source X and Y to transfer mic A as well. Enter the offset from the concrete wall separately.")}</p>
            </Show>
            <label class="studio-check"><input type="checkbox" checked={room().source[1]===0} onChange={e=>reset({source:[room().source[0],e.currentTarget.checked?0:NaN,room().source[2]]})}/>
              {L("Центр источника в плоскости стены · Y = 0","Source centre on wall · Y = 0")}</label>
            <label class="studio-check"><input type="checkbox" checked={!!room().second} onChange={e=>{setB("");reset({second:e.currentTarget.checked?blank():undefined})}}/>
              {L("Сравнить с точкой B","Compare position B")}</label>
            <div class="studio-actions">
              <label>{L("До","Up to")} <select value={room().limit_hz} onChange={e=>reset({limit_hz:+e.currentTarget.value})}><For each={[120,200,300,400]}>{f=><option value={f} selected={room().limit_hz===f}>{f} Hz</option>}</For></select></label>
              <label>{L("Порог замера","Measured threshold")} <select value={threshold()} onChange={e=>setThreshold(+e.currentTarget.value)}><For each={sensitivities}>{v=><option value={v} selected={threshold()===v}>{v} dB</option>}</For></select></label>
              <button class="tb-btn" onClick={()=>{mark(true);setB("");setRepeat("");reset({size:[4,5,2.7],source:[1,.6,1],mic:[1.8,3.4,1.2],second:[1.8,2.5,1.2],limit_hz:200})}}>{L("Заполнить пример","Fill example")}</button>
            </div>
          </div>
          <Plan r={room()}/>
        </div>
        <details class="room-material"><summary>{L("Поглощение поверхностей","Surface absorption")} · α {room().alpha.every(v=>v===room().alpha[0])?room().alpha[0]:L("по стенам","per wall")}</summary>
          <div class="studio-actions"><For each={faces()}>{(label,i)=><label>{label}
            <input type="number" min="0" max="1" step=".01" value={Number.isFinite(room().alpha[i()])?room().alpha[i()]:""} onInput={e=>{
              const alpha:Room["alpha"]=[...room().alpha];alpha[i()]=e.currentTarget.valueAsNumber;reset({alpha});
            }}/>
          </label>}</For></div>
        </details>
        <p>{L("Прямоугольная комната, точечный источник, без мебели и направленности. α от 0 до 1 для нормального падения, стартовые 0,15 условны. Введите свои данные для сравнения.","Rectangular empty room, point source, no directivity. Normal-incidence absorption 0–1. The initial 0.15 is illustrative. Use your own inputs for comparison.")}</p>
      </fieldset>}>{data=><>
        <p>A · {options().find(x=>x.key===data.trace_a)?.label??"—"} · {distance(data.room.source,data.room.mic).toFixed(2)} m
        <Show when={data.room.second}>{s=><span>　 · 　B · {options().find(x=>x.key===data.trace_b)?.label??"—"} · {distance(data.room.source,s()).toFixed(2)} m</span>}</Show></p>
        <Show when={data.repeat_a}><p>A′ · {options().find(x=>x.key===data.repeat_a)?.label} · {L("Сдвиг уровня","Level shift")} {data.a.repeat_offset_db?.toFixed(2)??"—"} dB</p></Show>
        <For each={data.warnings}>{v=><p class="studio-warning">{v}</p>}</For>
        <Plot result={data}/>
      </>}</Show>
    </div>
    <Show when={error()}><p class="studio-warning" role="alert">{error()}</p></Show>
    <div class="studio-foot">
      <div class="studio-actions"><button class="dlg-btn" disabled={busy()} onClick={back}>{flow()}</button>
        <Show when={appState.room&&!result()}><button class="tb-btn" disabled={busy()} onClick={()=>removing()?save():remove(true)}>{removing()?L("Подтвердить удаление всех точек","Confirm removal of all positions"):L("Убрать комнату","Remove room")}</button></Show>
      </div>
      <Show when={result()} fallback={<button class="dlg-btn dlg-btn-primary" disabled={busy()} onClick={()=>void run()}>{busy()?L("Расчёт…","Computing…"):L("Рассчитать FDTD","Run FDTD")}</button>}>
        <div class="studio-actions"><button class="dlg-btn" onClick={close}>{L("Закрыть","Close")}</button>
        <button class="dlg-btn dlg-btn-primary" onClick={apply}>{example()?L("Внести пример","Apply example"):L("Внести в проект","Apply to project")} · {modernGeometry(appState.geometry)?"v10":version()}</button></div>
      </Show>
    </div>
  </Modal>
}
