import {wavTimingPreview} from "../lib/hqp-timing";
import NextAction from "./NextAction";
import SweepChooser from "./SweepChooser";
import PlayerLink from "./PlayerLink";
import {agentBusy,playerTarget} from "../lib/player-link";
import {remoteSelected} from "../lib/measurement-package";
import {createResource,createMemo,For,Show,Switch,Match} from "solid-js";
import {invoke} from "@tauri-apps/api/core";
import {currentProjectPath} from "../lib/project-io";
import type {OutputPlan} from "../lib/hqp-import";
import ProjectFolders from "./ProjectFolders";
import Modal from "./Modal";
import {L} from "../lib/i18n";
import {geometryReport} from "../lib/geometry";
import {setupStatus} from "../lib/setup";
import {appState,setActiveBand,setActiveBandSum,setPlotTab,isDirty,exportSampleRate,exportTaps} from "../stores/bands";
import {computing,peqStale} from "../stores/peq-optimize";
import {openRoom,openMatrixWizard,setPlayback,playback,setupStep,setSetupStep,setShowSetup,openGeometry,openRew,openFit,openBem,selectSection,setEdge} from "../stores/studio";
import {projectName,saveProject} from "../lib/project-io";
import {openConvolverSummary} from "./ConvolverSummaryDialog";
import {openFirSettings} from "./FirSettingsDialog";

function MeasurementTiming(){
  const rows=createMemo(()=>wavTimingPreview(appState.bands));
  const legacy=()=>rows().some(r=>r.source==="legacyEstimate");
  return <Show when={rows().length}>
    <details class="guide-help">
      <summary>{L("Задержки относительно опоры","Delays relative to reference")} · {legacy()?L("есть оценки","estimates included"):L("равная длина WAV","equal WAV lengths")}</summary>
      <table class="studio-results">
        <thead><tr><th>{L("Полоса","Band")}</th><th>{L("Отсчёты / опора","Samples / reference")}</th>
          <th>{L("Задержка REW","REW delay")} · ms</th><th>ΔN/Fs · ms</th><th>{L("Остаток","Residual")} · ms</th><th>{L("Пик с поправкой","Adjusted peak")} · ms</th></tr></thead>
        <tbody><For each={rows()}>{r=><tr>
          <td>{appState.bands.find(b=>b.id===r.bandId)?.name}</td>
          <td>{r.source==="legacyEstimate"?"≈ ":""}{r.taps} / {r.refTaps} · {r.rateHz} Hz</td>
          <td>{r.measuredMs.toFixed(4)}</td><td>{r.lengthDeltaMs.toFixed(4)}</td><td>{r.estimatedMs.toFixed(4)}</td><td>{r.estimatedPeakMs?.toFixed(4)??"—"}</td>
        </tr>}</For></tbody>
      </table>
      <Show when={rows().some(r=>r.clockAdjustmentPPM!=null||r.irShiftUs!=null)}>
        <p>{L("REW уже учёл подстройку часов (ppm) и сдвиг импульса (мкс).","REW already accounts for clock adjustment (ppm) and IR shift (µs).")}{" "}
          {rows().map(r=>[appState.bands.find(b=>b.id===r.bandId)?.name,r.clockAdjustmentPPM?.toFixed(1)??"—","/",r.irShiftUs?.toFixed(2)??"—"].join(" ")).join(" · ")}</p>
      </Show>
      <Show when={legacy()}><p>{L("≈ Длины старых WAV оценены по настройкам защиты. Проверьте результат контрольным замером.","≈ Legacy lengths are estimated from protection settings. Verify with a control measurement.")}</p></Show>
      <p>{L("Из задержки и времени пика REW вычтена разность длительностей WAV полосы и опоры только для сравнения. Фаза и замеры не изменены.","For comparison only. The WAV duration difference is subtracted from both REW delay and peak time. Phase and measurements are unchanged.")}</p>
    </details>
  </Show>;
}
function BandList(){
  const [note]=createResource(()=>!appState.hqp&&currentProjectPath(),async projectPath=>{
    try{return await invoke<OutputPlan|null>("load_output_plan",{projectPath})}
    catch{return null}
  });
  const routing=()=>appState.hqp??note();
  return <details class="guide-bands">
    <summary>{L("Посмотреть полосы","View bands")}</summary>
    <table class="studio-results">
      <thead><tr><th>{L("Полоса","Band")}</th><th>{L("ЦАП · L","DAC · L")}</th><th>{L("ЦАП · R","DAC · R")}</th></tr></thead>
      <tbody><For each={appState.bands}>{b=>{
        const r=()=>routing()?.rows.find(v=>v.id===b.id);
        return <tr><td>{b.name}</td><td>{r()?.left.join(", ")||"—"}</td><td>{r()?.right.join(", ")||"—"}</td></tr>
      }}</For></tbody>
    </table>
    <Show when={routing()}>{r=><small>{appState.hqp?"HQPlayer":L("Карта выходов","Output map")} · {r().outputs} {L("каналов","channels")} · {exportSampleRate()} Hz</small>}</Show>
  </details>
}
export default function SetupGuide(){
  const state=createMemo(()=>setupStatus(appState));
  const bands=()=>appState.bands;
  if(!setupStep())setSetupStep(state().suggested_step);
  const n=setupStep,go=setSetupStep,close=()=>setShowSetup(false);
  const first=()=>bands().find(b=>!b.measurement)??bands()[0];
  const remote=()=>playback()==="hqp"&&playerTarget()==="remote";
  const selected=()=>remote()?bands().find(b=>remoteSelected(b.id)):undefined;
  const rewBand=()=>selected()??first();
  const stale=()=>bands().filter(peqStale);
  const adjacent=createMemo(()=>appState.geometry?geometryReport(appState.geometry).pairs.filter(p=>p.to===p.from+1):[]);
  const names=()=>bands().map(b=>b.name).join("  ·  ");
  const stages=()=>[
    L("Ситуационный план","Room layout"),L("Папка и полосы","Folder and bands"),L("Габариты и фото","Dimensions and photo"),
    L("Центры и микрофон","Centres and mic"),L("Замеры REW","REW measurements"),
    L("BEM и FDTD","BEM and FDTD"),L("Разделы и уровни","Crossovers and levels"),
    L("PEQ и фаза","PEQ and phase"),L("FIR и экспорт","FIR and export"),L("Контрольный замер","Verification sweep"),
  ];
  const captions=()=>[
    L("Соберите исходные материалы","Collect source files"),
    L("Проверьте папку и полосы","Check folder and bands"),
    L("Выберите установку АС","Choose speaker mounting"),
    L("Разместите динамики","Place the drivers"),
    L("Измерьте полосы","Measure the bands"),
    L("Проверьте модели АС и комнаты","Check speaker and room models"),
    L("Настройте соседние полосы","Set adjacent bands"),
    state().bands>1?L("Сравните PEQ и фазу","Compare PEQ and phase"):L("Оцените точки PEQ","Assess PEQ filters"),
    L("Подготовьте фильтры для HQPlayer","Prepare filters for HQPlayer"),
    L("Проверьте реальное сложение","Verify the measured sum"),
  ];
  const instructions=()=>[
    [L("Добавьте план комнаты, CAD, фотографии и таблицы обмеров. Исходники останутся на месте.","Add a room plan, CAD, photos and survey sheets. Originals stay in place."),
     L("Отметьте положение АС и микрофона. Файлы в plan/ хранятся отдельно от числовой геометрии.","Mark speaker and mic positions. Files in plan/ remain separate from numeric geometry.")],
    [L("Проверьте порядок полос от НЧ к ВЧ. Несколько головок на одном сигнале относятся к одной полосе.","Check band order from low to high. Drivers fed by one signal share a band."),
     L("Нажмите папку, чтобы открыть её. BEM и FDTD можно заполнить позже.","Click a folder to open it. BEM and FDTD are optional.")],
    [L("Для встроенной АС отметьте «АС встроена в стену». Габариты и фото можно пропустить.",
       "For an in-wall speaker, check In-wall speaker. Dimensions and photo are optional."),
     L("Для отдельной АС введите ширину и высоту щита в миллиметрах. Глубину укажите, если она известна.",
       "For a cabinet, enter the front width and height in millimetres. Depth is optional.")],
    [L("Выберите сторону R или L. Задайте ноль в центре ВЧ и измерьте расстояние от него до пола.",
       "Choose R or L. Set the tweeter as the origin and measure its height above the floor."),
     L("Добавьте каждую головку отдельно. X вправо, Y вниз, Z к слушателю. Слева и выше вводите отрицательные значения.",
       "Add each driver separately. X right, Y down, Z towards the listener. Use negative values above and left."),
     L("Укажите координаты капсюля в той же системе. Синхронные замеры уже содержат время пролёта.",
       "Use the same axes for the mic capsule. Referenced traces already include propagation.")],
    [L("Выберите тракт. Через HQPlayer используйте WAV и Acoustic. Напрямую REW сам воспроизводит свип, опора — Acoustic или Loopback.",
       "Choose playback. HQPlayer uses an acoustic timing WAV. Direct REW generates the sweep with Acoustic or Loopback timing."),
     L("Сверьте выходы, опору, уровень и защитные ФВЧ. Карта из XML и связь с Mac не подтверждают защиту. Готовые замеры можно импортировать сразу.",
       "Verify outputs, reference, level and high-pass filters. An XML map and a connected Mac cannot confirm protection. Existing measurements can be imported now."),
     L("Для основных замеров сохраняйте позицию микрофона и опору. Дополнительные АЧХ назначьте «Для PEQ». Проверьте выбор и примените набор.",
       "Keep the mic and reference fixed for primary measurements. Assign additional traces as PEQ support, review and apply.")],
    [L("Обе модели необязательны. Для FDTD укажите размеры комнаты, источник и точки микрофона. Сравните расчёт с замерами A, A′ и B.","Both models are optional. For FDTD enter room dimensions, source and mic positions. Compare with A, A′ and B."),
     L("Для BEM загрузите CSV с частотой, углом, уровнем и фазой. Выберите полосу, вариант расчёта и плоскость.",
       "Optional. Load a CSV with frequency, angle, level and phase. Choose band, model series and plane."),
     L("Проверьте диапазон и нормировку. Расчёт хранится отдельно от REW и пока служит для просмотра направленности.",
       "Verify range and normalization. The model is stored separately for directivity review only.")],
    [L("В Σ задайте срезы соседних полос. Сверьте область перекрытия с рабочим диапазоном замеров и направленностью.",
       "Set adjacent crossovers in Σ. Compare the overlap with measurement coverage and directivity."),
     L("Согласуйте уровни и полярность. Проверьте сумму вблизи разделов. Вернуться можно кнопкой «Шаги».",
       "Match levels and polarity. Inspect the sum near each crossover. Return with Steps.")],
    [L("Проверьте частоту дискретизации, длину FIR и режим ещё до подбора. Сравните вклад каждой точки, разброс и звон.",
       "Check sample rate, FIR length and mode before fitting. Compare each filter’s contribution, scatter and ringing."),
     L("Для совместного подбора проверьте фазу на обоих краях каждого раздела. Допуск ±20 мкс не восстанавливает потерянный ноль времени.",
       "For joint fitting, verify both sides of each crossover. The ±20 µs tolerance cannot restore lost timing."),
     L("Применяйте только после проверки. Если нет общей опоры, начните с подбора PEQ.",
       "Review before applying. Without common timing, start with PEQ only.")],
    [L("Проверьте предзвон, нормировку, полярность и предупреждения PEQ. Сохраните проект и откройте экспорт всех полос.",
       "Review pre-ringing, normalization, polarity and PEQ warnings. Save the project, then open all-band export."),
     L("Сопоставьте WAV с каналами HQPlayer. Введите задержки из столбца «Итого в хост» один раз. Инверсия уже в WAV.",
       "Map WAV files to HQPlayer channels. Enter the summary delays once. Inversion is already in the WAVs.")],
    [L("С теми же настройками референса и микрофона измерьте готовую систему через выбранный тракт. Сохраните контроль в отдельном замере REW.",
       "With the same reference and mic position, measure the complete system through the chosen route. Keep the verification sweep separate in REW."),
     L("Сравните с прогнозом Σ на разделах. Проверьте соседние позиции и прослушайте. Храните исходный MDAT вместе с версией проекта.",
       "Compare against Σ around crossovers. Check nearby positions and listen. Keep the MDAT alongside the project version.")],
  ];
  const actions=()=>[L("К папке и полосам","Folder and bands"),L("Далее →","Next →"),L("Установка и габариты","Mounting and size"),L("Открыть геометрию","Open geometry"),
    L("Открыть настройки REW","Open REW setup"),L("Открыть BEM","Open BEM"),L("К разделам","Crossovers"),
    state().can_try_joint?L("Сравнить PEQ и фазу","Compare PEQ and phase"):L("Оценить PEQ","Assess PEQ"),
    L("Проверить экспорт","Review export"),L("Показать сумму","Show sum")];
  const cue=(i:number)=>[
    "",String(state().bands),state().dimensions?"mm":"",state().placed_bands+"/"+state().bands,
    state().measurements+"/"+state().bands,state().bem_bands||L("опция","optional"),"","","","",
  ][i];
  function act(){
    switch(n()){
      case 1:go(2);break;
      case 2:go(3);break;
      case 3:case 4:openGeometry(true);break;
      case 5:openRew(rewBand().id,{route:playback(),mode:"manual"});break;
      case 6:openBem(true);break;
      case 8:openFit(state().can_try_joint?{joint:true}:{});break;
      case 9:close();openConvolverSummary(false);break;
      default:
        close();setPlotTab("freq");setActiveBandSum();
        setEdge(n()===7&&bands().length>1?bands()[0].id:null);
    }
  }
  return <Modal overlayClass="pn-overlay" dialogClass="pn-dialog studio-review setup-guide" titleId="setup-title" onEscape={close}>
    <div class="studio-line"><strong id="setup-title" class="pn-title">{L("Настройка АС","Speaker setup")}</strong>
      <span>{projectName()} {isDirty()?" •":""}</span></div>
    <NextAction/>
    <div class="studio-scroll setup-columns">
      <nav aria-label={L("Этапы проекта","Project steps")}>
        <For each={stages()}>{(step,i)=><button aria-current={i()+1===n()?"step":undefined} onClick={()=>go(i()+1)}>
          <span>{i()+1}</span><b>{step}</b><small>{cue(i())}</small></button>}</For>
      </nav>
      <section>
        <div class="setup-number">{L("Шаг","Step")} {n()} / {stages().length}</div>
        <h2>{captions()[n()-1]}</h2>
        <Show when={n()===5}>
          <div class="studio-actions">
            <button class="tb-btn" aria-pressed={playback()==="hqp"} onClick={()=>setPlayback("hqp")}>HQPlayer · WAV</button>
            <button class="tb-btn" aria-pressed={playback()==="direct"} onClick={()=>setPlayback("direct")}>{L("Напрямую REW","Direct REW")}</button>
            <Show when={isDirty()}><button class="dlg-btn" data-next-action={L("Сохраните изменения проекта","Save project changes")} onClick={()=>void saveProject()}>{L("Сохранить проект","Save project")}</button></Show>
          </div>
          <Show when={playback()==="hqp"}>
            <SweepChooser setup/>
            <PlayerLink setup/>
            <MeasurementTiming/>
          </Show>
        </Show>
        <Show when={n()===5} fallback={<ol><For each={instructions()[n()-1]}>{line=><li>{line}</li>}</For></ol>}>
          <details class="guide-help"><summary>{L("Порядок замеров и ручной режим","Measurement sequence and manual mode")}</summary>
            <ol><For each={instructions()[4]}>{line=><li>{line}</li>}</For></ol>
          </details>
        </Show>
        <Show when={n()<=2}><ProjectFolders plan={n()===1}/></Show>
        <Show when={n()>1}><div class="setup-status">
          <Switch>
            <Match when={n()===2}><BandList/></Match>
            <Match when={n()===7}>{names()}</Match>
            <Match when={n()===3||n()===4}>
              {appState.geometry?.in_wall?L("Встроена в стену","In-wall"):state().dimensions?appState.geometry!.width_mm+" × "+appState.geometry!.height_mm+" mm":L("Размеры не заданы","Dimensions missing")}
              {" · "+L("Центров","Centres")+" "+state().drivers+" · "+L("Микрофон","Mic")+" "+(state().common_mic?"✓":"—")}
              <Show when={n()===4&&adjacent().length}>
                <div>XY · {adjacent().map(p=>"№"+p.from+"–"+p.to+" "+Number(p.planar_mm.toFixed(1))+" mm").join(" · ")}</div>
              </Show>
            </Match>
            <Match when={n()===5||n()===8}>
              <For each={bands()}>{(b,i)=><div>{b.name} · {b.measurement?(state().sources[i()].reference??L("проверить опору","check reference")):L("нет замера","missing")}
                {b.measurement&&!b.measurement.phase?.length?L(" · без фазы"," · no phase"):""}
                {b.settings?.delay_removed?L(" · снята задержка"," · delay removed"):""}</div>}</For>
              <For each={state().warnings}>{s=><div class="studio-warning">{s}</div>}</For>
            </Match>
            <Match when={n()===6}>{L("Полосы с BEM","Bands with BEM")} · {state().bem_bands}/{state().bands}</Match>
            <Match when={n()===9}>{exportSampleRate()} Hz · {exportTaps()} taps
              <Show when={stale().length}><div class="studio-warning">{L("Проверить PEQ","Review PEQ")} · {stale().map(b=>b.name).join(", ")}</div></Show></Match>
            <Match when={n()===10}>{L("Итог проверяется по новому измерению и прослушиванию.","Verify with a new measurement and listening.")}</Match>
          </Switch>
        </div></Show>
        <div class="studio-actions">
          <Show when={n()!==2}><button class="dlg-btn dlg-btn-primary setup-action" data-next-action={n()!==5?actions()[n()-1]:remote()&&(!selected()||agentBusy())?undefined:L("Откройте настройки REW","Open REW setup")+" · "+rewBand()?.name} disabled={computing()||!bands().length||n()===8&&!state().measurements} onClick={act}>{actions()[n()-1]}</button></Show>
          <Show when={[2,4,5,9].includes(n())}><button class="tb-btn" onClick={()=>openMatrixWizard(true)}>{L("Каналы HQPlayer","HQPlayer routing")}</button></Show>
          <Show when={n()===10}><button class="tb-btn" onClick={()=>openRew(first().id,{route:playback(),mode:"manual",sum:true})}>{L("Измерить сумму","Measure sum")}</button></Show>
          <Show when={n()===5}><button class="tb-btn" onClick={()=>openRew(first().id)}>{L("Готовые замеры REW","Import REW traces")}</button><button class="tb-btn" onClick={()=>{close();setActiveBand(first().id);selectSection("measurement");setPlotTab("freq")}}>TXT / FRD</button></Show>
          <Show when={n()===5||n()===6||n()===8}><button class="tb-btn" disabled={computing()} onClick={()=>openRoom(true)}>{L("Комната · FDTD","Room · FDTD")}</button></Show>
          <Show when={n()===8&&state().can_try_joint}><button class="tb-btn" disabled={computing()} onClick={()=>openFit({})}>{L("Только PEQ","PEQ only")}</button></Show>
          <Show when={n()===8||n()===9}><button class="tb-btn" onClick={()=>{close();openFirSettings()}}>FIR…</button></Show>
          <Show when={n()===9}><button class="tb-btn" disabled={!isDirty()} onClick={()=>void saveProject()}>{L("Сохранить","Save")}</button></Show>
        </div>
      </section>
    </div>
    <div class="studio-foot"><button class="dlg-btn" onClick={close}>{L("Закрыть","Close")}</button>
      <div class="studio-actions">
        <button class="dlg-btn" disabled={n()===1} onClick={()=>go(n()-1)}>{L("Назад","Back")}</button>
        <Show when={n()>1&&n()<10}><button class="dlg-btn setup-next" data-next-action={n()===2?L("Сверьте выходы и нажмите «Далее»","Check outputs and continue"):undefined} classList={{"dlg-btn-primary":n()===2}} onClick={()=>go(n()+1)}>{n()===6&&!state().bem_bands?L("Пропустить","Skip"):L("Далее →","Next →")}</button></Show>
      </div></div>
  </Modal>;
}
