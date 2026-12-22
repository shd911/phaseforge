import {playerControl} from "../lib/remote-capture";
import {confirm as ask} from "@tauri-apps/plugin-dialog";
import {createSignal,For,Show} from "solid-js";
import {invoke} from "@tauri-apps/api/core";
import {pickRegisteredMac,registryMac,type Registry} from "../lib/player-link";
import {L} from "../lib/i18n";
import {agentBusy,agentError,agentTime,hostValid,inspectMac,liveProfile,playerMac,playerTarget,
        reportedVolume,selectPlayer,setSshHost,sshHost,type AgentReport,type PlayerTarget} from "../lib/player-link";

import {planning,playlistReady,preparePlaylist,sweepFile} from "../lib/playlist";
import {appState,exportSampleRate} from "../stores/bands";
import {commonWavTiming} from "../lib/hqp-timing";
import {canRecoverMute,checkPackage,currentPackage,verifiedPackage} from "../lib/measurement-package";
import {openMatrixWizard} from "../stores/studio";

const pipelineNotice=()=>L("Закройте окно Matrix Pipeline. Сам HQPlayer оставьте открытым. Если только смотрели настройки, нажмите Cancel.",
  "Close Matrix Pipeline and leave HQPlayer running. If you were only inspecting settings, click Cancel.");
const refreshRequired=()=>!!playerMac()?.report?.refreshRequired;

function masterVolumeNotice(report?:AgentReport|null){
  const level=reportedVolume(report),time=agentTime();
  if(level===undefined||!time)return L("Общая громкость не подтверждена. Проверьте её в HQPlayer.",
    "Master volume unconfirmed. Check it in HQPlayer.");
  const db=String(level).replace("-", "−");
  return L("Общая громкость в "+time+" — "+db.replace(".",",")+" дБ","Master volume at "+time+" was "+db+" dB");
}
const restartTitle=(restore:boolean)=>restore
  ? L("Возврат настроек может включить выходы","Restoring settings may activate outputs")
  : L("Применение пакета перезапустит HQPlayer","Applying the package will restart HQPlayer");
const levelAdvice=()=>L("Убавьте общую громкость. Если возможен щелчок, отключите усилители.",
  "Lower the master volume. If there is a risk of pops, switch off the amplifiers.");
function RestartNotice(p:{restore?:boolean}){
  return <aside class="player-restart-notice" role="note">
    <div><strong>{restartTitle(!!p.restore)}</strong><span>{masterVolumeNotice(playerMac()?.report)}</span></div>
    <div>{p.restore?L("HQPlayer может перезапуститься. ","HQPlayer may restart. "):""}{levelAdvice()}</div>
  </aside>;
}

export async function transact(restore:boolean,onEdit?:()=>void,check?:()=>Promise<void>){
  const mac=playerMac(),pkg=currentPackage(),report=mac?.report;
  if(!mac||!report||agentBusy()||report.refreshRequired)return;
  if(restore?!report.backup:!report.canApply||!pkg||report.folder!==pkg.folder)return;
  const prompt=restore?
    L("Вернуть резервную копию рабочего тракта? Выходы могут стать активными.","Restore the original routing? This may reactivate outputs.")+"\n"+report.backup!.path:
    L("Сохранить рабочие настройки и заменить матрицу на MUTE?","Back up current settings and install the MUTE matrix?")+"\n"+pkg!.names[0]+" · "+pkg!.outputs+L(" выходов"," outputs");
  if(!await ask(mac.name+" · "+mac.user+"\n"+prompt+"\n\n"+masterVolumeNotice(report)+"\n"+levelAdvice()+"\n\n"+pipelineNotice()+"\n"+
      L("Перед перезапуском HQPlayer остановите воспроизведение и очистите очередь.","Stop playback and clear the playlist before restarting HQPlayer."),
      {title:"PhaseForge Studio · HQPlayer",kind:"warning",okLabel:restore?L("Вернуть","Restore"):L("Применить","Apply"),cancelLabel:L("Отмена","Cancel")}))return;
  if(check)await check();
  if(agentBusy()||playerMac()!==mac||(!restore&&currentPackage()?.folder!==pkg?.folder))return;
  onEdit?.();
  await inspectMac(false,restore?{token:mac.token,restore:report.backup!.sha,receipt:pkg?.folder===report.backup!.folder?pkg:undefined}:{receipt:pkg!,apply:report.canApply!});
  return true;
}
function Switches(p:{port?:number;onEdit?:()=>void;setup?:boolean}){
  const [level,setLevel]=createSignal("");
  async function control(action:"volume"|"stop"){
    const mac=playerMac(),pkg=currentPackage(),before=reportedVolume(mac?.report),db=Number(level());
    if(!pkg||!mac)return;
    if(action==="volume"&&!await ask(mac.name+" · "+before+" → "+db+" dB?",{title:"HQPlayer",kind:"warning"}))return;
    if(mac!==playerMac())return;
    setQueueError("");p.onEdit?.();
    try{await playerControl(pkg,action,db,before)}catch(e){setQueueError(String(e))}
  }
  const [queueError,setQueueError]=createSignal("");
  async function prepare(){
    p.onEdit?.();setQueueError("");
    try{
      await preparePlaylist(p.port??4735,prompt=>ask(prompt,{title:"HQPlayer · "+L("Подготовить плейлист","Prepare playlist"),kind:"warning",okLabel:L("Подтвердить","Confirm"),cancelLabel:L("Отмена","Cancel")}));
    }catch(e){setQueueError(e instanceof Error?e.message:String(e))}
  }
  const active=()=>verifiedPackage()?.active;
  const previous=()=>playerMac()?.report?.backup && playerMac()?.report?.backup?.folder!==currentPackage()?.folder;
  const canApply=()=>!!playerMac()?.report?.canApply && playerMac()?.report?.folder===currentPackage()?.folder;
  const ready=()=>!!verifiedPackage();
  const recover=()=>canRecoverMute()&&!previous();
  const change=(i?:number)=>{setQueueError("");p.onEdit?.();void checkPackage(i)};
  return <div class="measurement-controls">
    <Show when={p.setup}><button type="button" class="dlg-btn" disabled={agentBusy()||refreshRequired()} data-next-action={(!currentPackage()&&!previous())?L("Соберите измерительный XML для этого Mac","Build the measurement XML for this Mac"):undefined} onClick={()=>openMatrixWizard(true)}>
      {L("Собрать измерительный XML","Build measurement XML")}</button></Show>
    <Show when={playerMac()?.report?.backup}>{b=><>
      <details class="agent-files"><summary>{L("Резервная копия","Backup")} · {b().matrix}</summary><small class="matrix-folder">{b().path}</small></details>
      <Show when={playerMac()?.report?.comparison}>{c=><small>{c().original?"Original XML":c().identical?"XML · SHA-256 ✓":c().equivalent?"MUTE · "+c().before+" → "+c().after+" · ✓":playerMac()?.report?.comparisonIssue||"XML ? "}</small>}</Show>
      <Show when={b().folder!==currentPackage()?.folder}><div class="studio-warning">{L("На этом Mac осталась предыдущая измерительная матрица. Верните исходные настройки перед применением нового пакета.","A previous measurement matrix is installed. Restore the original settings before applying a new package.")}</div></Show>
      <Show when={!agentBusy()&&!refreshRequired()}>
        <RestartNotice restore/>
        <Show when={previous()}><small>{pipelineNotice()}</small></Show>
      </Show>
      <button type="button" class="dlg-btn guide-safe" disabled={agentBusy()||refreshRequired()} data-next-action={(previous())?L("Проверьте громкость и верните исходные настройки.","Check volume and restore the original settings."):undefined} onClick={()=>void transact(true,p.onEdit)}>{L("Вернуть исходные настройки","Restore original settings")}</button>
    </>}</Show>
    <Show when={playerMac()?.report?.restored}><strong>{L("Возврат подтверждён. Перед воспроизведением проверьте громкость и коммутацию.","Original restored. Check volume and routing before playback.")}</strong></Show>
    <Show when={!agentBusy()&&playerMac()?.report?.problem}><div role="alert" class="studio-warning" data-next-action={!refreshRequired()&&!previous()?L("Устраните причину блокировки перед повторной проверкой","Resolve the reported issue before checking again"):undefined}>{playerMac()?.report?.problem}</div></Show>
    <Show when={currentPackage()} fallback={!previous()&&!refreshRequired()&&!playerMac()?.report?.problem&&<small>{L("На шаге 5 соберите пакет для этого Mac и текущей схемы.","Build a matching package for this Mac in step 5.")}</small>}>{pkg=><>
      <details class="agent-files"><summary>{L("Измерительный пакет","Measurement package")} · {pkg().folder.split("/").at(-1)}</summary>
        <small class="matrix-folder">{pkg().folder}/settings-with-profiles.xml</small>
        <Show when={commonWavTiming(pkg().wavTiming,exportSampleRate(),appState.hqp)} fallback={<p class="studio-warning">{L("Длина защитных WAV не подтверждена. Для сравнения задержек соберите новый пакет.","Protection WAV lengths unconfirmed. Rebuild before comparing delays.")}</p>}>
          {t=><small>{L("Полосы и опора","Bands and reference")} · {t().taps} {L("отсчётов","samples")} · {t().rateHz} Hz</small>}
        </Show></details>
      <div class="player-choices">
        <button type="button" class="dlg-btn" disabled={agentBusy()||refreshRequired()} data-next-action={(!ready()&&!recover()&&!canApply()&&!previous())?L("Проверьте пакет на Mac с HQPlayer","Verify the package on the HQPlayer Mac"):undefined} onClick={()=>change()}>{L("Проверить пакет","Check package")}</button>
        <Show when={!agentBusy()&&playerMac()?.report?.synced&&playerMac()?.report?.folder===pkg().folder}>
          <span>{L("XML и ФВЧ совпадают","XML and filters verified")} · {playerMac()?.report?.loaded?L("профили загружены","profiles loaded"):playerMac()?.report?.canApply?L("готово к применению","ready to apply"):L("загрузка профилей не подтверждена","profiles unconfirmed")}</span>
          <Show when={playerMac()?.report?.canApply&&!refreshRequired()}>
            <RestartNotice/>
            <small>{pipelineNotice()}</small>
            <button type="button" class="dlg-btn dlg-btn-primary" data-next-action={L("Проверьте громкость и примените пакет","Check volume and apply the package")} onClick={()=>void transact(false,p.onEdit)}>{L("Применить на ","Apply on ")}{playerMac()?.name}</button>
            <small>{L("Агент сохранит копию настроек, добавит профили и выберет MUTE.","Backs up settings, adds profiles and selects MUTE.")}</small>
          </Show>
        </Show>
      </div>

      <Show when={recover()}><div class="studio-warning" role="alert">
        {L("HQPlayer не назвал активный профиль. Закройте Matrix Pipeline, проверьте громкость и нажмите MUTE. До подтверждения по API полосы заблокированы.",
           "HQPlayer returned no active profile. Close Matrix Pipeline, check volume and click MUTE. Bands stay locked until API confirmation.")}
      </div></Show>
      <div class="player-choices">
        <button type="button" class="dlg-btn" disabled={agentBusy()} onClick={()=>void control("stop")}>Stop HQPlayer</button>
        <Show when={ready()&&active()===pkg().names[0]}>
          <label>Master · dB <input type="number" min="-100" max="-1" value={level()} onInput={e=>setLevel(e.currentTarget.value)}/></label>
          <button type="button" class="dlg-btn" disabled={agentBusy()||!level()||Number(level())< -100||Number(level())> -1} onClick={()=>void control("volume")}>{L("Задать уровень","Set level")}</button>
        </Show>
      </div>
      <Show when={sweepFile()}>{s=><div class="player-choices">
        <button type="button" class="dlg-btn" disabled={!ready()||planning()} data-next-action={ready()&&!playlistReady()&&active()===pkg().names[0]?L("Проверьте свип в очереди","Check sweep in playlist"):undefined} onClick={()=>void prepare()}>
          {planning()?L("Сверяю WAV…","Checking WAV…"):L("Подготовить плейлист","Prepare playlist")}</button>
        <small>{playerMac()?.name} · {playlistReady()?L("Сверено · ","Verified · "):L("Нужен один WAV · ","Expected one WAV · ")}{s().name} · {s().rate} Hz · {s().sweep}</small>
        <Show when={playerMac()?.report?.queueProblem||queueError()}><div role="alert" class="studio-warning">{playerMac()?.report?.queueProblem||queueError()}</div></Show>
      </div>}</Show>
      <div data-next-action={(ready()&&active()===pkg().names[0]&&(!sweepFile()||playlistReady()))?L("MUTE подтверждён. Проверьте громкость и выберите полосу","MUTE confirmed. Check volume and select a band"):undefined} class="player-choices">
        <button type="button" class="dlg-btn mute-button" disabled={!ready()&&!recover()}
          data-next-action={recover()?L("Закройте Matrix Pipeline и нажмите «Подтвердить MUTE»","Close Matrix Pipeline and confirm MUTE"):undefined}
          aria-pressed={active()===pkg().names[0]} onClick={()=>change(0)}>{recover()?L("Подтвердить MUTE · −200 дБ","Confirm MUTE · −200 dB"):"MUTE · −200 dB"}</button>
        <For each={appState.hqp?.rows}>{(row,i)=>
          <button type="button" class="dlg-btn" disabled={!ready()||!pkg().names.includes(active()??"")}
            aria-pressed={active()===pkg().names[i()+1]} onClick={()=>change(i()+1)}>
            {row.label} · {appState.hqp?.side} → {pkg().channels[i()]?.join(", ")}</button>}
        </For>
      </div>
      <Show when={agentBusy()}><small role="status">{L("Дождитесь ответа агента. Не запускайте свип.","Wait for the agent before sweeping.")}</small></Show>
      <Show when={!agentBusy()&&!recover()&&!playerMac()?.report?.problem&&!playerMac()?.report?.restored}><small>{ready()&&active()===pkg().names[0]?L("Перед первым свипом проверьте выходы и защиту. При сомнениях отключите усилители.","Check outputs and protection before the first sweep. If in doubt, switch off the amplifiers.") :
        ready()&&pkg().names.includes(active()??"")?L("Подтверждено по API. Опора → ","Confirmed via API. Reference → ")+pkg().reference:
        L("Перед применением остановите HQPlayer и очистите очередь. Дождитесь подтверждения MUTE.","Stop playback, clear the queue and wait for MUTE confirmation.")}</small></Show>
    </>}</Show>
  </div>;
}

function Readout(p:{report:AgentReport}){
  const r=()=>p.report;
  const state=()=>({"0":L("Остановлен","Stopped"),"1":L("Пауза","Paused"),"2":L("Идёт воспроизведение","Playing"),"3":L("Остановка","Stopping")} as Record<string,string>)[r().Status?.state??""]??"—";
  return <div class="link-report">
    <div>{L("Агент","Agent")} {r().build} · {agentTime()}</div>
    <Show when={r().Status} fallback={!r().problem&&<div class="studio-warning">{L("HQPlayer не ответил на этом Mac. Проверьте, запущен ли плеер.","No response from HQPlayer on this Mac. Check that the player is running.")}</div>}>
      {s=><>
        <strong>{r().GetInfo?.product||"HQPlayer"} {r().GetInfo?.version} · {state()}</strong>
        <div>{masterVolumeNotice(r())}</div>
        <div>{L("Поток","Stream")} · {s().active_channels||"—"} {L("кан.","ch")} · {s().active_rate||"—"} Hz</div>
        <div>{L("Профиль по API","Live profile")} · {(!r().problem&&liveProfile(r()))||L("не подтверждён","unconfirmed")}</div>
      </>}
    </Show>
    <Show when={r().playlist}>{items=><div>
      {L("Плейлист","Playlist")} · {items().length} · {agentTime()}
      <small> · {L("повтор","repeat")} {r().Status?.repeat??"—"} · {L("случайно","random")} {r().Status?.random??"—"}</small>
      <For each={items()}>{item=><div>{item.index} · {item.name} · {item.rateHz||"—"} Hz</div>}</For>
    </div>}</Show>
    <Show when={r().lastPlayback}>{b=><details>
      <summary>{L("Прошлое воспроизведение","Previous playback")} · {b().startedLocal}</summary>
      <div>{b().format?.encoding} · {b().format?.rateHz??"—"} Hz · {b().format?.bits??"—"} bit · {b().format?.channels??"—"} ch</div>
      <For each={Object.entries(b().gainsDb)}>{([ch,gain])=><div>{ch} · {gain} dB · {b().filters[ch]??"—"}</div>}</For>
    </details>}</Show>
    <Show when={r().saved} fallback={!r().problem&&<div>{L("Сохранённая матрица недоступна.","Saved matrix unavailable.")}</div>}>{s=><>
      <div>{L("В файле настроек","Saved settings")} · {s().matrix||"—"} · {s().channels||"—"} {L("кан.","ch")}{s().enabled?"":L(" · выключена"," · disabled")}</div>
      <Show when={s().enabled&&s().unprocessed.length>0}><div class="studio-warning">{L("Выходы без обработки в файле","Outputs without processing in file")} · {s().unprocessed.join(", ")}</div></Show>
    </>}</Show>
  </div>;
}

export default function PlayerLink(p:{port?:number;onChange?:()=>void;onEdit?:()=>void;setup?:boolean}){
  const [picked,markPicked]=createSignal(playerTarget()!=="external");
  const [registry,list]=createSignal<Registry>(), [reading,loading]=createSignal(false);
  const [inventoryError,reportError]=createSignal("");
  async function readInventory(){
    loading(true);reportError("");
    try{
      const r=await invoke<Registry>("player_registry");
      list(r);
    }catch(e){reportError(String(e));list(undefined)}
    finally{loading(false)}
  }
  function pick(t:PlayerTarget){markPicked(true);if(!agentBusy()&&playerTarget()!==t){selectPlayer(t);p.onChange?.()}}
  return <div class="player-link">
    <div data-next-action={(!picked())?L("Укажите, где работает HQPlayer","Choose where HQPlayer runs"):undefined} class="player-choices" role="group" aria-label="HQPlayer">
      <strong>HQPlayer</strong>
      <For each={["external","local","remote"] as const}>{t=>
        <button type="button" disabled={agentBusy()} class="tb-btn" aria-pressed={playerTarget()===t} onClick={()=>pick(t)}>
          {t==="external"?L("Вручную","Manual"):t==="local"?L("Этот Mac","This Mac"):L("Другой Mac","Other Mac")}
        </button>}
      </For>
    </div>
    <Show when={playerTarget()==="external"}><small>{L("Плеером управляете вы. FF не подключается к HQPlayer.","You control playback. Studio does not contact HQPlayer.")}</small></Show>
    <Show when={playerTarget()==="local"}><small>{L("HQPlayer на этом компьютере · 127.0.0.1:4321. Автозапуск выбирается отдельно.","HQPlayer on this computer · 127.0.0.1:4321. Automatic start is a separate choice.")}</small></Show>
    <Show when={playerTarget()==="remote"}>
      <div class="player-choices">
        <button type="button" class="tb-btn" data-next-action={(!sshHost()&&!registry()&&!inventoryError()&&!registryMac()?.reason)?L("Выберите Mac из реестра или введите SSH","Choose a registered Mac or enter SSH"):undefined} disabled={agentBusy()||reading()} onClick={()=>void readInventory()}>
          {reading()?L("Читаю реестр…","Reading…"):L("Из реестра Mac…","Mac registry…")}</button>
        <Show when={registryMac()}>{m=><small>{m().name} · {m().host} · {m().ip} · {m().user}</small>}</Show>
        <Show when={inventoryError()}><small role="alert">{inventoryError()}</small></Show>
      </div>
      <Show when={registry()}>{inv=><div class="mac-inventory">
        <label>{L("Реестр Mac","Mac registry")} · {inv().stamp}
          <select data-next-action={L("Выберите компьютер с плеером","Choose the player computer")} disabled={agentBusy()} aria-label={L("Mac с HQPlayer","HQPlayer Mac")} onChange={e=>{
            const id=e.currentTarget.value;
            if(id==="")return;
            pickRegisteredMac(inv().rows[Number(id)]);p.onEdit?.();list(undefined);
          }}>
            <option value="">{L("Выберите компьютер","Choose a Mac")}</option>
            <For each={inv().rows}>{(m,i)=><option value={String(i())}>
              {m.name} · {m.host} · {m.ip} · {m.user} · {m.alias??m.reason}
            </option>}</For>
          </select>
        </label>
        <small>{L("Локальный список. Для подключения нажмите «Проверить Mac».","Local list. Click Check Mac to connect.")}</small>
      </div>}</Show>
      <Show when={registryMac()?.reason}><small class="studio-warning">{registryMac()?.reason}</small></Show>
      <div class="player-host">
        <label>SSH <input data-next-action={(!hostValid())?L("Укажите профиль SSH","Enter an SSH destination"):undefined} value={sshHost()} spellcheck={false} disabled={agentBusy()} maxLength={180}
          placeholder={L("имя SSH или user@mac.local","SSH alias or user@mac.local")}
          onInput={e=>{setSshHost(e.currentTarget.value);p.onEdit?.()}}/></label>
        <button type="button" class="dlg-btn" data-next-action={refreshRequired()?L("Проверьте HQPlayer и нажмите «Обновить»","Check HQPlayer and click Refresh"):(!playerMac())?L("Проверьте выбранный Mac","Check the selected Mac"):undefined} disabled={!hostValid()||agentBusy()} onClick={()=>{p.onEdit?.();void inspectMac()}}>
          {agentBusy()?L("Проверка…","Checking…"):playerMac()?L("Обновить","Refresh"):L("Проверить Mac","Check Mac")}</button>
      </div>
      <div aria-live="polite">
        <Show when={agentError()}><div class="studio-warning">{agentError()}</div></Show>
        <Show when={playerMac()} fallback={<small>{L("Нужно настроенное SSH-подключение по ключу. Проверка не устанавливает агент.","Requires an existing SSH connection with a key. Checking does not install the agent.")}</small>}>
          {m=><><strong>{m().name} · {m().user} · macOS {m().os} · {m().cpu}</strong>
            <Show when={m().report} fallback={<div class="player-install">
              <small>{L("Установите агент b173 в папку пользователя. Запуск только по запросу, без фоновой службы.","The agent runs on demand from the user folder. No background service.")}</small>
              <button type="button" class="dlg-btn dlg-btn-primary" disabled={agentBusy()} data-next-action={L("Сверьте имя и пользователя. Установите агент b173.","Check the Mac and user. Install agent b173.")} onClick={()=>void inspectMac(true)}>
                {L("Установить агент на ","Install agent on ")}{m().name}</button>
            </div>}>{r=><><Readout report={r()}/><Show when={r().home}><Switches port={p.port} onEdit={p.onEdit} setup={p.setup}/></Show></>}</Show>
          </>}
        </Show>
      </div>
      <small>{L("Агент b173 применяет настройки и переключает профили только по команде. Изменение общей громкости доступно в MUTE.","Agent b173 changes settings and profiles on demand only. Adjust master volume in MUTE.")}</small>
    </Show>
  </div>;
}
