import { createEffect, createSignal, For, onCleanup, Show } from "solid-js";
import Modal from "./Modal";
import {
  appState, activeBand,
  bandsVersion,
  exportSampleRate,
  exportTaps,
  exportWindow,
  firIterations,
  firFreqWeighting,
  firMaxBoost,
  firNoiseFloor,
  firNarrowbandLimit,
  firNbSmoothingOct,
  firNbMaxExcess,
  setActiveBand,
  setPlotTab,
  type BandState,
} from "../stores/bands";
import PeqChangeList from "./PeqChangeList";
import { peqStale, peqWarning } from "../stores/peq-optimize";
import {
  computeConvolverSummary,
  exportAllBandsWav,
  formatConvolverSummaryMarkdown,
  type ConvolverBandRow,
  type ConvolverSummary,
} from "../lib/fir-export";
import { FLOOR_BAD_DB, FLOOR_GOOD_DB, localizePhaseLabel } from "../lib/export-metrics";
import { STATUS_BAD, STATUS_GOOD, STATUS_WARN } from "../lib/plot-helpers";
import { projectName } from "../lib/project-io";
import { openFirSettings } from "./FirSettingsDialog";
import { showStaleConfirmDialog } from "./StalePeqExportDialog";
import { L, lang, plural } from "../lib/i18n";

const [visible, setVisible] = createSignal(false);

const [single, setSingle]=createSignal(false);
const scope=()=>appState.bands.filter(b=>!single()||b.id===appState.activeBandId);
export function openConvolverSummary(one=false) {
  setSingle(one&&!!activeBand());
  setVisible(true);
}
function closeConvolverSummary() {
  setVisible(false);
}

export default function ConvolverSummaryDialog() {
  const [loading, setLoading] = createSignal(false);
  const [exporting, setExporting] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [summary, setSummary] = createSignal<ConvolverSummary | null>(null);
  const [savedDir, setSavedDir] = createSignal<string | null>(null);
  const [copied, setCopied] = createSignal(false);
  let evalGen = 0;
  let evalTimer: ReturnType<typeof setTimeout> | null = null;
  onCleanup(() => { if (evalTimer) clearTimeout(evalTimer); });

  createEffect(() => {
    if (!visible()) return;
    // Track project FIR format, synthesis settings, language & band changes while dialog is open
    void exportSampleRate();
    void exportTaps();
    void exportWindow();
    void firIterations();
    void firFreqWeighting();
    void firMaxBoost();
    void firNoiseFloor();
    void firNarrowbandLimit();
    void firNbSmoothingOct();
    void firNbMaxExcess();
    void bandsVersion();
    void lang();

    if (evalTimer) clearTimeout(evalTimer);
    const gen = ++evalGen;
    const selected=scope();
    setSummary(null);setCopied(false);
    setLoading(true);
    setError(null);
    setSavedDir(null);
    evalTimer = setTimeout(() => {
      evalTimer = null;
      if (gen !== evalGen || !visible()) return;
      void computeConvolverSummary(selected, { staleOf: peqWarning })
        .then((res) => {
          if (gen !== evalGen) return;
          setSummary(res);
        })
        .catch((e) => {
          if (gen !== evalGen) return;
          setError(String(e));
        })
        .finally(() => {
          if (gen === evalGen) setLoading(false);
        });
    }, 80);
  });

  async function handleExportAll() {
    if (exporting()) return;
    const changed = scope().filter((b) => b.targetEnabled && peqStale(b));
    if (changed.length > 0) {
      const proceed = await showStaleConfirmDialog(changed);
      if (!proceed) return;
    }
    setExporting(true);
    setError(null);
    try {
      const res = await exportAllBandsWav(scope(), { staleOf: peqWarning });
      if (res) {
        setSummary(res.summary);
        setSavedDir(res.dir);
      }
    } catch (e) {
      console.error("Batch WAV export failed:", e);
      setError(String(e));
    } finally {
      setExporting(false);
    }
  }

  async function handleCopyTable() {
    const s = summary();
    if (!s) return;
    const text = formatConvolverSummaryMarkdown(s, projectName());
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand("copy");
        ta.remove();
        if (!ok) throw new Error("execCommand copy failed");
      }
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (e) {
      console.warn("Clipboard copy failed:", e);
      setError(L("Не удалось скопировать сводку в буфер обмена", "Failed to copy summary to clipboard"));
    }
  }

  const fmtSignedDb = (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(1).replace("-", "−")} ${L("дБ", "dB")}`;
  const fmtFloor = (f: number | null) => {
    if (f == null) return "—";
    if (f <= -150) return `≤ −150 ${L("дБ", "dB")}`;
    return `${f.toFixed(0).replace("-", "−")} ${L("дБ", "dB")}`;
  };
  const floorColor = (f: number | null) => {
    if (f == null) return STATUS_WARN;
    return f <= FLOOR_GOOD_DB ? STATUS_GOOD : f <= FLOOR_BAD_DB ? STATUS_WARN : STATUS_BAD;
  };
  const errColor = (err: number) => (err <= 0.5 ? STATUS_GOOD : err <= 1.5 ? STATUS_WARN : STATUS_BAD);

  function jumpToBandExport(row: ConvolverBandRow) {
    setActiveBand(row.bandId);
    setPlotTab("export");
    closeConvolverSummary();
  }

  return (
    <Show when={visible()}>
      <Modal
        overlayClass="pn-overlay"
        dialogClass="pn-dialog conv-dlg"
        dialogStyle={{ "min-width": "760px", "max-width": "min(1060px, 95vw)" }}
        titleId="conv-dlg-title"
        onEscape={()=>{if(!exporting())closeConvolverSummary()}}
      >
        <div class="conv-dlg-header">
          <div>
            <div class="pn-title" id="conv-dlg-title" style={{ "margin-bottom": "4px" }}>
              {L("Экспорт WAV", "WAV export")}
            </div>
            <Show when={summary()}>
              {(s) => (
                <div class="conv-dlg-meta">
                  <span>{s().sampleRate / 1000} {L("кГц", "kHz")}</span>
                  <span>·</span>
                  <span>{s().taps} {plural(s().taps, ["отсчёт", "отсчёта", "отсчётов"], ["tap", "taps"])}</span>
                  <span>·</span>
                  <span>{s().windowName}</span>
                  <span>·</span>
                  <span>
                    {s().rows.length} {plural(s().rows.length, ["активная полоса", "активные полосы", "активных полос"], ["active band", "active bands"])}
                  </span>
                </div>
              )}
            </Show>
          </div>
          <button
            type="button"
            class="tb-btn tb-btn-sm"
            disabled={exporting()} onClick={openFirSettings}
            title={L("Изменить частоту дискретизации, длину фильтра или окно", "Change sample rate, taps, or window")}
          >{L("Формат FIR…", "FIR format…")}</button>
        </div>

        <Show when={activeBand()}>
          <div class="studio-actions">
            <button class="tb-btn" classList={{active:single()}} disabled={exporting()} onClick={()=>setSingle(true)}>{activeBand()?.name}</button>
            <button class="tb-btn" classList={{active:!single()}} disabled={exporting()} onClick={()=>setSingle(false)}>{L("Все полосы","All bands")}</button>
          </div>
        </Show>
        <div class="conv-dlg-note">
          {L(
            "WAV уже содержит полярность и индивидуальную нормировку. В хосте задайте задержки. Уровни взяты из целей, проверьте баланс каналов по замеру.",
            "Polarity and individual normalization are in the WAV. Enter delays in the host. Gains are target values. Verify levels by measurement.",
          )}
        </div>

        <For each={scope().filter(b=>b.targetEnabled)}>{b=><PeqChangeList band={b} named />}</For>
        <Show when={savedDir()}>
          {(dir) => (
            <div class="conv-dlg-saved">
              ✓ {L("Файлы WAV сохранены в папку:", "WAV files saved to folder:")} <code>{dir()}</code>
            </div>
          )}
        </Show>

        <Show when={error()}>
          {(err) => <div class="align-error" style={{ "margin-bottom": "var(--space-md)" }}>{err()}</div>}
        </Show>

        <Show when={loading() && !summary()}>
          <div class="conv-dlg-loading">{L("Расчёт FIR…", "Evaluating FIR…")}</div>
        </Show>

        <Show when={summary()}>
          {(s) => (
            <>
              <Show when={s().rows.length === 0}>
                <div class="meas-empty-card" style={{ margin: "var(--space-md) 0" }}>
                  {L("Ни у одной полосы не включена цель. Включите «Цель» хотя бы на одной полосе.", "No band has its Target enabled. Enable Target on at least one band.")}
                </div>
              </Show>

              <Show when={s().rows.length > 0}>
                <div class="conv-table-wrap">
                  <table class="conv-table">
                    <thead><tr>
                      <th>{L("Полоса и файл","Band and file")}</th>
                      <th>{L("Хост","Host gain")}</th><th>{L("Итого в хост","Total delay")}</th>
                      <th>{L("Полярность WAV","WAV polarity")}</th><th>{L("Контроль","Checks")}</th>
                    </tr></thead>
                    <tbody><For each={s().rows}>{row=>{
                      const [details,toggle]=createSignal(false);
                      return <>
                        <tr>
                          <td><button class="conv-band-link" disabled={exporting()} onClick={()=>jumpToBandExport(row)}><span class="ss-dot" style={{background:row.bandColor}}/>{row.bandName} ›</button>
                          <div class="studio-file" title={row.savedPath??row.fileName}>{row.fileName}</div></td>
                          <td class="conv-mono conv-strong">{fmtSignedDb(row.hostLevelDb)}</td>
                          <td class="conv-mono conv-strong">{row.convolverDelayMs.toFixed(3)} {L("мс","ms")}{row.shortfallDelayMs>=.0005?" *":""}</td>
                          <td>{row.invertedInWav?"INV":"NOR"}</td>
                          <td><button class="tb-btn" classList={{"studio-warning":!!row.warnings.length||row.maxMagErrDb>1.5||row.floorDb==null||row.floorDb>FLOOR_BAD_DB}} aria-expanded={details()} onClick={()=>toggle(!details())}>
                            {row.warnings.length?"⚠ "+row.warnings.length:L("Детали","Details")} {details()?"▴":"▾"}</button></td>
                        </tr>
                        <Show when={details()}>
                          <tr><td colspan={5}><div class="studio-details">
                            {row.routeLabel} · {localizePhaseLabel(row.phaseLabel)} · {L("Нормировка","Normalization")} {fmtSignedDb(row.fileNormDb)}
                            <span style={{color:floorColor(row.floorDb)}}>{L("Фон до пика","Pre-floor")} {fmtFloor(row.floorDb)}</span>
                            <span style={{color:errColor(row.maxMagErrDb)}}>{L("Ошибка АЧХ","Magnitude error")} {row.maxMagErrDb.toFixed(3)} dB</span>
                            <span>{L("Задержка + компенсация хвоста","Delay + tail compensation")} {row.alignmentDelayMs.toFixed(3)} + {row.shortfallDelayMs.toFixed(3)} ms</span>
                            <For each={row.warnings}>{w=><div class="studio-warning">{w}</div>}</For>
                          </div></td></tr>
                        </Show>
                      </>
                    }}</For></tbody>
                  </table>
                </div>
              </Show>

              <Show when={s().skippedBandNames.length > 0}>
                <div class="conv-skipped">
                  {L("Пропущены (цель выключена): ", "Skipped (target off): ")}{s().skippedBandNames.join(", ")}
                </div>
              </Show>
            </>
          )}
        </Show>

        <div class="conv-dlg-footer">
          <button
            type="button"
            class="dlg-btn"
            disabled={!summary() || (summary()?.rows.length ?? 0) === 0}
            onClick={handleCopyTable}
            title={L("Скопировать сводную таблицу в формате Markdown", "Copy summary table as Markdown")}
          >
            {copied() ? L("Скопировано ✓", "Copied ✓") : L("Копировать таблицу", "Copy table")}
          </button>
          <div class="conv-dlg-footer-right">
            <button type="button" class="dlg-btn" disabled={exporting()} onClick={closeConvolverSummary}>
              {L("Закрыть", "Close")}
            </button>
            <button
              type="button"
              class="dlg-btn dlg-btn-primary"
              disabled={exporting() || loading() || !summary() || (summary()?.rows.length ?? 0) === 0}
              onClick={handleExportAll}
            >
              {exporting()
                ? L("Экспорт…", "Exporting…")
                : L(`Сохранить ${summary()?.rows.length??0} WAV…`, `Save ${summary()?.rows.length??0} WAV…`)}
            </button>
          </div>
        </div>
      </Modal>
    </Show>
  );
}
