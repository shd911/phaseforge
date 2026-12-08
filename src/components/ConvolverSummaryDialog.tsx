import { createEffect, createSignal, For, onCleanup, Show } from "solid-js";
import Modal from "./Modal";
import {
  appState,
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
import { peqStale } from "../stores/peq-optimize";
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

export function openConvolverSummary() {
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
    setLoading(true);
    setError(null);
    setSavedDir(null);
    evalTimer = setTimeout(() => {
      evalTimer = null;
      if (gen !== evalGen || !visible()) return;
      void computeConvolverSummary(appState.bands as BandState[], { staleOf: peqStale })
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
    const staleNames = appState.bands
      .filter((b) => b.targetEnabled && peqStale(b))
      .map((b) => b.name);
    if (staleNames.length > 0) {
      const proceed = await showStaleConfirmDialog(staleNames);
      if (!proceed) return;
    }
    setExporting(true);
    setError(null);
    try {
      const res = await exportAllBandsWav(appState.bands as BandState[], { staleOf: peqStale });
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
        onEscape={closeConvolverSummary}
      >
        <div class="conv-dlg-header">
          <div>
            <div class="pn-title" id="conv-dlg-title" style={{ "margin-bottom": "4px" }}>
              {L("Сводка для конвольвера и пакетный экспорт WAV", "Convolver summary & batch WAV export")}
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
            onClick={openFirSettings}
            title={L("Изменить частоту дискретизации, длину фильтра или окно", "Change sample rate, taps, or window")}
          >{L("Формат FIR…", "FIR format…")}</button>
        </div>

        <div class="conv-dlg-note">
          {L(
            "В каждый WAV уже записана индивидуальная нормировка под 0 дБ и полярность полосы (NOR / _INV). Межполосный уровень (дБ) и суммарную задержку (мс) задайте в конвольвере (HQPlayer, CamillaDSP, Roon).",
            "Each WAV already carries its 0 dB peak normalization and band polarity (NOR / _INV). Enter the inter-band Host Gain (dB) and total Convolver Delay (ms) in your convolver (HQPlayer, CamillaDSP, Roon).",
          )}
        </div>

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
          <div class="conv-dlg-loading">{L("Расчёт FIR для всех полос…", "Evaluating FIR for all bands…")}</div>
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
                    <thead>
                      <tr>
                        <th>{L("Полоса", "Band")}</th>
                        <th>{L("Файл WAV", "WAV file")}</th>
                        <th>{L("Уровень в хосте", "Host gain")}</th>
                        <th>{L("Задержка в конвольвер", "Convolver delay")}</th>
                        <th>{L("Полярность", "Polarity")}</th>
                        <th>{L("Маршрут", "Route")}</th>
                        <th>{L("Фон до пика", "Pre-peak floor")}</th>
                        <th>{L("Ошибка АЧХ", "Mag error")}</th>
                        <th>{L("Статус", "Status")}</th>
                      </tr>
                    </thead>
                    <tbody>
                      <For each={s().rows}>
                        {(row) => (
                          <tr>
                            <td>
                              <button
                                type="button"
                                class="conv-band-link"
                                onClick={() => jumpToBandExport(row)}
                                title={L("Открыть вкладку Export этой полосы", "Open this band's Export tab")}
                              >
                                <span class="ss-dot" style={{ background: row.bandColor }} />
                                <span>{row.bandName}</span>
                              </button>
                            </td>
                            <td class="conv-mono conv-file" title={row.savedPath ?? row.fileName}>
                              {row.savedPath ? "✓ " : ""}{row.fileName}
                            </td>
                            <td class="conv-mono conv-strong">{fmtSignedDb(row.hostLevelDb)}</td>
                            <td
                              class="conv-mono conv-strong"
                              title={row.shortfallDelayMs >= 0.01
                                ? L(
                                    `Выравнивание ${row.alignmentDelayMs.toFixed(2)} мс + компенсация хвоста WAV ${row.shortfallDelayMs.toFixed(2)} мс`,
                                    `Alignment ${row.alignmentDelayMs.toFixed(2)} ms + WAV tail shortfall ${row.shortfallDelayMs.toFixed(2)} ms`,
                                  )
                                : L("Задержка выравнивания полосы для ввода в конвольвер", "Band alignment delay to enter in the convolver")}
                            >
                              {row.convolverDelayMs.toFixed(2)} {L("мс", "ms")}
                              <Show when={row.shortfallDelayMs >= 0.01}>
                                <span class="conv-shortfall"> (+{row.shortfallDelayMs.toFixed(2)})</span>
                              </Show>
                            </td>
                            <td class="conv-mono">
                              <span class={row.invertedInWav ? "conv-inv-tag" : "conv-nor-tag"}>
                                {row.invertedInWav ? L("INV в WAV", "INV in WAV") : "NOR"}
                              </span>
                            </td>
                            <td class="conv-mono conv-muted" title={localizePhaseLabel(row.phaseLabel)}>
                              {row.routeLabel} · {localizePhaseLabel(row.phaseLabel)}
                            </td>
                            <td class="conv-mono" style={{ color: floorColor(row.floorDb) }}>
                              {fmtFloor(row.floorDb)}
                            </td>
                            <td class="conv-mono" style={{ color: errColor(row.maxMagErrDb) }}>
                              {row.maxMagErrDb.toFixed(2)} {L("дБ", "dB")}
                            </td>
                            <td>
                              <Show when={row.warnings.length > 0} fallback={<span class="conv-ok">OK</span>}>
                                <span class="conv-warn" title={row.warnings.join("\n")}>
                                  ⚠ {row.warnings.length}
                                </span>
                              </Show>
                            </td>
                          </tr>
                        )}
                      </For>
                    </tbody>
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
            <button type="button" class="dlg-btn" onClick={closeConvolverSummary}>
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
                : L("Экспортировать все WAV в папку…", "Export all WAVs to folder…")}
            </button>
          </div>
        </div>
      </Modal>
    </Show>
  );
}
