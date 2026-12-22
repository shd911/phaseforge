import { createSignal, createEffect, createMemo, onCleanup, untrack, Show } from "solid-js";
import PeqChangeList from "./PeqChangeList";
import { section, selectSection, openFit, openRew } from "../stores/studio";
import { historyGroup, separateHistoryEdits } from "../stores/history";
import { rewStamp } from "../lib/rew";
import { ask as askClear } from "@tauri-apps/plugin-dialog";
import { unwrap } from "solid-js/store";
import type { FilterType, FilterConfig, ShelfConfig, PeqBand, PeqFilterType } from "../lib/types";
import { hasNestableRun, isNestedCrossoverMode, type NestedCrossoverMode } from "../lib/nested-crossovers";
import NumberInput from "./NumberInput";
import { cloneFilterConfig, complementPartnerOk, measurementKey, F_MIN_WORK, F_MAX_WORK } from "../lib/types";
import {
  activeBand,
  appState,
  toggleBandTarget,
  toggleBandInverted,
  toggleBandLinked,
  isBandLinkedFromPrev,
  setBandPreset,
  presetOfTarget,
  setBandReferenceLevel,
  setBandTilt,
  setBandLowShelf,
  setBandHighShelf,
  setBandHighPass,
  setBandLowPass,
  clearBandMeasurement,
  exportSampleRate,
  exportTaps,
  exportHybridPhase,
  nestedCrossovers, nestedCrossoversMode, preRingPeakSpl,
  setNestedCrossovers, setNestedCrossoversMode,
  selectedPeqIdx,
  setSelectedPeqIdx,
  addPeqBand,
  updatePeqBand,
  commitPeqBand,
  removePeqBand,
  addExclusionZone,
  removeExclusionZone,
  updateExclusionZone,
  peqDragging, setPeqDragging, beginInteraction, commitInteraction,
} from "../stores/bands";
import {
  handleImportMeasurement,
  setShowMergeDialog,
  openOrRunBandAnalysis,
  toggleBandMeasurementDelay,
} from "../lib/measurement-actions";
import { attachFieldWheel } from "../lib/wheel-step";
import { driverName } from "../lib/fir-export";
import type { PresetName } from "../stores/bands";
import { CORRECTED_COLOR } from "../lib/plot-helpers";
import {
  orderToSlope, slopeToOrder, availableSlopes, clampNum,
  FILTER_TYPE_ORDER, FILTER_TYPE_LABEL, CUSTOM_Q_MIN, CUSTOM_Q_MAX, GAUSS_M_MIN, GAUSS_M_MAX, customQHint,
} from "../lib/slope";
import {
  tolerance, setTolerance,
  maxBands, setMaxBands,
  gainRegularization, setGainRegularization,
  peqFloor, setPeqFloor,
  peqSmoothFit, setPeqSmoothFit,
  peqBoostFloor, setPeqBoostFloor,
  peqRangeMode, setPeqRangeMode,
  peqDirectLow, setPeqDirectLow,
  peqDirectHigh, setPeqDirectHigh,
  computing, peqError, maxErr, iters,
  peqRangeFor, formatFreq,
  handleClearPeq, peqStale,
} from "../stores/peq-optimize";
import { showToast } from "../lib/toast";
import { L, plural } from "../lib/i18n";
import { qWarnAt, peqNetVerdict, type NetDecay, type NetRingVerdict } from "../lib/peq-quality";
import { isLinkwitz, linkwitzDefaults, linkwitzTargetHz } from "../lib/linkwitz";
import { openHighQPopup } from "./HighQWarningPopup";
import { invoke } from "@tauri-apps/api/core";
import { save } from "@tauri-apps/plugin-dialog";
import { projectDir, sanitize } from "../lib/project-io";
import { type SectionRing, ringWarning, ringLabel, ringTitle, ringTooLong as ringTooLongFor, preRingMargin, preRingLabel, preRingTitle } from "../lib/section-ring";

const LT_TITLE = () => L("Трансформация Линквица (ЗЯ): Гц — f0 ящика, Q — его Qtc, дБ — подъём НЧ. Теоретическая правка по предполагаемому спаду 12 дБ/окт; оптимизатор её сохраняет и подгоняет остальное вокруг неё.",
  "Linkwitz transform (sealed box): Hz — box f0, Q — its Qtc, dB — LF boost. Theoretical, assumes a 12 dB/oct roll-off; the optimizer keeps it and fits the rest around it.");

function rejectPeqInput(el: HTMLInputElement, shown: string, hint: string) {
  el.value = shown;
  showToast(hint, "warn");
}

const PEQ_Q_MIN = 0.1;
const PEQ_Q_MAX = 20;
const peqGainLimits = () => (exportHybridPhase() ? { lo: -60, hi: 60 } : { lo: -18, hi: 6 });
const fmtSigned = (v: number) => (v > 0 ? `+${v}` : `${v}`).replace("-", "−");
const peqGainHint = () => { const l = peqGainLimits(); return L(`Усиление PEQ: ${fmtSigned(l.lo)}…${fmtSigned(l.hi)} дБ`, `PEQ gain: ${fmtSigned(l.lo)}…${fmtSigned(l.hi)} dB`); };
const PEQ_FREQ_HINT = () => L(`Частота PEQ: 20–${F_MAX_WORK} Гц`, `PEQ frequency: 20–${F_MAX_WORK} Hz`);
const PEQ_Q_HINT = `Q PEQ: ${PEQ_Q_MIN}–${PEQ_Q_MAX}`;

function checkboxKeys(toggle: () => void) {
  return (e: KeyboardEvent) => {
    if (e.key === " " || e.key === "Enter") { e.preventDefault(); toggle(); }
  };
}

// Remember last filter / shelf configs per band so toggle off→on restores settings
const lastHP = new Map<string, FilterConfig>();
const lastLP = new Map<string, FilterConfig>();
const lastLowShelf = new Map<string, ShelfConfig>();
const lastHighShelf = new Map<string, ShelfConfig>();

// Module-level synchronous LRU caches + in-flight deduplication for pure DSP IPC
// readouts (section ring, PEQ auto range, PEQ net decay). Switching bands or
// Σ tabs, or toggling unrelated checkboxes, reads from memory in 0 ms with
// zero IPC calls and zero post-render DOM pop-in (b142).
const sectionRingCache = new Map<string, SectionRing | null>();
const sectionRingInFlight = new Map<string, Promise<SectionRing | null | undefined>>();
const peqRangeCache = new Map<string, [number, number] | null>();
const peqRangeInFlight = new Map<string, Promise<[number, number] | null | undefined>>();
const peqNetDecayCache = new Map<string, { n: number; r: (NetDecay | null)[] }>();
const peqNetDecayInFlight = new Map<string, Promise<{ n: number; r: (NetDecay | null)[] } | undefined>>();

function lruSet<T>(cache: Map<string, T>, key: string, value: T, maxEntries: number) {
  if (cache.has(key)) cache.delete(key);
  cache.set(key, value);
  while (cache.size > maxEntries) {
    const oldest = cache.keys().next().value;
    if (oldest === undefined) break;
    cache.delete(oldest);
  }
}

function useCachedIpc<T>(
  keyFn: () => string | null,
  cache: Map<string, T>,
  inFlight: Map<string, Promise<T | undefined>>,
  fetcher: () => Promise<T>,
  maxEntries = 256,
): () => T | undefined {
  const initKey = untrack(keyFn);
  const [val, setVal] = createSignal<T | undefined>(
    initKey != null && cache.has(initKey) ? cache.get(initKey) : undefined,
  );
  createEffect(() => {
    const k = keyFn();
    if (k == null) {
      setVal(undefined);
      return;
    }
    if (cache.has(k)) {
      const hit = cache.get(k)!;
      lruSet(cache, k, hit, maxEntries);
      setVal(() => hit);
      return;
    }
    // Keep displaying previous `val` while the new key resolves (zero height flicker).
    let p = inFlight.get(k);
    if (!p) {
      p = untrack(fetcher)
        .then((res) => {
          lruSet(cache, k, res, maxEntries);
          inFlight.delete(k);
          return res;
        })
        .catch(() => {
          inFlight.delete(k);
          return undefined;
        });
      inFlight.set(k, p);
    }
    let alive = true;
    onCleanup(() => { alive = false; });
    void p.then((res) => {
      if (alive && res !== undefined && untrack(keyFn) === k) {
        setVal(() => res);
      }
    });
  });
  return val;
}

function fmtPeqFreq(f: number): string {
  return f < 100 ? f.toFixed(1) : String(Math.round(f));
}

function ringCellTitle(v: NetRingVerdict, halfMs: number): string {
  const own = L(`Звон фильтра до −60 дБ: ${fmtRingMs(v.ms60)} мс, до −100 дБ: ${fmtRingMs(v.ms100)} мс.`,
    `Filter ringing to −60 dB: ${fmtRingMs(v.ms60)} ms, to −100 dB: ${fmtRingMs(v.ms100)} ms.`);
  const half = L(`Красная строка также, если хвост до −100 дБ длиннее половины файла (${Math.round(halfMs)} мс): экспорт сдвинет задержку полосы.`,
    `Red row also if the tail to −100 dB exceeds half the file (${Math.round(halfMs)} ms): export will shift the band delay.`);
  const pair = (a: [number, number]) => `${fmtRingMs(a[0])} / ${fmtRingMs(a[1])}`;
  if (v.net === undefined) {
    return L(`${own} ×${v.earRatio.toFixed(1)} от звона слуха на этой частоте (в замере нет фазы — итог не считается). Красная цифра — звенит дольше слуха, красная строка — вдвое дольше. ${half}`,
      `${own} ×${v.earRatio.toFixed(1)} of the ear's ringing at this frequency (measurement has no phase — net effect not computed). Red number — rings longer than the ear, red row — twice as long. ${half}`);
  }
  if (v.net === null) return L(`${own} Частота у края замера или вне его — влияние на итог не оценивается. ${half}`,
    `${own} Frequency at or beyond the measurement edge — net effect not assessed. ${half}`);
  const n = v.net;
  const pct = Math.round(v.lengthening! * 100);
  const fHz = n.freqHz < 1000 ? String(Math.round(n.freqHz)) : (n.freqHz / 1000).toFixed(1);
  const fK = n.freqHz < 1000 ? "" : L(" к", " k");
  return L(`${own}\nИтог с замером на ${fHz}${fK}Гц, затухание до −20 / −30 дБ: без фильтра ${pair(n.withoutMs)} мс, с ним ${pair(n.withMs)} мс; слух — ${pair(n.earMs)} мс. `
    + `${pct > 0 ? `Удлиняет на ${pct} %` : pct < 0 ? `Укорачивает на ${-pct} %` : "Не меняет"} от звона слуха. Красная цифра — больше 25 %, красная строка — больше 100 %. ${half}`,
    `${own}\nNet with the measurement at ${fHz}${fK}Hz, decay to −20 / −30 dB: without the filter ${pair(n.withoutMs)} ms, with it ${pair(n.withMs)} ms; the ear — ${pair(n.earMs)} ms. `
    + `${pct > 0 ? `Lengthens by ${pct}%` : pct < 0 ? `Shortens by ${-pct}%` : "No change"} of the ear's ringing. Red number — over 25%, red row — over 100%. ${half}`);
}

function fmtRingMs(ms: number | null): string {
  if (ms == null || !Number.isFinite(ms)) return "—";
  return ms < 10 ? ms.toFixed(1) : String(Math.round(ms));
}

export default function ControlPanel(props: { rightPanel?: boolean }) {
  if (!props.rightPanel) return null;
  createEffect(()=>{
    const tab=section(),id=appState.activeBandId;
    queueMicrotask(()=>{const panel=document.querySelector(".right-panel");if(panel&&section()===tab&&id===appState.activeBandId)panel.scrollTop=0;});
  });
  createEffect(()=>{
    const sel=selectedPeqIdx();
    if(sel!=null && section()==="peq") requestAnimationFrame(()=>document.querySelector<HTMLElement>(".peq-row-selected")?.scrollIntoView?.({block:"nearest"}));
  });

  return (
    <div class="right-panel-content">
      <nav class="studio-tabs" aria-label={L("Настройки полосы","Band settings")}>
        <button aria-pressed={section()==="measurement"} onClick={()=>selectSection("measurement")}>{L("Замер","Input")}</button>
        <button aria-pressed={section()==="target"} onClick={()=>selectSection("target")}>{L("Цель и разделы","Target & XO")}</button>
        <button aria-pressed={section()==="peq"} onClick={()=>selectSection("peq")}>PEQ {activeBand()?.peqBands.filter(p=>p.enabled).length??0}</button>
      </nav>
      <div hidden={section()!=="measurement"}><MeasurementSection /></div>
      <div hidden={section()!=="target"}><TargetSection /></div>
      <div hidden={section()!=="peq"}><PeqSection /></div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 1. Measurement Section (Замер)
// ---------------------------------------------------------------------------

function MeasurementSection() {
  const band = () => activeBand();
  const m = () => band()?.measurement ?? null;
  const s = () => band()?.settings ?? null;

  const spanText = () => {
    const meas = m();
    if (!meas || meas.freq.length === 0) return "";
    const lo = Math.round(meas.freq[0]);
    const hi = meas.freq[meas.freq.length - 1];
    const hiStr = hi >= 1000 ? `${(hi / 1000).toFixed(hi >= 10000 ? 0 : 1)} ${L("кГц", "kHz")}` : `${Math.round(hi)} ${L("Гц", "Hz")}`;
    const ph = meas.phase && meas.phase.length > 0 ? L("с фазой", "with phase") : L("без фазы", "no phase");
    return `${lo} ${L("Гц", "Hz")} – ${hiStr} · ${ph}`;
  };

  const issueCount = () => {
    const findings = s()?.analysis?.findings;
    if (!findings) return 0;
    return findings.filter((f) => f.severity === "Warning" || f.severity === "Error").length;
  };

  return (
    <Show when={band()}>
      {(b) => (
        <div class="right-panel-section">
          <div class="rp-section-header">
            <span class="right-panel-title">{L("Замер", "Measurement")}</span>
            <div class="rp-header-actions">
              <button
                type="button"
                class={`tb-btn tb-btn-sm ${!m() ? "primary" : ""}`}
                onClick={() => handleImportMeasurement(b().id)}
                title={L("Импортировать файл измерения (.txt, .frd)", "Import a measurement file (.txt, .frd)")}
              >{L("Импорт", "Import")}</button>
              <button
                type="button"
                class="tb-btn tb-btn-sm"
                onClick={() => setShowMergeDialog(true)}
                title={s()?.mergeSource
                  ? L("Изменить параметры слияния NF + FF", "Edit NF + FF merge settings")
                  : L("Слияние ближнего и дальнего поля (NF + FF)", "Near-field + far-field merge (NF + FF)")}
              >{s()?.mergeSource ? L("Слияние •", "Merge •") : L("Слияние", "Merge")}</button>
            </div>
          </div>

          <div class="rp-section-body">
            <button class="tb-btn rew-entry" disabled={computing()} onClick={()=>openRew(b().id)}>
              <span>{L("Замеры из REW","REW measurements")}</span>
              <span>{b().rew?.length||""} ›</span>
            </button>
            <Show when={m()} fallback={
              <div class="meas-empty-card">{L("Нет замера — расчёт по целевой кривой", "No measurement — target-only design")}</div>
            }>
              {(meas) => (
                <div class="meas-card">
                  <div class="meas-card-top">
                    <div class="meas-file-info" title={b().measurementFile ?? meas().source_path ?? meas().name}>
                      <span class="meas-file-name">{meas().name}</span>
                      <span class="meas-file-meta">{spanText()}</span>
                    </div>
                    <button
                      type="button"
                      class="meas-clear-btn"
                      onClick={async () => {
                        const id=b().id, count=b().rew?.length, stamp=rewStamp();
                        if (!count) return clearBandMeasurement(id);
                        const ok=await askClear(L(
                          `Убрать основной замер и весь набор REW из полосы «${b().name}»? Замеров REW в наборе — ${count}. В самом REW они останутся.`,
                          `Clear the primary and all ${count} REW traces from “${b().name}”? REW will keep its copies.`
                        ),{kind:"warning"});
                        if (ok && stamp===rewStamp() && band()?.id===id && separateHistoryEdits())
                          historyGroup("REW measurements",()=>clearBandMeasurement(id));
                      }}
                      aria-label={L("Убрать замер из полосы", "Clear band measurement")}
                      title={L("Убрать замер из полосы", "Clear band measurement")}
                    >×</button>
                  </div>
                  <div class="meas-card-controls">
                    <Show when={meas().phase && meas().phase!.length > 0}>
                      <label
                        class="meas-delay-toggle"
                        title={s()?.distance_meters != null
                          ? L(`Компенсировать задержку распространения (${s()!.distance_meters!.toFixed(2)} м)`,
                              `Compensate propagation delay (${s()!.distance_meters!.toFixed(2)} m)`)
                          : L("Компенсировать задержку распространения", "Compensate propagation delay")}
                      >
                        <input
                          type="checkbox"
                          checked={s()?.delay_removed ?? false}
                          onChange={(e) => {
                            const el = e.currentTarget;
                            const id = b().id;
                            void toggleBandMeasurementDelay(id).finally(() => {
                              const cur = appState.bands.find((x) => x.id === id);
                              el.checked = cur?.settings?.delay_removed ?? false;
                            });
                          }}
                        />
                        <span>{L("Вычесть время пролёта", "Remove flight time")} {((s()?.delay_seconds ?? 0) * 1000).toFixed(3)} {L("мс", "ms")}</span>
                      </label>
                    </Show>
                    <button
                      type="button"
                      class={`tb-btn tb-btn-sm meas-analysis-btn ${issueCount() > 0 ? "has-warn" : ""}`}
                      onClick={() => openOrRunBandAnalysis(b().id)}
                      title={L("Открыть результаты анализа замера и рекомендации", "Open measurement analysis and recommendations")}
                    >
                      {issueCount() > 0
                        ? L(`Анализ (${issueCount()} ⚠)`, `Analysis (${issueCount()} ⚠)`)
                        : s()?.analysis
                          ? L("Анализ ✓", "Analysis ✓")
                          : L("Анализ…", "Analyze…")}
                    </button>
                  </div>
                </div>
              )}
            </Show>
          </div>
        </div>
      )}
    </Show>
  );
}

// ---------------------------------------------------------------------------
// 2. Target Section (Цель + Полки + ФВЧ/ФНЧ)
// ---------------------------------------------------------------------------

function TargetSection() {
  const band = () => activeBand();
  const target = () => band()?.target;
  const enabled = () => band()?.targetEnabled ?? false;
  const inverted = () => band()?.inverted ?? false;
  const bandId = () => band()?.id;

  async function handleExportTarget() {
    const b = band();
    if (!b) return;
    try {
      const [freq, response] = await invoke<[number[], { magnitude: number[] }]>(
        "evaluate_target_standalone",
        { target: b.target, nPoints: 512, fMin: 10, fMax: 24000 },
      );
      const dir = projectDir();
      if (dir) await invoke("ensure_dir", { path: `${dir}/target` }).catch(() => {});
      const defName = `${sanitize(driverName(b))}_target.txt`;
      const defPath = dir ? `${dir}/target/${defName}` : defName;
      const filePath = await save({
        defaultPath: defPath,
        filters: [{ name: "REW TXT", extensions: ["txt"] }],
      });
      if (!filePath) return;
      await invoke("export_target_txt", { freq, magnitude: response.magnitude, path: filePath });
    } catch (e) {
      console.error("Export target failed:", e);
      showToast(L(`Не удалось экспортировать цель: ${e}`, `Target export failed: ${e}`), "warn");
    }
  }

  function toggleLowShelf() {
    const id = bandId();
    const cur = target()?.low_shelf ?? null;
    if (!id) return;
    if (cur) {
      lastLowShelf.set(id, { ...cur });
      setBandLowShelf(id, null);
    } else {
      setBandLowShelf(id, lastLowShelf.get(id) ?? { freq_hz: 100, gain_db: 3.0, q: 0.71 });
    }
  }

  function toggleHighShelf() {
    const id = bandId();
    const cur = target()?.high_shelf ?? null;
    if (!id) return;
    if (cur) {
      lastHighShelf.set(id, { ...cur });
      setBandHighShelf(id, null);
    } else {
      setBandHighShelf(id, lastHighShelf.get(id) ?? { freq_hz: 4000, gain_db: -2.0, q: 0.71 });
    }
  }

  return (
    <div class="right-panel-section">
      <div class="rp-section-header">
        <span class="right-panel-title">{L("Цель", "Target")}</span>
        <Show when={band()}>
          <div class="rp-header-actions">
            <button
              type="button"
              class="tb-btn tb-btn-sm"
              onClick={handleExportTarget}
              title={L("Сохранить кривую цели в текстовый файл REW (.txt)", "Save the target curve to a REW text file (.txt)")}
            >{L("Цель .txt", "Target .txt")}</button>
            <button
              type="button"
              class={`fb-toggle ${enabled() ? "on" : ""}`}
              onClick={() => { const id = bandId(); if (id) toggleBandTarget(id); }}
              aria-pressed={enabled()}
              title={L("Включить/выключить цель для этой полосы", "Turn this band's target on/off")}
            >{enabled() ? L("Вкл", "On") : L("Выкл", "Off")}</button>
          </div>
        </Show>
      </div>

      <div class="rp-section-body">
        <Show when={band()} fallback={<p class="meas-empty">{L("Выберите вкладку полосы выше.", "Select a band tab above.")}</p>}>
          <div class="filters-row">
            {/* Shaping & General */}
            <div class="filter-block">
              <div class="fb-row">
                <label class="fb-label fb-label-wide" for="cp-preset">{L("Пресет", "Preset")}</label>
                <select
                  id="cp-preset"
                  class="fb-select"
                  value={presetOfTarget(target())}
                  onChange={(e) => {
                    const v = e.currentTarget.value as PresetName;
                    const id = bandId();
                    if (id && v !== "custom") setBandPreset(id, v);
                    e.currentTarget.value = presetOfTarget(target());
                  }}
                >
                  <option value="flat">{L("Плоский", "Flat")}</option>
                  <option value="harman">{L("Harman (−0.4 дБ/окт)", "Harman (−0.4 dB/oct)")}</option>
                  <option value="bk">{L("B&K (−1.0 дБ/окт)", "B&K (−1.0 dB/oct)")}</option>
                  <option value="custom" disabled>{L("Свой", "Custom")}</option>
                </select>
              </div>
              <div class="fb-row">
                <label class="fb-label fb-label-wide">{L("Уровень", "Level")}</label>
                <NumberInput
                  value={target()?.reference_level_db ?? 0}
                  onChange={(v) => { const id = bandId(); if (id) setBandReferenceLevel(id, v); }}
                  min={-20} max={20} step={0.5} unit={L("дБ", "dB")} label={L("Уровень цели", "Target level")}
                />
                <button
                  type="button"
                  style={{ "margin-left": "auto" }}
                  class={`fb-toggle invert-toggle ${inverted() ? "on" : ""}`}
                  onClick={() => { const id = bandId(); if (id) toggleBandInverted(id); }}
                  aria-pressed={inverted()}
                  title={L("Полярность полосы (NOR — нормальная, INV — инвертированная; пишется в WAV)", "Band polarity (NOR — normal, INV — inverted; written to WAV)")}
                >{inverted() ? "INV" : "NOR"}</button>
              </div>
              <div class="fb-row">
                <label class="fb-label fb-label-wide">{L("Наклон", "Tilt")}</label>
                <NumberInput
                  value={target()?.tilt_db_per_octave ?? 0}
                  onChange={(v) => { const id = bandId(); if (id) setBandTilt(id, v); }}
                  min={-6} max={6} step={0.1} unit={L("дБ/окт", "dB/oct")} label={L("Наклон цели", "Target tilt")}
                />
              </div>
              <div class="fb-row fb-shelves-toggle-row">
                <label class="fb-label fb-label-wide">{L("Полки", "Shelves")}</label>
                <div class="shelf-pills">
                  <button
                    type="button"
                    class={`fb-toggle ${target()?.low_shelf ? "on" : ""}`}
                    aria-pressed={!!target()?.low_shelf}
                    aria-label={L("НЧ-полка цели", "Target low shelf")}
                    title={L("Низкочастотная полка целевой кривой", "Target low-frequency shelf")}
                    onClick={toggleLowShelf}
                  >{L("НЧ-полка", "Low shelf")}</button>
                  <button
                    type="button"
                    class={`fb-toggle ${target()?.high_shelf ? "on" : ""}`}
                    aria-pressed={!!target()?.high_shelf}
                    aria-label={L("ВЧ-полка цели", "Target high shelf")}
                    title={L("Высокочастотная полка целевой кривой", "Target high-frequency shelf")}
                    onClick={toggleHighShelf}
                  >{L("ВЧ-полка", "High shelf")}</button>
                </div>
              </div>

              <Show when={target()?.low_shelf}>
                {(ls) => (
                  <TargetShelfRow
                    title={L("НЧ", "LS")}
                    shelf={ls()}
                    minHz={10}
                    maxHz={4000}
                    onChange={(next) => { const id = bandId(); if (id) setBandLowShelf(id, next); }}
                  />
                )}
              </Show>
              <Show when={target()?.high_shelf}>
                {(hs) => (
                  <TargetShelfRow
                    title={L("ВЧ", "HS")}
                    shelf={hs()}
                    minHz={200}
                    maxHz={F_MAX_WORK}
                    onChange={(next) => { const id = bandId(); if (id) setBandHighShelf(id, next); }}
                  />
                )}
              </Show>
            </div>

            {/* Project-wide nested crossovers toggle + crossover sections (shared with SumStrip) */}
            <NestedCrossoversToggle showWarning={true} />
            <BandFilterBlock bandId={bandId()!} side="hp" />
            <BandFilterBlock bandId={bandId()!} side="lp" />
          </div>
        </Show>
      </div>
    </div>
  );
}

function TargetShelfRow(props: {
  title: string;
  shelf: ShelfConfig;
  minHz: number;
  maxHz: number;
  onChange: (next: ShelfConfig) => void;
}) {
  const s = () => props.shelf;
  return (
    <div class="target-shelf-editor">
      <span class="shelf-tag">{props.title}</span>
      <NumberInput
        value={s().freq_hz}
        onChange={(v) => props.onChange({ freq_hz: v, gain_db: s().gain_db, q: s().q })}
        min={props.minHz} max={props.maxHz} step={10} freqMode unit={L("Гц", "Hz")}
        label={`${props.title}: ${L("частота", "frequency")}`}
      />
      <NumberInput
        value={s().gain_db}
        onChange={(v) => props.onChange({ freq_hz: s().freq_hz, gain_db: v, q: s().q })}
        min={-24} max={24} step={0.5} precision={1} unit={L("дБ", "dB")}
        label={`${props.title}: ${L("усиление", "gain")}`}
      />
      <NumberInput
        value={s().q}
        onChange={(v) => props.onChange({ freq_hz: s().freq_hz, gain_db: s().gain_db, q: v })}
        min={0.1} max={5.0} step={0.05} precision={2} unit="Q"
        label={`${props.title}: Q`}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
// BandFilterBlock — one band's HP or LP, wired to the store (shared with Σ)
// ---------------------------------------------------------------------------

export function BandFilterBlock(props: {
  bandId: string;
  side: "hp" | "lp";
  title?: string;
  /** On Σ SumStrip merged crossover cards (`band[i]` LP ↔ `band[i+1]` HP),
   *  the id of `band[i+1]` so the card exposes its HP subsonic protection
   *  checkbox and nested HP sections directly on Σ. */
  mergedNextBandId?: string;
}) {
  const idx = createMemo(() => appState.bands.findIndex((b) => b.id === props.bandId));
  const band = () => appState.bands[idx()];
  const isHp = () => props.side === "hp";
  const isLast = () => idx() >= appState.bands.length - 1;
  const config = () => (isHp() ? band()?.target.high_pass : band()?.target.low_pass);
  const clonedConfig = createMemo(() => cloneFilterConfig(config()));
  const linked = () => (isHp() ? isBandLinkedFromPrev(props.bandId) : band()?.linkedToNext ?? false);
  const partner = createMemo(() => {
    if (!linked()) return null;
    return cloneFilterConfig(isHp() ? appState.bands[idx() - 1]?.target.low_pass : appState.bands[idx() + 1]?.target.high_pass);
  });
  const mergedNextHp = createMemo(() => {
    if (!props.mergedNextBandId) return null;
    const nb = appState.bands.find((b) => b.id === props.mergedNextBandId);
    return cloneFilterConfig(nb?.target.high_pass ?? null);
  });
  const memo = () => (isHp() ? lastHP : lastLP);
  const set = (c: FilterConfig | null) => (isHp() ? setBandHighPass(props.bandId, c) : setBandLowPass(props.bandId, c));
  const fresh = (): FilterConfig => (isHp()
    ? { filter_type: "Butterworth", order: 2, freq_hz: 80, shape: null, linear_phase: false, q: null, subsonic_protect: null }
    : { filter_type: "Butterworth", order: 2, freq_hz: 15000, shape: null, linear_phase: false, q: null });

  return (
    <FilterBlock
      title={props.title ?? (isHp() ? L("ФВЧ", "HP") : L("ФНЧ", "LP"))}
      isHighPass={isHp()}
      config={clonedConfig()}
      linked={linked()}
      partner={partner()}
      linkedHpConfig={mergedNextHp()}
      onLinkedHpChange={props.mergedNextBandId ? (hp) => setBandHighPass(props.mergedNextBandId!, hp) : undefined}
      canLink={!isHp() && !isLast()}
      onLinkToggle={isHp() ? undefined : () => toggleBandLinked(props.bandId)}
      onToggle={() => {
        const cur = cloneFilterConfig(config());
        if (cur) {
          memo().set(props.bandId, cur);
          set(null);
        } else {
          set(memo().get(props.bandId) ?? fresh());
        }
      }}
      onChange={(c) => set(c)}
    />
  );
}

// ---------------------------------------------------------------------------
// FilterBlock (HP / LP)
// ---------------------------------------------------------------------------

interface FilterBlockProps {
  title: string;
  config: FilterConfig | null;
  linked?: boolean;
  canLink?: boolean;
  onLinkToggle?: () => void;
  onToggle: () => void;
  onChange: (c: FilterConfig) => void;
  isHighPass?: boolean;
  partner?: FilterConfig | null;
  /** Linked high-pass on the right side of a merged Σ crossover card. */
  linkedHpConfig?: FilterConfig | null;
  onLinkedHpChange?: (c: FilterConfig) => void;
}

const NESTED_TITLE = () => L("Вложенные кроссоверы: бинарное дерево связанных разделов. "
  + "Полоса получает ещё и ФНЧ/ФВЧ других разделов и не пролезает за соседнюю полосу, а сумма Σ остаётся тождественно ровной. "
  + "На весь проект.",
  "Nested crossovers: binary tree of linked crossovers. "
  + "A band also gets the LP/HP of other crossovers and does not leak past its neighbour, while the Σ sum stays identically flat. "
  + "Project-wide.");
const NESTED_NEEDS = () => L("Нужна цепочка минимум из двух связанных разделов с Lin-φ, тип Linkwitz-Riley (от 12 дБ/окт) или Gaussian. "
  + "Butterworth, Bessel, «Произвольный Q» и «1 − H» не складываются в единицу как произведение.",
  "Needs a chain of at least two linked Lin-φ crossovers, Linkwitz-Riley (12 dB/oct and up) or Gaussian. "
  + "Butterworth, Bessel, “Custom Q” and “1 − H” do not multiply to unity.");

function nestedModeDescription(mode: NestedCrossoverMode): string {
  switch (mode) {
    case "low_first":
      return L(
        "Снизу вверх: каждый нижний ФВЧ добавляется ко всем полосам выше него (защищает СЧ и ВЧ от НЧ-хода). Сумма Σ ≡ 1.",
        "Bottom-up: every lower HP is added to all bands above it (protects midrange and HF drivers from LF excursion). Sum Σ ≡ 1.",
      );
    case "high_first":
      return L(
        "Сверху вниз: каждый верхний ФНЧ добавляется ко всем полосам ниже него (подрезает верхний хвост НЧ и мидбаса). Сумма Σ ≡ 1.",
        "Top-down: every upper LP is added to all bands below it (trims upper leakage of LF and midbass bands). Sum Σ ≡ 1.",
      );
    case "edges":
      return L(
        "От краёв к центру: чередует нижний ФВЧ и верхний ФНЧ, подрезая средние полосы с обеих сторон. Сумма Σ ≡ 1.",
        "From edges inward: alternates lowest HP and highest LP, trimming middle bands on both sides. Sum Σ ≡ 1.",
      );
    case "center":
    default:
      return L(
        "От центра: сбалансированное дерево от среднего раздела к краям. Сумма Σ ≡ 1.",
        "From centre: balanced tree branching from the middle crossover outward. Sum Σ ≡ 1.",
      );
  }
}

export function NestedCrossoversToggle(props: { showWarning?: boolean; compact?: boolean }) {
  const locked = () => !nestedCrossovers() && !hasNestableRun(appState.bands);
  const inactive = () => nestedCrossovers() && !hasNestableRun(appState.bands);
  const title = () => {
    if (locked()) return `${NESTED_TITLE()} ${NESTED_NEEDS()}`;
    if (inactive()) return `${L("Не действует.", "Inactive.")} ${NESTED_NEEDS()}`;
    return `${NESTED_TITLE()} ${nestedModeDescription(nestedCrossoversMode())}`;
  };
  const toggle = () => { if (!locked()) setNestedCrossovers(!nestedCrossovers()); };

  return (
    <div class={props.compact ? "nested-xo-compact" : "nested-xo-bar"}>
      <span
        class={`fb-checkbox ${inactive() ? "nested-xo-inactive" : ""}`}
        title={title()}
        style={{ opacity: locked() ? 0.5 : 1, "margin-left": 0, "flex-shrink": 0 }}
        role="checkbox"
        tabIndex={0}
        aria-checked={nestedCrossovers()}
        aria-disabled={locked()}
        aria-label={L("Вложенные кроссоверы", "Nested crossovers")}
        onKeyDown={checkboxKeys(toggle)}
        onClick={toggle}
      >
        <span class={`fb-check-box ${nestedCrossovers() ? "checked" : ""}`} />
        <span class="fb-check-label">{props.compact ? L("Влож. DSP", "Nest DSP") : L("Применять вложенные фильтры", "Apply nested filters")}</span>
      </span>
      <select
        class="nested-xo-mode-select"
        value={nestedCrossoversMode()}
        disabled={locked()}
        style={{ opacity: locked() ? 0.45 : nestedCrossovers() && !inactive() ? 1 : 0.65 }}
        aria-label={L("Направление дерева вложенных разделов", "Nested crossovers tree direction")}
        title={nestedModeDescription(nestedCrossoversMode())}
        onChange={(e) => {
          const val = e.currentTarget.value;
          if (isNestedCrossoverMode(val)) setNestedCrossoversMode(val);
        }}
      >
        <option value="center">{props.compact ? L("Центр", "Centre") : L("От центра", "From centre")}</option>
        <option value="low_first">{props.compact ? L("Снизу ↑", "Low ↑") : L("Снизу вверх (ФВЧ)", "Bottom-up (HP)")}</option>
        <option value="high_first">{props.compact ? L("Сверху ↓", "High ↓") : L("Сверху вниз (ФНЧ)", "Top-down (LP)")}</option>
        <option value="edges">{props.compact ? L("Края ↔", "Edges ↔") : L("От краёв", "From edges")}</option>
      </select>
      <Show when={props.showWarning && inactive()}>
        <span class="fb-ring nested-xo-inline-warn" title={`${L("Не действует.", "Inactive.")} ${NESTED_NEEDS()}`}>
          <span class="warn">{L("Не действует.", "Inactive.")} {NESTED_NEEDS()}</span>
        </span>
      </Show>
    </div>
  );
}

const COMPLEMENT = "Complement";
const COMPLEMENT_TITLE = () => L("1 − H: этот фильтр — дополнение связанного «Произвольного Q» (та же частота, порядок и Q), "
  + "сумма двух полос ровная. Линейная фаза. Спад этой стороны пологий и несимметричный. "
  + "Доступно, когда у соседа «Произвольный Q» с Q не выше 0.707.",
  "1 − H: this filter complements the linked “Custom Q” (same frequency, order and Q), "
  + "the two bands sum flat. Linear phase. This side's roll-off is shallow and asymmetric. "
  + "Available when the neighbour is “Custom Q” with Q up to 0.707.");

function FilterBlock(props: FilterBlockProps) {
  const c = () => props.config;
  const isGaussian = () => c()?.filter_type === "Gaussian";
  const isCustom = () => c()?.filter_type === "Custom";

  const withOverride = (overrides: Partial<FilterConfig>): FilterConfig => {
    const cur = c();
    if (!cur) throw new Error("withOverride called with null FilterConfig — caller must guard on c() first");
    return { ...cloneFilterConfig(cur), ...overrides };
  };

  const isComp = () => !!c()?.complementary;
  const canComp = () => complementPartnerOk(props.partner);

  // High-pass governing subsonic protection: either this card itself (HP) or
  // the linked right-band HP on a merged Σ crossover card.
  const subsonicHp = () => (props.isHighPass ? c() : (props.linkedHpConfig ?? null));
  const showSubsonic = () => subsonicHp()?.filter_type === "Gaussian";
  const toggleSubsonic = () => {
    const hp = subsonicHp();
    if (!hp || hp.freq_hz <= 40) return;
    const nextVal = !(hp.subsonic_protect === true);
    if (props.isHighPass) {
      props.onChange(withOverride({ subsonic_protect: nextVal }));
    } else if (props.linkedHpConfig && props.onLinkedHpChange) {
      props.onLinkedHpChange({ ...cloneFilterConfig(props.linkedHpConfig), subsonic_protect: nextVal });
    }
  };

  // Synchronous cached section-ring lookup keyed by primitive string: zero IPC
  // when nothing in the filter or sample rate changed, zero post-render pop-in.
  const ringKey = () => {
    const cur = c();
    if (!cur) return null;
    const sr = exportSampleRate();
    return `${props.isHighPass ? "hp" : "lp"}|${sr}|${JSON.stringify(cloneFilterConfig(cur))}`;
  };
  const ring = useCachedIpc(
    ringKey,
    sectionRingCache,
    sectionRingInFlight,
    () => {
      const cur = cloneFilterConfig(c()!);
      return invoke<SectionRing>("compute_section_ring", {
        config: cur,
        isLowPass: !props.isHighPass,
        sampleRate: exportSampleRate(),
      });
    },
  );
  const halfFileMs = () => exportTaps() / 2 / exportSampleRate() * 1000;
  const ringTooLong = () => { const r = ring(); return !!r && ringTooLongFor(r, !!c()?.linear_phase, halfFileMs()); };

  const metaLine = (): { text: string; title: string } | null => {
    const cur = c();
    if (!cur) return null;
    if (props.linkedHpConfig) {
      const parts: string[] = [];
      if (cur.linear_phase && cur.nested?.length) {
        parts.push(`+ ${L("ФНЧ", "LP")} ${cur.nested.map((n) => Math.round(n.freq_hz)).join(", ")} ${L("Гц", "Hz")}`);
      }
      if (props.linkedHpConfig.linear_phase && props.linkedHpConfig.nested?.length) {
        parts.push(`+ ${L("ФВЧ", "HP")} ${props.linkedHpConfig.nested.map((n) => Math.round(n.freq_hz)).join(", ")} ${L("Гц", "Hz")}`);
      }
      if (parts.length > 0) return { text: parts.join(" · "), title: NESTED_TITLE() };
    } else if (cur.nested?.length) {
      return {
        text: `+ ${props.title} ${cur.nested.map((n) => Math.round(n.freq_hz)).join(", ")} ${L("Гц", "Hz")}`,
        title: NESTED_TITLE(),
      };
    }
    if (isComp()) {
      return {
        text: L(`= 1 − соседний: Q ${(cur.q ?? 0.707).toFixed(2)}, ${orderToSlope("Custom", cur.order)} дБ/окт, лин. фаза`,
          `= 1 − neighbour: Q ${(cur.q ?? 0.707).toFixed(2)}, ${orderToSlope("Custom", cur.order)} dB/oct, lin phase`),
        title: COMPLEMENT_TITLE(),
      };
    }
    if (isCustom()) {
      return { text: customQHint(), title: customQHint() };
    }
    return null;
  };

  return (
    <div class={`filter-block ${props.linked ? "fb-linked" : ""}`}>
      <div class="fb-header">
        <span class="fb-title">
          {props.title}
          <Show when={props.canLink && props.onLinkToggle}>
            <button
              class={`fb-link-btn ${props.linked ? "on" : ""}`}
              onClick={(e) => { e.stopPropagation(); props.onLinkToggle!(); }}
              title={props.linked ? L("Отвязать от следующей полосы", "Unlink from the next band") : L("Связать со следующей полосой", "Link to the next band")}
            >
              <Show when={props.linked} fallback={
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--text-secondary)" stroke-width="2.5" stroke-linecap="round"><path d="m18.84 12.25 1.72-1.71a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="m5.17 11.75-1.71 1.71a5 5 0 0 0 7.07 7.07l1.71-1.71"/><path d="M8 2v3M2 8h3M16 19v3M19 16h3"/></svg>
              }>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke={CORRECTED_COLOR} stroke-width="2.5" stroke-linecap="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
              </Show>
            </button>
          </Show>
          <Show when={!props.canLink && props.linked}>
            <span class="fb-link-indicator" title={L("Связана с соседней полосой", "Linked to the neighbouring band")}><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke={CORRECTED_COLOR} stroke-width="2.5" stroke-linecap="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg></span>
          </Show>
        </span>
        <button
          class={`fb-toggle ${c() ? "on" : ""}`}
          onClick={props.onToggle}
          aria-pressed={c() != null}
          aria-label={`${props.title}: ${c() ? L("выключить", "turn off") : L("включить", "turn on")}`}
        >{c() ? L("Вкл", "On") : L("Выкл", "Off")}</button>
      </div>
      <Show when={c()}>
        <div class="fb-grid">
          <div class="fb-row">
            <label class="fb-label">{L("Тип", "Type")}</label>
            <select
              class="fb-select"
              aria-label={`${props.title}: ${L("тип", "type")}`}
              value={isComp() ? COMPLEMENT : c()!.filter_type}
              onChange={(e) => {
                const v = e.currentTarget.value;
                if (v === COMPLEMENT) {
                  const p = props.partner;
                  if (isComp() || !p || !canComp()) return;
                  props.onChange(withOverride({ filter_type: "Custom", order: p.order, q: p.q ?? 0.707, shape: null,
                    subsonic_protect: null, linear_phase: true, complementary: true }));
                  return;
                }
                const ft = v as FilterType;
                if (ft === c()!.filter_type && !isComp()) return;
                const subsonic = ft === "Gaussian" && props.isHighPass ? true : null;
                if (ft === "Gaussian") {
                  props.onChange(withOverride({ filter_type: ft, shape: c()!.shape ?? 1.0, q: null, subsonic_protect: subsonic, complementary: false }));
                } else if (ft === "Custom") {
                  props.onChange(withOverride({ filter_type: ft, shape: null, q: c()!.q ?? 0.707, subsonic_protect: null, complementary: false }));
                } else {
                  props.onChange(withOverride({ filter_type: ft, shape: null, q: null, subsonic_protect: null, complementary: false }));
                }
              }}
            >
              {FILTER_TYPE_ORDER.map((t) => <option value={t}>{FILTER_TYPE_LABEL[t]}</option>)}
              <option value={COMPLEMENT} hidden={!props.linked && !isComp()} disabled={!canComp() && !isComp()}
                title={COMPLEMENT_TITLE()}>{L("1 − H (вычитание)", "1 − H (subtractive)")}</option>
            </select>
          </div>
          <div class="fb-row">
            <label class="fb-label">{L("Частота", "Freq")}</label>
            <NumberInput
              value={c()!.freq_hz}
              onChange={(v) => props.onChange(withOverride({ freq_hz: v }))}
              min={10} max={F_MAX_WORK} step={1} unit={L("Гц", "Hz")} freqMode label={`${props.title}: ${L("частота", "frequency")}`}
            />
          </div>
          <Show when={!isGaussian() && !isComp()}>
            <div class="fb-row">
              <label class="fb-label">{L("Крутизна", "Slope")}</label>
              <select
                class="fb-select"
                aria-label={`${props.title}: ${L("крутизна", "slope")}`}
                onChange={(e) => {
                  const slope = parseInt(e.currentTarget.value, 10);
                  const order = slopeToOrder(c()!.filter_type, slope);
                  if (order !== c()!.order) {
                    props.onChange(withOverride({ order }));
                  }
                }}
              >
                {availableSlopes(c()!.filter_type).map((s) => (
                  <option
                    value={String(s)}
                    selected={s === orderToSlope(c()!.filter_type, c()!.order)}
                  >{L(`${s} дБ/окт`, `${s} dB/oct`)}</option>
                ))}
              </select>
            </div>
          </Show>
          <Show when={isGaussian()}>
            <div class="fb-row">
              <label class="fb-label">M</label>
              <NumberInput
                value={c()!.shape ?? 1.0}
                onChange={(v) => props.onChange(withOverride({ shape: v }))}
                min={GAUSS_M_MIN} max={GAUSS_M_MAX} step={0.1} label={`${props.title}: M`}
              />
            </div>
          </Show>
          <Show when={isCustom() && !isComp()}>
            <div class="fb-row">
              <label class="fb-label">Q</label>
              <NumberInput
                value={c()!.q ?? 0.707}
                onChange={(v) => props.onChange(withOverride({ q: v }))}
                min={CUSTOM_Q_MIN} max={CUSTOM_Q_MAX} step={0.01} label={`${props.title}: Q`}
              />
            </div>
          </Show>
          <Show when={isComp()}>
            <div class="fb-row">
              <label class="fb-label">{L("Крутизна", "Slope")}</label>
              <span class="fb-comp-readonly">1 − H (Lin-φ)</span>
            </div>
          </Show>
          <div class="fb-row fb-checks-row">
            <Show when={!isComp()}>
              <span class="fb-checkbox" title={L("Линейная фаза (только АЧХ, без поворота фазы)", "Linear phase (magnitude only, no phase rotation)")}
                role="checkbox" tabIndex={0} aria-checked={c()!.linear_phase}
                aria-label={`${props.title}: ${L("линейная фаза", "linear phase")}`}
                onKeyDown={checkboxKeys(() => props.onChange(withOverride({ linear_phase: !c()!.linear_phase })))}
                onClick={() => props.onChange(withOverride({ linear_phase: !c()!.linear_phase }))}>
                <span class={`fb-check-box ${c()!.linear_phase ? "checked" : ""}`} />
                <span class="fb-check-label">Lin-φ</span>
              </span>
            </Show>
            <Show when={showSubsonic()}>
              {(() => {
                const hp = () => subsonicHp()!;
                const okFreq = () => hp().freq_hz > 40;
                const on = () => hp().subsonic_protect === true && okFreq();
                const offWarn = () => hp().subsonic_protect !== true && okFreq();
                const subHz = () => Math.round(hp().freq_hz / 8);
                const tip = () => !okFreq()
                  ? L("Недоступно при ФВЧ ≤ 40 Гц: на 3 октавы ниже защита встала бы под 5 Гц и ничего бы не защищала. Поднимите ФВЧ выше 40 Гц.",
                      "Unavailable with HP ≤ 40 Hz: 3 octaves below it would sit under 5 Hz and protect nothing. Raise the HP above 40 Hz.")
                  : offWarn()
                    ? L(`⚠ Защита отключена (риск перегруза диффузора на инфразвуке). Включите для мин-фазового Butterworth 48 дБ/окт на ${subHz()} Гц (на 3 октавы ниже ФВЧ).`,
                        `⚠ Protection off (risk of cone overexcursion at infrasound). Turn on for min-phase Butterworth 48 dB/oct at ${subHz()} Hz (3 octaves below HP).`)
                    : L(`Защитный инфразвуковой фильтр включён: минимально-фазовый Butterworth 48 дБ/окт на ${subHz()} Гц (на 3 октавы ниже ФВЧ).`,
                        `Subsonic protection filter on: min-phase Butterworth 48 dB/oct at ${subHz()} Hz (3 octaves below HP).`);
                return (
                  <span
                    class={`fb-checkbox fb-subsonic-check ${offWarn() ? "subsonic-off-warn" : ""}`}
                    style={{ opacity: okFreq() ? 1 : 0.45, cursor: okFreq() ? "pointer" : "not-allowed" }}
                    title={tip()}
                    role="checkbox"
                    tabIndex={0}
                    aria-checked={on()}
                    aria-disabled={!okFreq()}
                    aria-label={`${props.title}: ${L("защитный инфразвуковой фильтр", "subsonic protection filter")}`}
                    onKeyDown={checkboxKeys(toggleSubsonic)}
                    onClick={toggleSubsonic}
                  >
                    <span class={`fb-check-box ${on() ? "checked" : ""}`} />
                    <span class="fb-check-label">
                      {okFreq()
                        ? `${L("Защита", "Sub")} ${subHz()}${L("\u00A0Гц", "\u00A0Hz")}${offWarn() ? " ⚠" : ""}`
                        : `${L("Защита", "Sub")} ⊘`}
                    </span>
                  </span>
                );
              })()}
            </Show>
          </div>
        </div>
        <div class="fb-meta-slot" title={metaLine()?.title}>
          {metaLine()?.text ?? "\u00A0"}
        </div>
        <div
          class="fb-ring fb-ring-stable"
          title={ring()
            ? `${ringTitle(ring()!, c()!.linear_phase, exportSampleRate(), halfFileMs())}${ringTooLong() ? "\n" + ringWarning(halfFileMs()) : ""}`
            : undefined}
        >
          <div class={`fb-ring-line ${ringTooLong() ? "fb-ring-too-long" : ""}`}>
            {ring()
              ? `${ringTooLong() ? "⚠ " : ""}${ringLabel(ring()!, c()!.linear_phase)}`
              : "\u00A0"}
          </div>
          {(() => {
            const r = ring();
            if (!r) return <div class="fb-prering fb-prering-idle">{"\u00A0"}</div>;
            if (!c()!.linear_phase) {
              return (
                <div
                  class="fb-prering fb-prering-min"
                  title={L("Минимально-фазовый фильтр не создаёт предзвона до пика импульса.", "A minimum-phase filter produces no pre-ringing ahead of the impulse peak.")}
                >{L("Мин. фаза — без предзвона", "Min-phase — no pre-ring")}</div>
              );
            }
            const m = preRingMargin(r, preRingPeakSpl());
            if (!m) return <div class="fb-prering fb-prering-idle">{"\u00A0"}</div>;
            return (
              <details class="studio-margin">
                <summary class={`fb-prering ${m.verdict}`}
                title={`${preRingLabel(m)}\n${preRingTitle(m, r, preRingPeakSpl())}`}
              >{"▸ "+L("Предзвон · ","Pre-ring · ")+(m.edgeMs==null?"—":(m.m2< -60?"< −60":m.m2.toFixed(1))+" dB"+(m.unvalidated?" *":""))}</summary><div>{preRingLabel(m)}<br/>{preRingTitle(m,r,preRingPeakSpl())}</div></details>
            );
          })()}
        </div>
      </Show>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 3. PEQ Section — unified monochrome list + collapsible fit parameters
// ---------------------------------------------------------------------------

function PeqSection() {
  const band = () => activeBand();
  const peqBands = () => band()?.peqBands ?? [];
  const [optOpen, setOptOpen] = createSignal(false);

  const autoPeqRangeKey = () => {
    const b = band();
    const m = b?.measurement;
    if (!b || !m || peqRangeMode() !== "auto") return null;
    void m.freq;
    void m.magnitude;
    return `${measurementKey(unwrap(m))}|${JSON.stringify(b.target)}|${peqFloor()}|${exportSampleRate()}`;
  };
  const autoPeqRange = useCachedIpc(
    autoPeqRangeKey,
    peqRangeCache,
    peqRangeInFlight,
    () => peqRangeFor(band()!),
    128,
  );

  const netDecayKey = () => {
    const b = band();
    const m = b?.measurement;
    if (!b || !m?.phase || m.phase.length === 0 || peqDragging()) return null;
    void m.freq;
    void m.magnitude;
    void m.phase;
    const raw = unwrap(m);
    const phSig = `${raw.phase![0]}:${raw.phase![raw.phase!.length - 1]}`;
    const peqSig = JSON.stringify(
      b.peqBands.map((p) => [p.freq_hz, p.gain_db, p.q, p.enabled, p.filter_type ?? "Peaking"]),
    );
    return `${measurementKey(raw)}|${phSig}|${exportSampleRate()}|${peqSig}`;
  };
  const netDecay = useCachedIpc(
    netDecayKey,
    peqNetDecayCache,
    peqNetDecayInFlight,
    () => {
      const b = band()!;
      const raw = unwrap(b.measurement!);
      const peqPayload = b.peqBands.map((p) => ({
        freq_hz: p.freq_hz, gain_db: p.gain_db, q: p.q, enabled: p.enabled, filter_type: p.filter_type ?? "Peaking",
      }));
      return invoke<(NetDecay | null)[]>("compute_peq_net_decay", {
        freq: raw.freq,
        magnitude: raw.magnitude,
        phase: raw.phase!,
        peqBands: peqPayload,
        sampleRate: exportSampleRate(),
      }).then((r) => ({ n: peqPayload.length, r }));
    },
    64,
  );
  const netOf = (i: number): NetDecay | null | undefined => {
    const nd = netDecay();
    return nd && nd.n === peqBands().length ? nd.r[i] : undefined;
  };
  const [pendingPeqIdx, setPendingPeqIdx] = createSignal<number | null>(null);

  // Reset pending highlight on band switch or when list is emptied/replaced
  createEffect(() => {
    band()?.id;
    setPendingPeqIdx(null);
  });
  createEffect(() => {
    if (peqBands().length === 0) setPendingPeqIdx(null);
  });

  function handleRemovePeq(idx: number) {
    const b = band();
    if (!b) return;
    if (pendingPeqIdx() === idx) setPendingPeqIdx(null);
    else if (pendingPeqIdx() != null && pendingPeqIdx()! > idx) setPendingPeqIdx(pendingPeqIdx()! - 1);
    if (selectedPeqIdx() === idx) setSelectedPeqIdx(null);
    else if (selectedPeqIdx() != null && selectedPeqIdx()! > idx)
      setSelectedPeqIdx(selectedPeqIdx()! - 1);
    removePeqBand(b.id, idx);
  }

  const isStale = () => {
    const b = band();
    return b ? peqStale(b) : false;
  };

  function commitZone(el: HTMLInputElement, i: number, field: "startHz" | "endHz") {
    const b = band();
    const z = b?.exclusionZones?.[i];
    if (!b || !z) return;
    const shown = String(Math.round(z[field]));
    const v = parseFloat(el.value);
    if (!Number.isFinite(v)) { rejectPeqInput(el, shown, L("Зона исключения: введите частоту в Гц", "Exclusion zone: enter a frequency in Hz")); return; }
    const c = Math.round(clampNum(v, F_MIN_WORK, F_MAX_WORK));
    const start = field === "startHz" ? c : z.startHz;
    const end = field === "endHz" ? c : z.endHz;
    if (start >= end) { rejectPeqInput(el, shown, L("Зона исключения: «От» должно быть меньше «До»", "Exclusion zone: “From” must be below “To”")); return; }
    el.value = String(c);
    if (c !== v) showToast(L(`Зона исключения: ${F_MIN_WORK}–${F_MAX_WORK} Гц`, `Exclusion zone: ${F_MIN_WORK}–${F_MAX_WORK} Hz`), "warn");
    if (c !== Math.round(z[field])) updateExclusionZone(b.id, i, { [field]: c });
  }

  function setPeqType(i: number, type: PeqFilterType) {
    const bd = band(); if (!bd) return;
    const cur = bd.peqBands[i];
    if (type === "LinkwitzTransform" && cur && !isLinkwitz(cur)) {
      const m = bd.measurement;
      const d = linkwitzDefaults(m?.freq ?? null, m?.magnitude ?? null, bd.target.low_pass?.freq_hz ?? 200);
      updatePeqBand(bd.id, i, { ...d, enabled: cur.enabled });
    } else updatePeqBand(bd.id, i, { filter_type: type });
  }

  function addManualFilter() {
    const b = band();
    if (!b) return;
    if (pendingPeqIdx() != null) commitPeqBand(b.id, pendingPeqIdx()!);
    addPeqBand(b.id, { freq_hz: 1000, gain_db: 0, q: 2.0, enabled: true, filter_type: "Peaking" });
    setPendingPeqIdx(0);
    setSelectedPeqIdx(0);
  }

  function addLinkwitz() {
    const bd = band(); if (!bd) return;
    if (pendingPeqIdx() != null) commitPeqBand(bd.id, pendingPeqIdx()!);
    const m = bd.measurement;
    addPeqBand(bd.id, linkwitzDefaults(m?.freq ?? null, m?.magnitude ?? null, bd.target.low_pass?.freq_hz ?? 200));
    setPendingPeqIdx(0);
    setSelectedPeqIdx(0);
  }

  function commitPeqField(el: HTMLInputElement, i: number, field: "freq_hz" | "gain_db" | "q") {
    const bd = band();
    const cur: PeqBand | undefined = bd?.peqBands[i];
    if (!bd || !cur) return;
    const v = parseFloat(el.value);
    if (field === "freq_hz") {
      if (Number.isFinite(v) && v >= 20 && v <= F_MAX_WORK) updatePeqBand(bd.id, i, { freq_hz: v });
      else rejectPeqInput(el, fmtPeqFreq(cur.freq_hz), PEQ_FREQ_HINT());
    } else if (field === "gain_db") {
      if (!Number.isFinite(v)) { rejectPeqInput(el, cur.gain_db.toFixed(1), peqGainHint()); return; }
      const { lo, hi } = peqGainLimits();
      const g = clampNum(v, lo, hi);
      if (g !== v) rejectPeqInput(el, g.toFixed(1), peqGainHint());
      updatePeqBand(bd.id, i, { gain_db: g });
    } else {
      if (Number.isFinite(v) && v >= PEQ_Q_MIN && v <= PEQ_Q_MAX) updatePeqBand(bd.id, i, { q: v });
      else rejectPeqInput(el, cur.q.toFixed(2), PEQ_Q_HINT);
    }
  }

  const peqWheel = (idx: () => number, field: "freq_hz" | "gain_db" | "q") => (el: HTMLInputElement) => attachFieldWheel(el, {
    onSteps: (steps, coarse) => {
      const i = idx();
      const bd = band(); const cur = bd?.peqBands[i]; if (!bd || !cur) return;
      if (!peqDragging()) { beginInteraction("PEQ wheel"); setPeqDragging(true); }
      const dir = Math.sign(steps); const n = Math.abs(steps); const mult = coarse ? 10 : 1;
      if (field === "freq_hz") {
        let f = cur.freq_hz;
        for (let k = 0; k < n; k++) f = clampNum(f + dir * Math.max(1, Math.round(f * 0.02)) * mult, 20, F_MAX_WORK);
        updatePeqBand(bd.id, i, { freq_hz: f });
      } else if (field === "gain_db") {
        const { lo, hi } = peqGainLimits();
        const g = clampNum(Math.round((cur.gain_db + steps * 0.1 * mult) * 10) / 10, lo, hi);
        updatePeqBand(bd.id, i, { gain_db: g });
      } else {
        const q = clampNum(Math.round((cur.q + steps * 0.1 * mult) * 10) / 10, PEQ_Q_MIN, PEQ_Q_MAX);
        updatePeqBand(bd.id, i, { q });
      }
    },
    onEnd: () => { if (peqDragging()) { setPeqDragging(false); commitInteraction(); } },
  });

  const optSummary = () => {
    const parts = [`±${tolerance().toFixed(1)} ${L("дБ", "dB")}`, `≤${maxBands()}`];
    if (peqSmoothFit()) parts.push(L("без отр.", "smooth"));
    return parts.join(" · ");
  };

  return (
    <div class="right-panel-section peq-section-root" classList={{ "peq-tab-stale": isStale() }}>
      <div class="rp-section-header">
        <span class="right-panel-title">PEQ</span>
        <Show when={band()}>
          <div class="rp-header-actions">
            <button
              type="button"
              class="tb-btn tb-btn-sm"
              onClick={addManualFilter}
              title={L("Добавить PEQ-фильтр вручную", "Add a PEQ filter manually")}
              aria-label={L("Добавить PEQ-фильтр вручную", "Add a PEQ filter manually")}
            >{L("+ Фильтр", "+ Filter")}</button>
            <button
              type="button"
              class="tb-btn tb-btn-sm"
              onClick={addLinkwitz}
              title={LT_TITLE()}
              aria-label={L("Добавить трансформацию Линквица", "Add Linkwitz transform")}
            >+ LT</button>
            <details class="studio-more"><summary aria-label={L("Действия PEQ","PEQ actions")}>•••</summary>
              <button type="button" class="tb-btn" disabled={!peqBands().length} onClick={async e=>{
                e.currentTarget.closest("details")!.open=false;
                const id=band()?.id;
                if(await askClear(L(`Удалить все фильтры PEQ этой полосы (${peqBands().length})?`,`Delete all PEQ filters in this band (${peqBands().length})?`),{kind:"warning"})&&band()?.id===id){setPendingPeqIdx(null);handleClearPeq();}
              }}>{L("Очистить PEQ полосы…","Clear band PEQ…")}</button>
            </details>
          </div>
        </Show>
      </div>

      <div class="rp-section-body peq-tab-content">
        <Show when={isStale()}>
          <PeqChangeList band={band()!} expanded />
        </Show>

        {/* Optimizer controls (only when band has a measurement) */}
        <Show when={band()?.measurement}>
          <div class="peq-opt-bar">
            <button
              type="button"
              class="tb-btn primary peq-opt-main-btn"
              onClick={() => { setPendingPeqIdx(null); openFit({id:band()?.id}); }}
              disabled={computing()}
              aria-busy={computing()}
            >
              <span class="btn-label-stack">
                <span classList={{ "btn-label-off": computing() }}>{L("Подобрать PEQ полосы…", "Fit band PEQ…")}</span>
                <span classList={{ "btn-label-off": !computing() }}>{L("Оптимизация…", "Optimizing…")}</span>
              </span>
            </button>
            <button
              type="button"
              class="tb-btn tb-btn-sm"
              onClick={() => { const b = band(); if (b) addExclusionZone(b.id, { startHz: 100, endHz: 200 }); }}
              title={L("Добавить частотную зону исключения из оптимизации", "Add frequency exclusion zone")}
              aria-label={L("Добавить зону исключения", "Add exclusion zone")}
            >{L("+ Искл.", "+ Excl.")}</button>
          </div>

          {/* Collapsible fit parameters */}
          <div class="peq-opt-card">
            <button
              type="button"
              class="peq-opt-disclosure"
              aria-expanded={optOpen()}
              onClick={() => setOptOpen(!optOpen())}
            >
              <span class="peq-opt-disc-title">
                <span class="peq-opt-chevron">{optOpen() ? "▾" : "▸"}</span>
                {L("Параметры подгонки", "Fit parameters")}
              </span>
              <span class="peq-opt-disc-summary">{optSummary()}</span>
            </button>

            <Show when={optOpen()}>
              <div class="peq-opt-body">
                <div class="fb-row"><label class="fb-label fb-label-wide">{L("Допуск", "Tolerance")}</label><NumberInput value={tolerance()} onChange={setTolerance} min={0.5} max={3.0} step={0.1} unit={L("дБ", "dB")} label={L("Допуск", "Tolerance")} /></div>
                <div class="fb-row"><label class="fb-label fb-label-wide">{L("Макс. фильтров", "Max filters")}</label><NumberInput value={maxBands()} onChange={(v: number) => setMaxBands(Math.round(v))} min={1} max={60} step={1} precision={0} label={L("Макс. фильтров", "Max filters")} /></div>
                <div class="fb-row"><label class="fb-label fb-label-wide">{L("Регуляризация", "Regularization")}</label><NumberInput value={gainRegularization()} onChange={setGainRegularization} min={0} max={1} step={0.001} precision={4} label={L("Регуляризация", "Regularization")} /></div>
                <div class="fb-row"><label class="fb-label fb-label-wide" title={L("Не ставить PEQ там, где цель на столько дБ ниже опорного уровня", "No PEQ where the target is this many dB below the reference level")}>{L("Порог, дБ", "Floor, dB")}</label><NumberInput value={peqFloor()} onChange={setPeqFloor} min={0} max={120} step={1} precision={0} label={L("Порог, дБ", "Floor, dB")} /></div>
                <div class="fb-row"><label class="fb-label fb-label-wide" title={L("Подъём PEQ только там, где цель не ниже опорного уровня на столько дБ; глубже — только подавление (0 — без ограничения)", "PEQ boosts only where the target is within this many dB of the reference; deeper — cuts only (0 — no limit)")}>{L("Подъём до, дБ", "Boost within, dB")}</label><NumberInput value={peqBoostFloor()} onChange={setPeqBoostFloor} min={0} max={120} step={1} precision={0} label={L("Подъём до, дБ", "Boost within, dB")} /></div>
                <div class="fb-row">
                  <label class="fb-label fb-label-wide">{L("Замер", "Measurement")}</label>
                  <span class="fb-checkbox" style={{ "margin-left": 0 }} title={L("Подбор по сглаженной АЧХ. Ниже 100 Гц — 1/6 октавы, от 100 Гц — 1/3. Отражения не удаляются.", "Fit the smoothed magnitude (1/6 octave below 100 Hz, 1/3 above). Reflections are not removed.")}
                    role="checkbox" tabIndex={0} aria-checked={peqSmoothFit()}
                    onKeyDown={checkboxKeys(() => setPeqSmoothFit(!peqSmoothFit()))}
                    onClick={() => setPeqSmoothFit(!peqSmoothFit())}>
                    <span class={`fb-check-box ${peqSmoothFit() ? "checked" : ""}`} />
                    <span class="fb-check-label">{L("Сгладить АЧХ", "Smooth response")}</span>
                  </span>
                </div>
                <div class="fb-row">
                  <label class="fb-label fb-label-wide" for="cp-peq-range">{L("Диапазон", "Range")}</label>
                  <select id="cp-peq-range" class="fb-select" value={peqRangeMode()} onChange={(e) => setPeqRangeMode(e.currentTarget.value as "auto" | "direct")}><option value="auto">{L("Авто", "Auto")}</option><option value="direct">{L("Заданный", "Manual")}</option></select>
                </div>
                {peqRangeMode() === "direct" ? (
                  <div class="fb-row"><label class="fb-label fb-label-wide">{L("Гц", "Hz")}</label><NumberInput value={peqDirectLow()} onChange={setPeqDirectLow} min={20} max={F_MAX_WORK} step={10} precision={0} label={L("Диапазон от, Гц", "Range from, Hz")} /><span class="range-dash">–</span><NumberInput value={peqDirectHigh()} onChange={setPeqDirectHigh} min={20} max={F_MAX_WORK} step={10} precision={0} label={L("Диапазон до, Гц", "Range to, Hz")} /></div>
                ) : (
                  <div class="fb-row"><label class="fb-label fb-label-wide">{L("Гц", "Hz")}</label><span class="align-range-info">{autoPeqRange() ? `${formatFreq(autoPeqRange()![0])}–${formatFreq(autoPeqRange()![1])}` : "—"}</span></div>
                )}
              </div>
            </Show>
          </div>

          {/* Active exclusion zones — always visible when non-empty */}
          <Show when={(band()?.exclusionZones?.length ?? 0) > 0}>
            <div class="peq-excl-card">
              <div class="peq-excl-header">
                <span>{L("Зоны исключения", "Exclusion zones")}</span>
              </div>
              <table class="peq-table peq-excl-table">
                <thead><tr><th>{L("От, Гц", "From, Hz")}</th><th>{L("До, Гц", "To, Hz")}</th><th></th></tr></thead>
                <tbody>
                  {(band()?.exclusionZones ?? []).map((z, i) => (
                    <tr>
                      <td><input class="peq-input" type="number" value={Math.round(z.startHz)} min={F_MIN_WORK} max={F_MAX_WORK} step={1}
                        aria-label={L(`Зона ${i + 1}: от, Гц`, `Zone ${i + 1}: from, Hz`)} onChange={(e) => commitZone(e.currentTarget, i, "startHz")} /></td>
                      <td><input class="peq-input" type="number" value={Math.round(z.endHz)} min={F_MIN_WORK} max={F_MAX_WORK} step={1}
                        aria-label={L(`Зона ${i + 1}: до, Гц`, `Zone ${i + 1}: to, Hz`)} onChange={(e) => commitZone(e.currentTarget, i, "endHz")} /></td>
                      <td><button class="peq-remove" onClick={() => { const b = band(); if (b) removeExclusionZone(b.id, i); }} aria-label={L("Удалить зону исключения", "Delete exclusion zone")} title={L("Удалить зону исключения", "Delete exclusion zone")}>×</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Show>
        </Show>

        <Show when={peqError()}><div class="align-error">{peqError()}</div></Show>

        <Show when={peqBands().length > 0}>
          <div class="align-status">
            {peqBands().length} {plural(peqBands().length, ["фильтр", "фильтра", "фильтров"], ["filter", "filters"])}
            {maxErr() != null ? L(` · макс. ошибка ${maxErr()!.toFixed(1)} дБ`, ` · max error ${maxErr()!.toFixed(1)} dB`) : ""}
            {iters() != null ? ` · ${iters()} ${plural(iters()!, ["итерация", "итерации", "итераций"], ["iteration", "iterations"])}` : ""}
          </div>
        </Show>

        {/* Single unified PEQ table — works BOTH with and without a measurement */}
        <Show when={peqBands().length > 0} fallback={
          <div class="meas-empty-card">{L("Нет фильтров PEQ", "No PEQ filters")}</div>
        }>
          <div class="peq-sidebar-table-scroll">
            <table class="peq-table">
              <thead>
                <tr>
                  <th></th>
                  <th>{L("Тип", "Type")}</th>
                  <th>{L("Гц", "Hz")}</th>
                  <th>{L("дБ", "dB")}</th>
                  <th>Q</th>
                  <th title={L("Время звона фильтра: за сколько мс его резонанс затухает до −60 дБ. Цвет — по итогу с замером: красная цифра — фильтр заметно удлиняет затухание на своей частоте (больше чем на четверть звона слуха), красная строка — больше чем на весь звон слуха.", "Filter ringing time: ms for its resonance to decay to −60 dB. Colour reflects the net result with the measurement: red number — the filter noticeably lengthens decay at its frequency (by over a quarter of the ear's ringing), red row — by more than the ear's whole ringing.")}>{L("мс", "ms")}</th>
                  <th></th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {peqBands().map((b, i) => {
                  const isPending = () => pendingPeqIdx() === i;
                  const halfMs = () => exportTaps() / 2 / exportSampleRate() * 1000;
                  const rv = () => peqNetVerdict(b, netOf(i), exportSampleRate(), halfMs());
                  return (
                    <tr
                      class={`${selectedPeqIdx() === i ? "peq-row-selected" : ""} ${isPending() ? "peq-row-pending" : ""} ${!b.enabled ? "peq-row-disabled" : ""} ${rv().level === "tolerant" ? "peq-row-ring" : ""}`}
                      onClick={() => setSelectedPeqIdx(selectedPeqIdx() === i ? null : i)}
                    >
                      <td><input type="checkbox" class="peq-toggle" checked={b.enabled} aria-label={L(`Фильтр ${i + 1} включён`, `Filter ${i + 1} enabled`)} onChange={(e) => { e.stopPropagation(); const bd = band(); if (bd) updatePeqBand(bd.id, i, { enabled: !b.enabled }); }} onClick={(e) => e.stopPropagation()} /></td>
                      <td><select class="peq-type-select" value={b.filter_type ?? "Peaking"} aria-label={L(`Фильтр ${i + 1}: тип`, `Filter ${i + 1}: type`)} onChange={(e) => { e.stopPropagation(); setPeqType(i, e.currentTarget.value as PeqFilterType); }} onClick={(e) => e.stopPropagation()}><option value="Peaking">PK</option><option value="LowShelf">LS</option><option value="HighShelf">HS</option><option value="LinkwitzTransform" title={LT_TITLE()}>LT</option></select></td>
                      <td><input class="peq-input" type="number" value={fmtPeqFreq(b.freq_hz)} min={20} max={F_MAX_WORK} step={1} ref={peqWheel(() => i, "freq_hz")} aria-label={L(`Фильтр ${i + 1}: частота, Гц`, `Filter ${i + 1}: frequency, Hz`)} onChange={(e) => commitPeqField(e.currentTarget, i, "freq_hz")} /></td>
                      <td><input class={`peq-input ${b.gain_db > 0 ? "peq-boost" : "peq-cut"}`} type="number" value={b.gain_db.toFixed(1)} min={peqGainLimits().lo} max={peqGainLimits().hi} step={0.1} ref={peqWheel(() => i, "gain_db")} aria-label={L(`Фильтр ${i + 1}: усиление, дБ`, `Filter ${i + 1}: gain, dB`)} onChange={(e) => commitPeqField(e.currentTarget, i, "gain_db")} /></td>
                      <td><input class="peq-input" type="number" value={b.q.toFixed(2)} min={PEQ_Q_MIN} max={PEQ_Q_MAX} step={0.1} ref={peqWheel(() => i, "q")} aria-label={L(`Фильтр ${i + 1}: Q`, `Filter ${i + 1}: Q`)} onChange={(e) => commitPeqField(e.currentTarget, i, "q")} /></td>
                      <td class={`peq-ring ${rv().level ? "peq-ring-bad" : ""}`} title={ringCellTitle(rv(), halfMs())}>
                        {Math.abs(b.gain_db) < 0.05 ? "" : fmtRingMs(rv().ms60)}
                      </td>
                      <td>{isLinkwitz(b) ? (
                        <span class="peq-theory" title={L(`Теоретическая правка: трансформация Линквица по предполагаемому спаду ЗЯ 12 дБ/окт (f0 ${b.freq_hz.toFixed(1)} Гц, Q0 ${b.q.toFixed(2)}) → ${linkwitzTargetHz(b).toFixed(1)} Гц, Q 0,71. Нижний край замера не учитывается.`,
                          `Theoretical: Linkwitz transform for an assumed sealed-box 12 dB/oct roll-off (f0 ${b.freq_hz.toFixed(1)} Hz, Q0 ${b.q.toFixed(2)}) → ${linkwitzTargetHz(b).toFixed(1)} Hz, Q 0.71. The measured bottom edge is ignored.`)}
                          aria-label={L("Теоретическая правка", "Theoretical correction")}>≈</span>
                      ) : b.enabled && b.q > qWarnAt(b.freq_hz) ? (
                        <button class="peq-warn-icon" title="" aria-label={L("Высокая добротность", "High Q")}
                          onClick={(e) => { e.stopPropagation(); openHighQPopup(b, i); }}>⚠</button>
                      ) : null}</td>
                      <td>
                        {isPending() ? (
                          <button
                            class="peq-commit"
                            aria-label={L("Добавить фильтр", "Add filter")}
                            title={L("Отсортировать и зафиксировать фильтр", "Sort and confirm filter")}
                            onClick={(e) => {
                              e.stopPropagation();
                              const bd = band();
                              if (bd) {
                                const ni = commitPeqBand(bd.id, i);
                                setPendingPeqIdx(null);
                                setSelectedPeqIdx(ni);
                              }
                            }}
                          >✓</button>
                        ) : (
                          <button
                            class="peq-remove"
                            onClick={(e) => { e.stopPropagation(); handleRemovePeq(i); }}
                            aria-label={L("Удалить фильтр", "Delete filter")}
                            title={L("Удалить фильтр", "Delete filter")}
                          >×</button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Show>
      </div>
    </div>
  );
}
