import {phaseRequest,displayRequest,bindPlot} from "../lib/plot-controls";
import { irGroupToggle } from "../lib/ir-visibility";
import { createEffect, createSignal, onCleanup, onMount, For, Index, Show, untrack } from "solid-js";
import { createStore } from "solid-js/store";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { invoke } from "@tauri-apps/api/core";
import type { PeqBand, WindowType } from "../lib/types";
import { appState, activeBand, isSum, plotTab, setPlotTab, selectedPeqIdx, setSelectedPeqIdx, setBandLowPass, addPeqBand, exportHybridPhase, freqSnapshots, setFreqSnapshots, peqDragging, setPeqDragging, updatePeqBand, commitPeqBand, bandsVersion, exportSampleRate, setExportSampleRate, exportTaps, setExportTaps, exportWindow, setExportWindow, firIterations, firFreqWeighting, firNarrowbandLimit, firNbSmoothingOct, firNbMaxExcess, firMaxBoost, firNoiseFloor, exportMetrics, setExportMetrics, plotSnapshots, addPlotSnapshot, clearPlotSnapshots, setBandSmoothing, beginInteraction, commitInteraction, needAutoFit, setNeedAutoFit } from "../stores/bands";
import type { SmoothingMode, BandState } from "../stores/bands";
import { computeFloorBounce } from "../lib/floor-bounce";
import { firExportRequest } from "../lib/fir-export";
import { STANDARD_SAMPLE_RATES, STANDARD_TAPS, F_MIN_WORK, F_MAX_WORK, F_MAX_REF } from "../lib/types";
import { preRingZoneMs } from "../lib/pre-ring";
import { analyzePreRing, ringZone, exportPhaseLabel } from "../lib/export-metrics";
import ExportMetricsBar from "./ExportMetricsBar";
import { FirWindowOptions, openFirSettings } from "./FirSettingsDialog";
import { passbandRange } from "../lib/band-evaluator/extension";
import { highQIndices } from "../lib/peq-quality";

import {
  SUM_TARGET_COLOR, SUM_TARGET_PHASE_COLOR, SUM_CORRECTED_COLOR, SUM_MEAS_COLOR,
  FREQ_SNAP_COLORS, bandColorFamily, wrapPhase, fmtFreq, computeGroupDelay,
  subsonicMagDb, bandNestedOverlayMagDb, unwrapDegrees,
  PEQ_COLOR, PEQ_HOVER_COLOR, PEQ_DRAG_COLOR, PEQ_BASE_COLOR,
  DEFAULT_GD_COLORS, DEFAULT_EXPORT_COLORS,
  irDataCacheKey,
  keptLogXRange, zoomSpanAllowed, ZOOM_MAX_SPAN_DB, ZOOM_MAX_SPAN_GD_MS,
  freqAxisTicks,
} from "../lib/plot-helpers";
import { hasActiveSubsonicProtect, cloneFilterConfig } from "../lib/types";
import { evaluateBandFull, evaluateSum } from "../lib/band-evaluator";
import { coherentSum, targetCarriesDelay } from "../lib/band-evaluator/sum";
import { buildCommonGrid, interpOnGrid, interpPhaseOnGrid, resampleOnLogGrid } from "../lib/band-evaluator/grid";
import { bandRequestKey } from "../lib/band-evaluator/cache";
import { edge,setEdge,matrix,setMatrix,axisTools,setAxisTools,selectSection } from "../stores/studio";
import { junction } from "./Junction";
import SumStrip from "./SumStrip";
import { L, lang } from "../lib/i18n";
import { polarityPhase, polarityAmplitude, phaseEnteringSum, sumGroupDelayMs, sumHfRefDelaySeconds, shiftPhaseByRefDelay, maskStopbandPhase, fitMagRange, fitExportMagRange, peqHandleDb, peqGainAfterDrag, pointInBox, captureFreqSnapshotsFromChart, type FitSeries } from "../lib/plot-display";
import { attachFieldWheel, newWheelAccumulator, wheelSteps } from "../lib/wheel-step";


// ---------------------------------------------------------------------------
// Crossover point: band[i] LP ↔ band[i+1] HP
// ---------------------------------------------------------------------------
interface CrossoverPoint {
  bandIndex: number;   // index of band with LP
  bandId: string;
  freq: number;        // LP freq_hz
  dbLevel: number;     // dB at crossover freq (for Y position on chart)
}

function getCrossovers(): CrossoverPoint[] {
  const pts: CrossoverPoint[] = [];
  const bands = appState.bands;
  for (let i = 0; i < bands.length - 1; i++) {
    const b = bands[i];
    if (b.linkedToNext && b.target.low_pass) {
      pts.push({
        bandIndex: i,
        bandId: b.id,
        freq: b.target.low_pass.freq_hz,
        dbLevel: 0, // enriched later in renderSumMode
      });
    }
  }
  return pts;
}

function fmtCrossoverFreq(f: number): string {
  if (f >= 10000) return (f / 1000).toFixed(1) + "k";
  if (f >= 1000) return (f / 1000).toFixed(2).replace(/\.?0+$/, "") + "k";
  return Math.round(f).toString();
}

// Описание серии для кастомной легенды SUM
interface LegendEntry {
  label: string;
  color: string;
  dash: boolean;
  visible: boolean;
  seriesIdx: number;
  category: "measurement" | "target" | "corrected" | "peq" | "snapshot" | "fir" | "corrfir";
}

// Per-band IR/Step data for SUM mode rendering
interface IrBandData {
  bandName: string;
  bandColor: string;
  timeMs: number[];
  impulse: number[];
  step: number[];
}

export default function FrequencyPlot() {
  let containerRef: HTMLDivElement | undefined;
  let chart: uPlot | undefined;
  let renderGen = 0; // generation counter to discard stale async renders

  // Map to store original stroke colors for series (for stroke=transparent toggle)
  // Key: seriesIdx, Value: original stroke color string
  const origStrokes = new Map<number, string>();

  // Safe series visibility toggle: uses stroke=transparent instead of setSeries
  // to avoid uPlot internal scale recalculation (which breaks zoom).
  // setSeries({ show }) is only safe on the freq and export tabs, where scales
  // use range functions.
  function safeToggleSeries(seriesIdx: number, visible: boolean, needsRedraw = true) {
    if (!chart || seriesIdx < 1 || seriesIdx >= chart.series.length) return;
    const s = chart.series[seriesIdx] as any;
    const pTab = plotTab();

    if (pTab === "freq" || pTab === "export") {
      // Freq/Export: scales use range functions → setSeries is safe
      chart.setSeries(seriesIdx, { show: visible });
    } else {
      // IR/Step/GD: stroke=transparent approach (no scale recalc)
      if (visible) {
        const orig = origStrokes.get(seriesIdx);
        if (orig) s.stroke = orig;
      } else {
        // Save original stroke before hiding
        const cur = typeof s.stroke === "string" ? s.stroke : null;
        if (cur && cur !== "transparent" && !origStrokes.has(seriesIdx)) {
          origStrokes.set(seriesIdx, cur);
        }
        s.stroke = "transparent";
      }
      if (needsRedraw) chart.redraw(false, false);
    }
  }

  // Cache original strokes from series opts (call with the uSeries array BEFORE chart creation)
  function cacheOrigStrokes(seriesOpts?: uPlot.Series[]) {
    origStrokes.clear();
    const src = seriesOpts ?? (chart ? chart.series : []);
    for (let si = 1; si < src.length; si++) {
      const s = src[si] as any;
      const stroke = typeof s.stroke === "string" ? s.stroke : null;
      if (stroke && stroke !== "transparent") origStrokes.set(si, stroke);
    }
  }

  // Mutable Y-scale state — updated by buttons, used by range function
  let curMagMin = -100;
  let curMagMax = 100;
  // Y-zoom anchor: passband reference level (adaptive to HP/LP filters, or 0 dB without measurements)
  let zoomCenter = 0;

  // Phase Y-scale state
  let curPhaseMin = -190;
  let curPhaseMax = 190;

  // Persisted scales across chart rebuilds (saved before destroy in main effect)
  let persistedMagMin: number | null = null;
  let persistedMagMax: number | null = null;
  let persistedXMin: number | null = null;
  let persistedXMax: number | null = null;
  let userHasZoomed = false; // true once user zooms manually

  // PEQ dot markers — mutable, updated during drag
  let activePeqDots: { seriesIdx: number; dataIndices: Set<number> } | null = null;
  /** b141.140: the export file's normalization gain (dB) applied to the PEQ
   *  curve and its handles — the PEQ as it ends up in the file, which peaks at
   *  0 dB. Set on each full render of the band chart; held during a drag. */
  let peqFileShiftDb = 0;
  /** b141.104 (audit 4.25): the band whose SPL chart is on screen (null for
   *  Σ and the other tabs). The PEQ fast path edits that chart in place, so
   *  it must never run for another band. */
  let chartBandId: string | null = null;

  // IR/Step mutable Y scale (like curMagMin/Max for freq)
  let irCurYMin = -120;
  let irCurYMax = 120;
  let irCurXMin = -30;
  let irCurXMax = 30;

  // GD scale persistence across rebuilds (toggle redraw)
  let gdUserYMin: number | null = null;
  let gdUserYMax: number | null = null;
  // b141.150: GD mutable Y scale. A static uPlot range array is a constant
  // function — setScale was ignored, so ± / ▲▼ / FIT did nothing on GD.
  let gdCurYMin = -5;
  let gdCurYMax = 20;

  // Zoom history for undo (right-click). b141.104 (audit 4.11): one stack
  // per tab — a shared one restored the ms range of IR on the log-Hz SPL
  // axis (empty chart). Each entry holds the tab's own Y scale.
  type ZoomEntry = { xMin: number; xMax: number; yMin: number; yMax: number; phaseMin: number; phaseMax: number };
  const zoomStacks: Record<string, ZoomEntry[]> = {};
  const zoomStack = (): ZoomEntry[] => (zoomStacks[plotTab()] ??= []);
  const yScaleKey = (tab: string) => (tab === "freq" || tab === "export") ? "mag" : "y";
  function pushZoom() {
    if (!chart) return;
    const tab = plotTab();
    const xs = chart.scales["x"];
    const ys = chart.scales[yScaleKey(tab)];
    if (xs?.min != null && xs?.max != null && ys?.min != null && ys?.max != null) {
      const st = zoomStack();
      st.push({ xMin: xs.min, xMax: xs.max, yMin: ys.min, yMax: ys.max, phaseMin: curPhaseMin, phaseMax: curPhaseMax });
      if (st.length > 20) st.shift();
    }
  }
  function popZoom() {
    const st = zoomStack();
    if (!chart || st.length === 0) return;
    const prev = st.pop()!;
    const pTab = plotTab();
    if (pTab === "freq" || pTab === "export") {
      curMagMin = prev.yMin;
      curMagMax = prev.yMax;
      curPhaseMin = prev.phaseMin;
      curPhaseMax = prev.phaseMax;
      chart.setScale("x", { min: prev.xMin, max: prev.xMax });
      chart.setScale("mag", { min: curMagMin, max: curMagMax });
      chart.setScale("phase", { min: curPhaseMin, max: curPhaseMax });
      return;
    }
    if (pTab === "ir") {
      irCurXMin = prev.xMin;
      irCurXMax = prev.xMax;
      irCurYMin = prev.yMin;
      irCurYMax = prev.yMax;
    }
    if (pTab === "gd") { gdCurYMin = prev.yMin; gdCurYMax = prev.yMax; }
    chart.setScale("x", { min: prev.xMin, max: prev.xMax });
    chart.setScale("y", { min: prev.yMin, max: prev.yMax });
  }

  // Zoom box state (Ctrl+drag)
  let zoomBoxActive = false;
  let zoomBoxStartX = 0;
  let zoomBoxStartY = 0;
  let zoomBoxEl: HTMLDivElement | null = null;

  const [cursorFreq, setCursorFreq] = createSignal("—");

  // b141.61: what each band's WAV lacks of the N/2 leading zeros (a tail that
  // did not fit), seconds. The delay IN THE CONVOLVER is this + the alignment,
  // which is read live at render (b141.74).
  // Computed from the exact FIR the WAV export ships (same evaluator cache),
  // shown under the Σ DELAY fields when it differs from them.
  const [convDelays, setConvDelays] = createSignal<Record<string, number>>({});
  let convGen = 0;
  let convTimer: ReturnType<typeof setTimeout> | null = null;
  onCleanup(() => { if (convTimer) clearTimeout(convTimer); });
  createEffect(() => {
    if (!isSum() || (plotTab() !== "freq" && plotTab() !== "ir") || peqDragging()) return;
    // Read every DSP-relevant FIR input synchronously (alignmentDelay cancels out
    // of the WAV shortfall, so editing DELAY never triggers a FIR re-evaluation).
    const taps = exportTaps(), sr = exportSampleRate();
    const reqs = appState.bands
      .filter((b) => b.targetEnabled)
      .map((b) => {
        const req = firExportRequest(b, { omitImpulse: true });
        bandRequestKey(req);
        return { id: b.id, req };
      });
    if (convTimer) clearTimeout(convTimer);
    const gen = ++convGen;
    convTimer = setTimeout(async () => {
      convTimer = null;
      if (gen !== convGen) return;
      const out: Record<string, number> = {};
      const half = Math.floor(taps / 2);
      await Promise.all(reqs.map(async (r) => {
        try {
          const res = await evaluateBandFull(r.req);
          if (res.fir) out[r.id] = Math.max(0, half - res.fir.wavDelaySamples) / sr;
        } catch (e) {
          console.warn("[Σ convolver delay] FIR failed:", e);
        }
      }));
      if (gen !== convGen) return;
      const prev = untrack(convDelays);
      const ok = Object.keys(out).length === Object.keys(prev).length
        && Object.keys(out).every((k) => prev[k] === out[k]);
      if (!ok) setConvDelays(out);
    }, 400);
  });
  const [cursorSPL, setCursorSPL] = createSignal("—");
  const [cursorPhase, setCursorPhase] = createSignal("—");
  // Per-curve values at cursor position: { label, color, value, unit }
  const [cursorValues, setCursorValues] = createSignal<{ label: string; color: string; value: string }[]>([]);

  // Snapshot system: IR/Step, GD, Export keep last curves per category;
  // Freq (АЧХ) captures WYSIWYG curves directly from live chart.data (b142).
  // IR/Step snapshot data — per-category LINEAR (pre-dB), peak-aligned
  const lastIrData: { timeMs: number[]; impulse: number[]; step: number[] } = { timeMs: [], impulse: [], step: [] };
  const lastIrMeasData: { timeMs: number[]; impulse: number[]; step: number[] } = { timeMs: [], impulse: [], step: [] };
  const lastIrTargetData: { timeMs: number[]; impulse: number[]; step: number[] } = { timeMs: [], impulse: [], step: [] };
  const lastIrCorrData: { timeMs: number[]; impulse: number[]; step: number[] } = { timeMs: [], impulse: [], step: [] };
  // GD snapshot data (corrected GD)
  const lastGdData: { freq: number[]; gdMs: number[] } = { freq: [], gdMs: [] };
  // Export snapshot data (FIR curve)
  const lastExportData: { freq: number[]; mag: number[]; phase: (number | null)[] } = { freq: [], mag: [], phase: [] };
  // b141.104 (audit 4.5/4.22): the band the last*Data above belong to, per
  // tab. Null while a render for another band is still computing — SNAP
  // then takes nothing instead of the previous band's curves.
  let lastIrBandId: string | null = null;
  let lastGdBandId: string | null = null;
  let lastExportBandId: string | null = null;
  let exportRenderGen = 0;

  function takeFreqSnapshot() {
    const band = activeBand();
    if (!band || !chart || chartBandId !== band.id) return;
    const next = captureFreqSnapshotsFromChart(
      chart.data as readonly (ArrayLike<number | null | undefined> | undefined)[],
      legendEntries,
      freqSnapshots(band.id),
      FREQ_SNAP_COLORS,
    );
    if (!next) return;
    setFreqSnapshots(band.id, next);
  }

  function clearFreqSnapshots() {
    const band = activeBand();
    if (!band) return;
    for (const k of [...bandVisMap.keys()]) {
      if (/^Snap \d+/.test(k)) bandVisMap.delete(k);
    }
    setFreqSnapshots(band.id, []);
  }

  function takeSnapshot() {
    const band = activeBand();
    if (!band) return;
    const tab = plotTab();
    if (tab === "freq") { takeFreqSnapshot(); return; }
    const existing = plotSnapshots(band.id, tab);
    // Count snap groups (unique "Snap N" prefixes), not individual entries
    const snapNums = new Set(existing.map(s => s.label.match(/Snap (\d+)/)?.[1]).filter(Boolean));
    const groupIdx = snapNums.size;
    const color = FREQ_SNAP_COLORS[groupIdx % FREQ_SNAP_COLORS.length];
    const label = `Snap ${groupIdx + 1}`;
    if (tab === "ir") {
      if (lastIrBandId !== band.id) return;
      // Use bandVisMap as source of truth for visibility (not chart.series.show — avoids async race)
      const isVis = (lbl: string) => bandVisMap.get(lbl) !== false;
      // Capture ALL visible categories (not just highest-priority)
      const categories = [
        { key: "Corr", irLbl: "Corrected IR", stLbl: "Corrected Step", data: lastIrCorrData },
        { key: "Tgt", irLbl: "Target IR", stLbl: "Target Step", data: lastIrTargetData },
        { key: "Meas", irLbl: "Measurement IR", stLbl: "Measurement Step", data: lastIrMeasData },
      ];
      let captured = 0;
      for (const cat of categories) {
        const hasIr = isVis(cat.irLbl) && cat.data.impulse.length > 0;
        const hasSt = isVis(cat.stLbl) && cat.data.step.length > 0;
        if (!hasIr && !hasSt) continue;
        // Count visible categories to decide if suffix needed
        captured++;
      }
      if (captured === 0) return;
      const needSuffix = captured > 1;
      for (const cat of categories) {
        const hasIr = isVis(cat.irLbl) && cat.data.impulse.length > 0;
        const hasSt = isVis(cat.stLbl) && cat.data.step.length > 0;
        if (!hasIr && !hasSt) continue;
        const snapLabel = needSuffix ? `${label} ${cat.key}` : label;
        addPlotSnapshot(band.id, {
          label: snapLabel, color, tab: "ir", timeMs: [...cat.data.timeMs],
          impulse: hasIr ? [...cat.data.impulse] : undefined,
          step: hasSt ? [...cat.data.step] : undefined,
        });
      }
    } else if (tab === "gd" && lastGdBandId === band.id && lastGdData.freq.length > 0 && lastGdData.gdMs.length > 0) {
      addPlotSnapshot(band.id, { label, color, tab: "gd", freq: [...lastGdData.freq], gdMs: [...lastGdData.gdMs] });
    } else if (tab === "export" && lastExportBandId === band.id && lastExportData.freq.length > 0) {
      const hasMag = showExpFir() && lastExportData.mag.length > 0;
      const hasPh = showExpFirPh() && lastExportData.phase.length > 0;
      if (!hasMag && !hasPh) return;
      addPlotSnapshot(band.id, {
        label, color, tab: "export", freq: [...lastExportData.freq],
        exportMag: hasMag ? [...lastExportData.mag] : undefined,
        exportPhase: hasPh ? lastExportData.phase.map((v) => v ?? NaN) : undefined,
      });
    }
    // Trigger re-render to show snapshot on chart (preserve scales)
    redrawSnapshotTab(tab);
  }

  /** b141.104 (audit 4.17): SNAP/CLR show at once on every tab — the redraw
   *  used to exist for IR only, GD and Export waited for the next rebuild. */
  function redrawSnapshotTab(tab: string) {
    if (tab === "ir") irToggleRedraw();
    else if (tab === "gd") gdToggleRedraw();
    else if (tab === "export") exportRedraw();
  }

  function clearSnapshots() {
    const band = activeBand();
    if (!band) return;
    const tab = plotTab();
    for (const k of [...bandVisMap.keys()]) {
      if (/^Snap \d+/.test(k)) bandVisMap.delete(k);
    }
    if (tab === "export") expSnapVis.clear();
    if (tab === "freq") { clearFreqSnapshots(); return; }
    clearPlotSnapshots(band.id, tab);
    // Trigger re-render to remove snapshot curves from chart (preserve scales)
    redrawSnapshotTab(tab);
  }
  const snapshotList=()=>plotTab()==="freq"?freqSnapshots(activeBand()?.id??""):plotSnapshots(activeBand()?.id??"",plotTab());
  bindPlot({
    get:()=>({band:appState.activeBandId,tab:plotTab(),display:{
      axis_tools:axisTools(),ir_db:irDbMode(),ir_masking:irShowMasking(),sum_auto:sumPhaseAutoRef(),
      sum_ref_ms:sumPhaseAutoRef()?sumAutoRefDelayMs():sumPhaseManualRefMs(),
      sum_subsonic:sumShowSubsonic(),sum_nested:sumShowNested(),
      export_model:showExpModel(),export_model_phase:showExpModelPh(),export_fir:showExpFir(),export_fir_phase:showExpFirPh(),
      export_snapshots:expSnapGroups()},sum:isSum(),legend:legendEntries.map(e=>({label:e.label,visible:e.visible})),
      phase_bounds:["freq","export"].includes(plotTab())?{min:curPhaseMin,max:curPhaseMax}:null,
      phase_span_deg:[10,720],snapshots:snapshotList().length,snapshot_labels:snapshotList().map(s=>s.label),
      axes:chart?Object.fromEntries(Object.entries(chart.scales).map(([k,v])=>[k,{min:v.min,max:v.max}])):null}),
    apply:a=>{
      if(!chart)throw Error("Chart unavailable");
      const phase=phaseRequest(a,plotTab());
      switch(a.action){
        case "display":{
          const control=displayRequest(a,plotTab(),isSum()),v=a.visible!;
          switch(control){
            case "axis_tools":setAxisTools(v);break;
            case "ir_db":if(v!==irDbMode()){setIrDbMode(v);zoomStacks.ir=[];irToggleRedrawAutoY()}break;
            case "ir_masking":setIrShowMasking(v);irToggleRedraw();break;
            case "sum_auto":if(!v&&sumPhaseAutoRef())setSumPhaseManualRefMs(0);setSumPhaseAutoRef(v);break;
            case "sum_ref_ms":setSumPhaseManualRefMs(Math.round(a.ref_ms!*1000)/1000);setSumPhaseAutoRef(false);break;
            case "sum_nested":case "sum_subsonic":{
              const kind=control==="sum_nested"?"nested":"subsonic";
              if(v&&!chart.series.some(s=>(s as any)._sumOverlay===kind))throw Error("Overlay unavailable");
              if(v!==(kind==="nested"?sumShowNested():sumShowSubsonic()))toggleSumOverlay(kind);
              break;
            }
            case "export_snapshot":case "export_snapshot_phase":{
              const i=a.index??-1,g=expSnapGroups()[i],ph=control==="export_snapshot_phase";
              const idx=ph?g?.phIdx:g?.magIdx;
              if(!g||g.num!==a.label||idx==null)throw Error("Refresh plot snapshots");
              expSnapVis.set("Snap "+g.num+":"+(ph?"ph":"mag"),v);
              safeToggleSeries(idx,v);
              setExpSnapGroups(old=>old.map((x,j)=>j===i?{...x,[ph?"phOn":"magOn"]:v}:x));break;
            }
            case "export_model":setShowExpModel(v);safeToggleSeries(1,v);break;
            case "export_fir":setShowExpFir(v);safeToggleSeries(2,v);break;
            case "export_model_phase":setShowExpModelPh(v);safeToggleSeries(3,v);break;
            case "export_fir_phase":setShowExpFirPh(v);safeToggleSeries(4,v);break;
          }
          break;
        }
        case "fit":fitData();break;
        case "undo_zoom":popZoom();break;
        case "snapshot":{
          const before=snapshotList().length;takeSnapshot();
          if(snapshotList().length===before)throw Error("Snapshot unavailable or limit reached");
          break;
        }
        case "clear":clearSnapshots();break;
        case "visible":{
          const e=legendEntries[a.index??-1];
          if(!e||e.label!==a.label||a.visible===undefined)throw Error("Refresh plot legend");
          if(a.visible!==e.visible)toggleLegendEntry(a.index!);
          break;
        }
        case "zoom":{
          const r=a.bounds;
          if(phase&&!r){pushZoom();setPhaseRange(phase.min,phase.max);break}
          if(!r||r.xmin>=r.xmax||r.ymin>=r.ymax||plotTab()!=="ir"&&r.xmin<=0)throw Error("Invalid axes");
          pushZoom();
          const tab=plotTab();
          if(tab==="ir"){irCurXMin=r.xmin;irCurXMax=r.xmax;irCurYMin=r.ymin;irCurYMax=r.ymax}
          else if(tab==="gd"){gdCurYMin=r.ymin;gdCurYMax=r.ymax}
          else {curMagMin=r.ymin;curMagMax=r.ymax}
          chart.setScale("x",{min:r.xmin,max:r.xmax});
          chart.setScale(yScaleKey(tab),{min:r.ymin,max:r.ymax});
          if(phase)setPhaseRange(phase.min,phase.max);
          break;
        }
      }
    }
  });
  const [legendEntries, setLegendEntries] = createStore<LegendEntry[]>([]);
  const [showLegend, setShowLegend] = createSignal(false);

  // IR/Step tab options — matrix: [meas/target/corrected] × [ir/step]
  const [irDbMode, setIrDbMode] = createSignal(false);
  const [irShowMasking, setIrShowMasking] = createSignal(true);

  // Σ SPL+Phase display reference time t₀ (a7): anchors HF phase by default so
  // causal convolver delays / time-of-flight do not wrap phase across 2–20 kHz.
  const [sumPhaseAutoRef, setSumPhaseAutoRef] = createSignal(true);
  const [sumPhaseManualRefMs, setSumPhaseManualRefMs] = createSignal(0);
  const [sumAutoRefDelayMs, setSumAutoRefDelayMs] = createSignal(0);
  // Σ SPL overlay toggles for protective (subsonic) and nested crossover curves (a9).
  const [sumShowSubsonic, setSumShowSubsonic] = createSignal(false);
  const [sumShowNested, setSumShowNested] = createSignal(false);
  function toggleSumOverlay(kind: "subsonic" | "nested") {
    const next = kind === "subsonic" ? !sumShowSubsonic() : !sumShowNested();
    if (kind === "subsonic") setSumShowSubsonic(next);
    else setSumShowNested(next);
    if (!chart) return;
    for (let si = 1; si < chart.series.length; si++) {
      if ((chart.series[si] as any)?._sumOverlay === kind) {
        chart.setSeries(si, { show: next });
      }
    }
  }

  // Force IR/Step re-render (incremented when the underlying DATA changes)
  const [irRenderTrigger, setIrRenderTrigger] = createSignal(0);
  // b141.24 (audit): redraw-only trigger. Legend visibility, dB/Lin, ZONES and
  // snapshot toggles change nothing about the impulses — they used to go
  // through irRenderTrigger and re-ran the whole DSP: ~65 IPC calls per click
  // (4 bands × measurement/target/corrected + 3 sums), 0.3–1.5 s of frozen UI
  // for a checkbox. renderIrStepChart reads visibility, snapshots and the dB
  // mode itself, so replaying it over the cached curves is enough.
  const [irRedrawTrigger, setIrRedrawTrigger] = createSignal(0);
  /** Last set of curves handed to renderIrStepChart, with the identity of the
   *  data they describe. A redraw is served from here only when that identity
   *  still matches; anything else falls back to a full recompute. */
  let lastIrChart: { key: string; args: Parameters<typeof renderIrStepChart> } | null = null;

  // GD colors and visibility
  const defaultGdColors = DEFAULT_GD_COLORS;
  const [gdColors, setGdColors] = createSignal(defaultGdColors);
  const [showGdMeas, setShowGdMeas] = createSignal(true);
  const [showGdTarget, setShowGdTarget] = createSignal(true);
  const [showGdCorr, setShowGdCorr] = createSignal(true);
  // Export colors derived from band
  const [exportColors, setExportColors] = createSignal(DEFAULT_EXPORT_COLORS);
  // Export loading indicator
  const [exportComputing, setExportComputing] = createSignal(false);
  /** b141.36: which FIR pipeline built the exported band. The analytical
   *  cascade never reads the window setting, so the Win dropdown is
   *  disabled while it is the active route instead of silently doing
   *  nothing. Set from the evaluator result — never re-derived here. */
  const [exportFirRoute, setExportFirRoute] = createSignal<"iir" | "cepstral" | null>(null);
  const windowIsInert = () => exportFirRoute() === "iir";
  // Export legend visibility
  const [showExpModel, setShowExpModel] = createSignal(true);
  const [showExpFir, setShowExpFir] = createSignal(true);
  const [showExpModelPh, setShowExpModelPh] = createSignal(true);
  const [showExpFirPh, setShowExpFirPh] = createSignal(true);
  const expSnapVis = new Map<string, boolean>();
  const [expSnapGroups, setExpSnapGroups] = createSignal<{
    num: string; color: string; magIdx: number | null; phIdx: number | null; magOn: boolean; phOn: boolean;
  }[]>([]);

  // Persistent visibility — two maps for different modes:
  // SUM mode: by label (each band has its own curves like "Band 1 tgt", "Band 2 tgt")
  // Band mode: by category key (labels change per band, categories don't)
  let sumVisMap = new Map<string, boolean>();
  let bandVisMap = new Map<string, boolean>();
  // Reactive set of excluded band names for SUM IR/Step coherent sum
  const [irExcludedBands, setIrExcludedBands] = createSignal<Set<string>>(new Set());

  /** Key for band-mode visibility persistence — use label directly.
   *  Labels are stable across bands: "Measurement", "Target", "PEQ Corrected", etc. */
  function catKey(e: LegendEntry): string {
    return e.label;
  }

  /** b141.104 (audit 4.13/4.14): a phase curve's legend entry — every phase
   *  label ends in «°». The dash style is NOT the criterion: «Meas (ext)» /
   *  «Corr (ext)» are dashed magnitude curves. */
  function isPhaseEntry(e: LegendEntry): boolean {
    return e.label.endsWith("\u00B0");
  }

  // Crossover drag state
  const [hoveredXo, setHoveredXo] = createSignal<number | null>(null); // index in crossovers array
  const [draggingXo, setDraggingXo] = createSignal<number | null>(null);
  const [dragFreq, setDragFreq] = createSignal<number | null>(null); // visual override during drag
  let currentCrossovers: CrossoverPoint[] = []; // cached for mouse handlers

  // b141.146: the Σ strip under the plot ties each crossover card to its point.
  // Client X of every point drawn, by the id of the band whose low-pass it is;
  // published from the draw hook, so zoom, pan, drag and resize all update it.
  const [xoX, setXoX] = createSignal<Record<string, number>>({});
  function publishXoX(next: Record<string, number>) {
    const cur = untrack(xoX);
    const a = Object.keys(cur), b = Object.keys(next);
    if (a.length === b.length && b.every((k) => cur[k] != null && Math.abs(cur[k] - next[k]) < 0.5)) return;
    setXoX(next);
  }
  // Only the SPL chart of the Σ view draws the points.
  createEffect(() => { if (!isSum() || plotTab() !== "freq") setXoX({}); });
  /** The crossover hovered or dragged on the plot, as the id of its band. */
  const hotXoBand = (): string | null => {
    const i = draggingXo() ?? hoveredXo();
    return i == null ? null : currentCrossovers[i]?.bandId ?? null;
  };
  /** A card of the strip is hovered: light its line on the plot. */
  function hoverXoBand(bandId: string | null) {
    if (draggingXo() != null) return;
    const i = bandId == null ? -1 : currentCrossovers.findIndex((x) => x.bandId === bandId);
    const next = i >= 0 ? i : null;
    if (next === hoveredXo()) return;
    setHoveredXo(next);
    if (chart && plotTab() === "freq") chart.redraw(false, false);
  }

  function zoomY(factor: number) {
    if (!chart) return;
    const pTab = plotTab();
    const yKey = (pTab === "freq" || pTab === "export") ? "mag" : "y";
    const s = chart.scales[yKey];
    if (!s || s.min == null || s.max == null) return;
    pushZoom();
    let newMin: number, newMax: number;
    if (pTab === "freq" || pTab === "export") {
      // Anchor 0 dB at 20% from top — zoom expands/contracts below
      const totalRange = (s.max - s.min) * factor;
      if (!zoomSpanAllowed(totalRange, factor, ZOOM_MAX_SPAN_DB)) { zoomStack().pop(); return; }
      newMax = 0 + totalRange * 0.2;
      newMin = 0 - totalRange * 0.8;
    } else {
      const center = (s.min + s.max) / 2;
      const half = ((s.max - s.min) / 2) * factor;
      if (!zoomSpanAllowed(half * 2, factor, pTab === "gd" ? ZOOM_MAX_SPAN_GD_MS : ZOOM_MAX_SPAN_DB)) { zoomStack().pop(); return; }
      newMin = center - half;
      newMax = center + half;
    }
    if (pTab === "freq" || pTab === "export") { curMagMin = newMin; curMagMax = newMax; }
    else if (pTab === "ir") { irCurYMin = newMin; irCurYMax = newMax; }
    else if (pTab === "gd") { gdCurYMin = newMin; gdCurYMax = newMax; }
    chart.setScale(yKey, { min: newMin, max: newMax });
  }

  function scrollY(direction: number) {
    if (!chart) return;
    const pTab = plotTab();
    const yKey = (pTab === "freq" || pTab === "export") ? "mag" : "y";
    const s = chart.scales[yKey];
    if (!s || s.min == null || s.max == null) return;
    const range = s.max - s.min;
    const step = range * 0.2 * direction;
    const newMin = s.min + step;
    const newMax = s.max + step;
    if (pTab === "freq" || pTab === "export") { curMagMin = newMin; curMagMax = newMax; }
    else if (pTab === "ir") { irCurYMin = newMin; irCurYMax = newMax; }
    else if (pTab === "gd") { gdCurYMin = newMin; gdCurYMax = newMax; }
    chart.setScale(yKey, { min: newMin, max: newMax });
  }

  function zoomX(factor: number) {
    if (!chart) return;
    pushZoom();
    const s = chart.scales["x"];
    if (!s || s.min == null || s.max == null) { zoomStack().pop(); return; }
    const pTab = plotTab();
    if (pTab === "freq" || pTab === "gd" || pTab === "export") {
      // Log scale zoom
      if (s.min <= 0) { zoomStack().pop(); return; }
      const logMin = Math.log10(s.min);
      const logMax = Math.log10(s.max);
      const logCenter = (logMin + logMax) / 2;
      const logHalf = ((logMax - logMin) / 2) * factor;
      chart.setScale("x", { min: Math.max(1, Math.pow(10, logCenter - logHalf)), max: Math.min(100000, Math.pow(10, logCenter + logHalf)) });
    } else {
      // Linear scale zoom (IR/Step)
      const center = (s.min + s.max) / 2;
      const half = ((s.max - s.min) / 2) * factor;
      irCurXMin = center - half;
      irCurXMax = center + half;
      chart.setScale("x", { min: irCurXMin, max: irCurXMax });
    }
  }

  function scrollX(direction: number) {
    if (!chart) return;
    const s = chart.scales["x"];
    if (!s || s.min == null || s.max == null) return;
    const pTab = plotTab();
    if (pTab === "freq" || pTab === "gd" || pTab === "export") {
      if (s.min <= 0) return;
      const logMin = Math.log10(s.min);
      const logMax = Math.log10(s.max);
      const step = (logMax - logMin) * 0.15 * direction;
      chart.setScale("x", { min: Math.max(1, Math.pow(10, logMin + step)), max: Math.min(100000, Math.pow(10, logMax + step)) });
    } else {
      const range = s.max - s.min;
      const step = range * 0.15 * direction;
      irCurXMin = s.min + step;
      irCurXMax = s.max + step;
      chart.setScale("x", { min: irCurXMin, max: irCurXMax });
    }
  }

  function fitData() {
    if (!chart) return;
    const pTab = plotTab();
    pushZoom();
    if (pTab === "freq" || pTab === "export") {
      // b141.104 (audit 4.12/4.18): fit the curves on THIS chart that are
      // visible now — Export used the range last computed on SPL, and SPL
      // the one from its last rebuild (hidden curves included).
      const ser: FitSeries[] = [];
      for (let si = 1; si < chart.series.length; si++) {
        const sr = chart.series[si] as any;
        ser.push({ values: (chart.data[si] ?? []) as (number | null)[], visible: sr.show !== false && sr.scale === "mag" });
      }
      const r = pTab === "export" ? fitExportMagRange(ser) : fitMagRange(ser);
      if (r) { curMagMin = r.min; curMagMax = r.max; }
      chart.setScale("mag", { min: curMagMin, max: curMagMax });
      curPhaseMin = -190;
      curPhaseMax = 190;
      chart.setScale("phase", { min: curPhaseMin, max: curPhaseMax });
      chart.setScale("x", { min: F_MIN_WORK, max: F_MAX_WORK });
    } else if (pTab === "gd") {
      chart.setScale("x", { min: F_MIN_WORK, max: F_MAX_WORK });
      // Y auto from data
      let gdMin = Infinity, gdMax = -Infinity;
      for (let si = 1; si < chart.data.length; si++) {
        if (!(chart.series[si] as any)?.show) continue;
        const arr = chart.data[si];
        if (!arr) continue;
        for (const v of arr) { if (v != null && isFinite(v as number)) { if ((v as number) < gdMin) gdMin = v as number; if ((v as number) > gdMax) gdMax = v as number; } }
      }
      if (isFinite(gdMin) && isFinite(gdMax)) {
        const pad = Math.max(0.5, (gdMax - gdMin) * 0.1);
        gdCurYMin = gdMin - pad; gdCurYMax = gdMax + pad;
        chart.setScale("y", { min: gdCurYMin, max: gdCurYMax });
      }
    } else {
      // IR/Step — fit ±30ms around peak
      const d = chart.data[0];
      const ir = chart.data[1];
      if (d && d.length > 0 && ir) {
        let pkIdx = 0, pkVal = 0;
        for (let i = 0; i < ir.length; i++) { const v = ir[i]; if (v != null && Math.abs(v as number) > pkVal) { pkVal = Math.abs(v as number); pkIdx = i; } }
        const pkT = d[pkIdx] as number;
        irCurXMin = pkT - 30;
        irCurXMax = pkT + 30;
        chart.setScale("x", { min: irCurXMin, max: irCurXMax });
      }
      // Compute Y range from visible series data only
      let yMin = Infinity, yMax = -Infinity;
      for (let si = 1; si < chart.data.length; si++) {
        if (!(chart.series[si] as any)?.show) continue; // skip hidden
        const arr = chart.data[si];
        if (!arr) continue;
        for (const v of arr) {
          if (v != null && v > -190) {
            if (v < yMin) yMin = v;
            if (v > yMax) yMax = v;
          }
        }
      }
      if (isFinite(yMin) && isFinite(yMax)) {
        const pad = Math.max(0.05, (yMax - yMin) * 0.05);
        irCurYMin = yMin - pad;
        irCurYMax = yMax + pad;
        chart.setScale("y", { min: irCurYMin, max: irCurYMax });
      }
    }
  }

  function zoomPhase(factor: number) {
    if (!chart) return;
    pushZoom();
    const center = (curPhaseMin + curPhaseMax) / 2;
    const half = ((curPhaseMax - curPhaseMin) / 2) * factor;
    if (half * 2 < 10 || half * 2 > 720) { zoomStack().pop(); return; }
    setPhaseRange(center-half,center+half);
  }
  function setPhaseRange(min:number,max:number){
    curPhaseMin=min;curPhaseMax=max;
    chart?.setScale("phase",{min,max});
  }

  function scrollPhase(direction: number) {
    if (!chart) return;
    const range = curPhaseMax - curPhaseMin;
    const step = range * 0.2 * direction;
    curPhaseMin += step;
    curPhaseMax += step;
    chart.setScale("phase", { min: curPhaseMin, max: curPhaseMax });
  }

  // Zoom box handlers (Ctrl+drag)
  function handleZoomBoxDown(e: MouseEvent) {
    if (!e.ctrlKey && !e.metaKey) return;
    if (!chart || !containerRef) return;
    e.preventDefault();
    pushZoom();
    zoomBoxActive = true;
    const rect = containerRef.getBoundingClientRect();
    zoomBoxStartX = e.clientX - rect.left;
    zoomBoxStartY = e.clientY - rect.top;
    // Create overlay element
    if (!zoomBoxEl) {
      zoomBoxEl = document.createElement("div");
      zoomBoxEl.className = "zoom-box";
      containerRef.appendChild(zoomBoxEl);
    }
    zoomBoxEl.style.display = "block";
    zoomBoxEl.style.left = zoomBoxStartX + "px";
    zoomBoxEl.style.top = zoomBoxStartY + "px";
    zoomBoxEl.style.width = "0";
    zoomBoxEl.style.height = "0";
  }

  function handleZoomBoxMove(e: MouseEvent) {
    if (!zoomBoxActive || !zoomBoxEl || !containerRef) return;
    const rect = containerRef.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const left = Math.min(zoomBoxStartX, x);
    const top = Math.min(zoomBoxStartY, y);
    const w = Math.abs(x - zoomBoxStartX);
    const h = Math.abs(y - zoomBoxStartY);
    zoomBoxEl.style.left = left + "px";
    zoomBoxEl.style.top = top + "px";
    zoomBoxEl.style.width = w + "px";
    zoomBoxEl.style.height = h + "px";
  }

  function handleZoomBoxUp(e: MouseEvent) {
    if (!zoomBoxActive || !chart || !containerRef) return;
    zoomBoxActive = false;
    if (zoomBoxEl) zoomBoxEl.style.display = "none";

    const rect = containerRef.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const x1 = Math.min(zoomBoxStartX, x);
    const x2 = Math.max(zoomBoxStartX, x);
    const y1 = Math.min(zoomBoxStartY, y);
    const y2 = Math.max(zoomBoxStartY, y);

    // Min size threshold (10px)
    if (x2 - x1 < 10 || y2 - y1 < 10) { zoomStack().pop(); return; }

    // Convert pixel positions to data values via uPlot
    // b141.104: the tab's own Y scale — IR/Step and GD have no "mag" scale
    // and a linear (ms) X axis on IR may be negative.
    const pTab = plotTab();
    const yKey = yScaleKey(pTab);
    const fMin = chart.posToVal(x1, "x");
    const fMax = chart.posToVal(x2, "x");
    const magMax2 = chart.posToVal(y1, yKey);
    const magMin2 = chart.posToVal(y2, yKey);

    if (isFinite(fMin) && isFinite(fMax) && (pTab === "ir" || fMin > 0) && fMax > fMin) {
      if (pTab === "ir") {
        irCurXMin = fMin;
        irCurXMax = fMax;
      }
      chart.setScale("x", { min: fMin, max: fMax });
    }
    if (isFinite(magMin2) && isFinite(magMax2) && magMax2 > magMin2) {
      if (yKey === "mag") { curMagMin = magMin2; curMagMax = magMax2; }
      else if (pTab === "ir") { irCurYMin = magMin2; irCurYMax = magMax2; }
      else if (pTab === "gd") { gdCurYMin = magMin2; gdCurYMax = magMax2; }
      chart.setScale(yKey, { min: magMin2, max: magMax2 });
    }
  }

  // Right-click = undo zoom
  function handleContextMenu(e: MouseEvent) {
    if (!chart) return;
    e.preventDefault();
    popZoom();
  }

  // Переключение видимости серии через легенду
  function toggleLegendEntry(idx: number) {
    const entry = legendEntries[idx];
    const newVis = !entry.visible;
    const pTab = plotTab();

    setLegendEntries(idx, "visible", newVis);
    const onFreq = pTab === "freq";
    // On freq tab: toggle chart series directly (safe — range functions protect scales)
    if (onFreq && chart) {
      chart.setSeries(entry.seriesIdx, { show: newVis });
    }
    // On IR/Step/GD: save visibility state, trigger rebuild keeping Y scale steady (a9)
    if (pTab === "ir") {
      if (isSum()) sumVisMap.set(entry.label, newVis);
      else bandVisMap.set(catKey(entry), newVis);
      irToggleRedraw();
      return;
    }
    if (pTab === "gd") {
      if (entry.category === "measurement") setShowGdMeas(newVis);
      else if (entry.category === "target") setShowGdTarget(newVis);
      else if (entry.category === "corrected") setShowGdCorr(newVis);
      else bandVisMap.set(catKey(entry), newVis);
      gdToggleRedraw();
      return;
    }
    if (isSum()) {
      sumVisMap.set(entry.label, newVis);
      // Also toggle paired phase series (mag ↔ phase)
      if (!entry.label.endsWith(" \u00B0")) {
        const phaseSuffix = " \u00B0";
        for (let pi = 0; pi < legendEntries.length; pi++) {
          const pe = legendEntries[pi];
          if (pe.category === entry.category && pe.label === entry.label + phaseSuffix) {
            if (pe.visible !== newVis) {
              setLegendEntries(pi, "visible", newVis);
              if (onFreq && chart) chart.setSeries(pe.seriesIdx, { show: newVis });
              sumVisMap.set(pe.label, newVis);
            }
            break;
          }
        }
        const sigmaPhaseMap: Record<string, string> = {
          "\u03A3 corrected": "\u03A3 corr \u00B0",
          "\u03A3 meas": "\u03A3 meas \u00B0",
          "\u03A3 \u0446\u0435\u043B\u044C": "\u03A3 \u0446\u0435\u043B\u044C \u00B0", // b141.4: "\u03A3 \u0446\u0435\u043B\u044C" (was stale "\u03A3 target")
        };
        const sigmaPhLabel = sigmaPhaseMap[entry.label];
        if (sigmaPhLabel) {
          for (let pi = 0; pi < legendEntries.length; pi++) {
            if (legendEntries[pi].label === sigmaPhLabel) {
              if (legendEntries[pi].visible !== newVis) {
                setLegendEntries(pi, "visible", newVis);
                if (onFreq && chart) chart.setSeries(legendEntries[pi].seriesIdx, { show: newVis });
                sumVisMap.set(sigmaPhLabel, newVis);
              }
              break;
            }
          }
        }
      }
      // IR/Step/GD already returned above with full rebuild
    } else {
      bandVisMap.set(catKey(entry), newVis);
    }
  }

  function isBandColumnActive(colName: string): boolean {
    const pTab = plotTab();
    if (pTab === "gd") return false;
    if (pTab === "ir") {
      const hasAny = legendEntries.some((e) =>
        (e.label === colName + " IR" || e.label === colName + " Step"
          || e.label === colName + " tgt IR" || e.label === colName + " tgt Step"
          || (e.label.startsWith(colName + " corr+XO") && (e.label.endsWith(" IR") || e.label.endsWith(" Step"))))
        && e.visible);
      return hasAny;
    }
    return legendEntries.some((e) =>
      (e.label === colName || e.label === colName + " \u00B0"
        || e.label === colName + " tgt" || e.label === colName + " tgt \u00B0"
        || e.label === colName + " FIR" || e.label === colName + " FIR \u00B0"
        || e.label.startsWith(colName + " corr+XO"))
      && e.visible);
  }

  // Toggle all series for a given band column in SUM mode
  function toggleColumn(colName: string) {
    const pTab = plotTab();
    const onIrStep = pTab === "ir";
    const onGd = pTab === "gd";

    const matching: number[] = [];
    for (let i = 0; i < legendEntries.length; i++) {
      const e = legendEntries[i];
      if (colName === "\u03A3") {
        if (e.label.startsWith("\u03A3")) matching.push(i);
      } else if (onIrStep) {
        // IR/Step: match all entries for this band name (IR+Step for meas/tgt/corr)
        if (e.label === colName + " IR" || e.label === colName + " Step"
          || e.label === colName + " tgt IR" || e.label === colName + " tgt Step"
          || (e.label.startsWith(colName + " corr+XO") && e.label.endsWith(" IR")) || (e.label.startsWith(colName + " corr+XO") && e.label.endsWith(" Step"))) matching.push(i);
      } else if (!onGd) {
        // b141.104 (audit 4.21): the band's target phase and FIR curve too.
        if (e.label === colName || e.label === colName + " \u00B0"
          || e.label === colName + " tgt" || e.label === colName + " tgt \u00B0"
          || e.label === colName + " FIR" || e.label === colName + " FIR \u00B0"
          || e.label.startsWith(colName + " corr+XO") || e.label === colName + " corr+XO \u00B0") matching.push(i);
      }
    }
    if (matching.length === 0 && !(isSum() && (onIrStep || onGd) && colName !== "\u03A3")) return;
    const allOn = matching.length > 0
      ? matching.every(i => legendEntries[i].visible)
      : !irExcludedBands().has(colName);
    const newVis = !allOn;
    const onFreq = pTab === "freq";
    for (const i of matching) {
      if (legendEntries[i].visible !== newVis) {
        setLegendEntries(i, "visible", newVis);
        if (onFreq && chart) chart.setSeries(legendEntries[i].seriesIdx, { show: newVis });
        if (onGd) {
          const cat = legendEntries[i].category;
          if (cat === "measurement") setShowGdMeas(newVis);
          else if (cat === "target") setShowGdTarget(newVis);
          else if (cat === "corrected") setShowGdCorr(newVis);
        } else if (isSum()) {
          sumVisMap.set(legendEntries[i].label, newVis);
        } else {
          bandVisMap.set(catKey(legendEntries[i]), newVis);
        }
      }
    }
    if (onGd && colName === "\u03A3") {
      gdToggleRedraw();
      return;
    }
    if (isSum() && onIrStep && colName === "\u03A3") {
      irToggleRedraw();
      return;
    }
    if(onIrStep)irToggleRedraw();
  }

  // Toggle all IR or all Step series at once (header click in legend table)
  function toggleAllIrOrStep(suffix: "IR" | "Step") {
    const {indices:scopedMatching, visible:newVis} = irGroupToggle(legendEntries,suffix);
    if (!scopedMatching.length) return;
    const empty = !legendEntries.some(e=>e.visible);
    for (const i of scopedMatching) {
      if (legendEntries[i].visible !== newVis) {
        setLegendEntries(i, "visible", newVis);
        if (isSum()) sumVisMap.set(legendEntries[i].label, newVis);
        else bandVisMap.set(catKey(legendEntries[i]), newVis);
      }
    }
    if (empty) irToggleRedrawAutoY();
    else irToggleRedraw();
  }

  // Find a legend entry for a specific [bandName, category] cell
  // On IR/Step tab: returns the IR entry (the Step entry is toggled via pairing in toggleLegendEntry)
  function findCellEntry(colName: string, cat: "measurement" | "target" | "corrected" | "fir" | "corrfir"): LegendEntry | undefined {
    const pTab = plotTab();
    const onIrStep = pTab === "ir";
    for (let i = 0; i < legendEntries.length; i++) {
      const e = legendEntries[i];
      if (e.category !== cat) continue;
      if (colName === "\u03A3") {
        if (onIrStep) {
          // Return the IR entry for this Σ category
          if (e.label.startsWith("\u03A3") && e.label.endsWith(" IR")) return e;
        } else {
          if (e.label.startsWith("\u03A3")) return e;
        }
      } else {
        // Band column — match by band name prefix
        if (onIrStep) {
          // IR/Step: match per-band IR entry
          if (cat === "measurement" && e.label === colName + " IR") return e;
          if (cat === "target" && e.label === colName + " tgt IR") return e;
          if (cat === "corrected" && e.label.startsWith(colName + " corr+XO") && e.label.endsWith(" IR")) return e;
        } else {
          if (cat === "measurement" && e.label === colName) return e;
          if (cat === "target" && e.label === colName + " tgt") return e;
          if (cat === "corrected" && e.label.startsWith(colName + " corr+XO") && !e.label.endsWith(" \u00B0")) return e;
          if (cat === "corrfir" && e.label === colName + " FIR") return e;
        }
      }
    }
    return undefined;
  }

  // Find both IR and Step entries for a cell (IR/Step tab only)
  function findCellEntryPair(colName: string, cat: "measurement" | "target" | "corrected" | "fir" | "corrfir"): { ir: LegendEntry | undefined; step: LegendEntry | undefined } {
    let ir: LegendEntry | undefined, step: LegendEntry | undefined;
    for (let i = 0; i < legendEntries.length; i++) {
      const e = legendEntries[i];
      if (e.category !== cat) continue;

      const isIR = e.label.endsWith(" IR");
      const isStep = e.label.endsWith(" Step");
      let matches = false;
      if (colName === "\u03A3") {
        matches = e.label.startsWith("\u03A3");
      } else {
        if (cat === "measurement") matches = e.label.startsWith(colName + " ");
        else if (cat === "target") matches = e.label.startsWith(colName + " tgt ");
        else matches = e.label.startsWith(colName + " corr+XO ");
      }
      if (matches && isIR) ir = e;
      if (matches && isStep) step = e;
    }
    return { ir, step };
  }

  const summedOutput=()=>legendEntries.some(e=>e.label==="Σ corr FIR")?"corrfir":"corrected";
  const sumLayers=[
    {name:()=>L("Полосы","Bands"),pick:(e:LegendEntry)=>e.category===summedOutput()&&!isPhaseEntry(e)&&!e.label.startsWith("Σ ")},
    {name:()=>L("Цель","Target"),pick:(e:LegendEntry)=>e.category==="target"&&!isPhaseEntry(e)&&e.label.startsWith("Σ ")},
    {name:()=>L("Фаза","Phase"),pick:(e:LegendEntry)=>e.category===summedOutput()&&isPhaseEntry(e)}
  ];
  // Переключение всей категории (targets / measurements / corrected)
  function toggleCategory(cat: "measurement" | "target" | "corrected" | "peq" | "fir" | "corrfir") {
    toggleEntries((e) => e.category === cat);
  }

  /** Toggle every legend entry matching `pick` together: all on → all off,
   *  otherwise all on (a category column, or b141.88 a SPL/Phase row). */
  function toggleEntries(pick: (e: LegendEntry) => boolean) {
    const pTab = plotTab();

    const indices: number[] = [];
    for (let i = 0; i < legendEntries.length; i++) {
      if (pick(legendEntries[i])) indices.push(i);
    }
    if (indices.length === 0) return;
    const allOn = indices.every(i => legendEntries[i].visible);
    const newVis = !allOn;
    const onFreq = pTab === "freq";
    for (const i of indices) {
      if (legendEntries[i].visible !== newVis) {
        setLegendEntries(i, "visible", newVis);
        // Freq: inline toggle (safe with range functions)
        if (onFreq && chart) chart.setSeries(legendEntries[i].seriesIdx, { show: newVis });
        if (isSum()) {
          sumVisMap.set(legendEntries[i].label, newVis);
        } else {
          bandVisMap.set(catKey(legendEntries[i]), newVis);
        }
      }
    }
    // IR/Step: rebuild from cached curves keeping current Y scale steady (a9)
    if (pTab === "ir") {
      irToggleRedraw();
    } else if (pTab === "gd") {
      for (const i of indices) {
        const cat = legendEntries[i].category;
        if (cat === "measurement") setShowGdMeas(newVis);
        else if (cat === "target") setShowGdTarget(newVis);
        else if (cat === "corrected") setShowGdCorr(newVis);
      }
      gdToggleRedraw();
    }
  }

  // ----------------------------------------------------------------
  // Универсальный рендерер чарта
  // ----------------------------------------------------------------
  function detachZoomBoxWindowListeners() {
    window.removeEventListener("mousemove", handleZoomBoxMove);
    window.removeEventListener("mouseup", handleZoomBoxUp);
    zoomBoxActive = false;
    if (zoomBoxEl) zoomBoxEl.style.display = "none";
  }

  interface RenderInput {
    freq: number[];
    uSeries: uPlot.Series[];
    uData: (number | null)[][];
    hasMeasurements: boolean;
    legend?: LegendEntry[];
    floorBounceNulls?: number[]; // частоты деструктивных интерференций floor bounce
    crossovers?: CrossoverPoint[]; // crossover points for SUM view
  }

  function renderChart(input: RenderInput) {
    if (!containerRef || input.uData.length !== input.uSeries.length) return;

    // Авто-FIT: при needAutoFit не сохраняем старый масштаб
    const doAutoFit = needAutoFit();
    if (doAutoFit) setNeedAutoFit(false);

    let savedMagMin: number | null = null;
    let savedMagMax: number | null = null;
    let savedXMin: number | null = null;
    let savedXMax: number | null = null;

    if (chart && chart.scales["mag"] && !doAutoFit) {
      const ms = chart.scales["mag"];
      if (ms?.min != null && ms?.max != null) { savedMagMin = ms.min; savedMagMax = ms.max; }
      const xs = chart.scales["x"];
      if (xs?.min != null && xs?.max != null) { savedXMin = xs.min; savedXMax = xs.max; }
    }
    // Fallback: use persisted scales from main effect (chart was already destroyed)
    if (savedMagMin == null && !doAutoFit && persistedMagMin != null) {
      savedMagMin = persistedMagMin;
      savedMagMax = persistedMagMax;
    }
    if (savedXMin == null && !doAutoFit && persistedXMin != null) {
      savedXMin = persistedXMin;
      savedXMax = persistedXMax;
    }
    // Discard non-positive X scales (from IR/GD linear chart) — log freq scale needs x > 0
    if (savedXMin != null && savedXMin <= 0) { savedXMin = null; savedXMax = null; }
    // Defer old chart cleanup — destroy AFTER new chart is created to avoid visual gap
    const oldChart = chart;
    if (oldChart) {
      if (oldChart.over) {
        oldChart.over.removeEventListener("mousemove", handleXoMouseMove);
        oldChart.over.removeEventListener("mousedown", handleXoMouseDown);
        oldChart.over.removeEventListener("dblclick", handleXoDblClick);
        oldChart.over.removeEventListener("dblclick", handlePeqDblClick);
        oldChart.over.removeEventListener("mousedown", handlePeqMouseDown);
        oldChart.over.removeEventListener("mousemove", handlePeqHover);
        oldChart.over.removeEventListener("wheel", handlePeqWheel);
        oldChart.over.removeEventListener("mousedown", handleZoomBoxDown);
        oldChart.over.removeEventListener("contextmenu", handleContextMenu);
      }
      window.removeEventListener("mousemove", handleZoomBoxMove);
      window.removeEventListener("mouseup", handleZoomBoxUp);
    }
    chart = undefined;

    const rect = containerRef.getBoundingClientRect();
    const w = Math.max(rect.width, 400);
    const h = Math.max(rect.height, 200);

    const yLabel = input.hasMeasurements ? "dBr" : "dB";

    const axes: uPlot.Axis[] = [
      {
        stroke: "#9b9ba6",
        grid: { stroke: "rgba(255,255,255,0.12)" },
        ticks: { stroke: "rgba(255,255,255,0.20)" },
        ...(freqAxisTicks as Partial<uPlot.Axis>),
      },
      {
        label: yLabel, scale: "mag", stroke: "#9b9ba6",
        grid: { stroke: "rgba(255,255,255,0.12)" },
        ticks: { stroke: "rgba(255,255,255,0.20)" },
        values: (_u: uPlot, vals: number[]) => {
          if (!vals || vals.length < 2) return vals.map(v => v == null ? "" : v.toFixed(0));
          // Adaptive decimals: increase precision until no duplicate labels
          for (let dec = 0; dec <= 2; dec++) {
            const labels = vals.map(v => v == null ? "" : v.toFixed(dec));
            const nonEmpty = labels.filter(s => s !== "");
            if (new Set(nonEmpty).size === nonEmpty.length && vals.every((v,i)=>v==null||Math.abs(v-Number(labels[i]))<1e-7)) return labels;
          }
          // Still duplicates at 2 decimals — hide duplicates, keep first occurrence
          const labels = vals.map(v => v == null ? "" : v.toFixed(2));
          const seen = new Set<string>();
          return labels.map(s => {
            if (s === "" || seen.has(s)) return "";
            seen.add(s);
            return s;
          });
        },
        size: 55,
      },
      {
        // b141.4: distinct cool-violet hue so the right (phase) scale reads as
        // separate from the left (magnitude) axis \u2014 reinforces "phase = dashed".
        label: L("Фаза (°)", "Phase (°)"), scale: "phase", side: 1, stroke: "#a99ad0",
        grid: { show: false },
        ticks: { stroke: "rgba(169,154,208,0.30)" },
      },
    ];

    // Restore previous legend visibility:
    // SUM mode → by label (each band has unique labels like "Band 1 tgt")
    // Band mode → by category key (labels change per band, categories don't)
    const inSum = isSum();
    const prevVisMap = new Map<string, boolean>();
    if (inSum && sumVisMap.size > 0 && input.legend) {
      for (const e of input.legend) {
        if (sumVisMap.has(e.label)) prevVisMap.set(e.label, sumVisMap.get(e.label)!);
      }
    } else if (!inSum && bandVisMap.size > 0 && input.legend) {
      for (const e of input.legend) {
        const key = catKey(e);
        if (bandVisMap.has(key)) prevVisMap.set(e.label, bandVisMap.get(key)!);
      }
    }

    let mergedLegend: LegendEntry[] | undefined;
    if (input.legend && input.legend.length > 0) {
      mergedLegend = input.legend.map((e) => {
        // If we have a saved visibility state, always use it (user's explicit choice)
        if (prevVisMap.has(e.label)) {
          return { ...e, visible: prevVisMap.get(e.label)! };
        }
        // Start with the design goal, editable EQ and one resulting response.
        // The measured response remains the fallback on an uncorrected band.
        if (!inSum && plotTab()==="freq" && e.category!=="snapshot") {
          const output=input.legend!.some(x=>x.category==="corrfir")?"corrfir":
            input.legend!.some(x=>x.category==="corrected")?"corrected":"measurement";
          return {...e,visible:!isPhaseEntry(e) &&
            (e.category===output || e.category==="target" || e.category==="peq")};
        }
        // Otherwise use the default from renderBandMode/renderSumMode
        return e;
      });
      // Apply show to series
      for (const entry of mergedLegend) {
        if (input.uSeries[entry.seriesIdx]) {
          (input.uSeries[entry.seriesIdx] as any).show = entry.visible;
        }
      }
    }

    // Fit range (mag series only, values ≤ −200 dB ignored): 0 dB at 20 %
    // from the top, bottom from the data minimum. b141.104 (audit 4.18): over
    // the VISIBLE curves (applied just above) and with the top raised to the
    // highest point — Σ with hidden band targets fitted −150…+37, and a +8 dB
    // hump was cut at +5.
    const fitSeries: FitSeries[] = [];
    for (let i = 1; i < input.uSeries.length; i++) {
      const sr = input.uSeries[i] as any;
      fitSeries.push({ values: input.uData[i] ?? [], visible: sr.show !== false && sr.scale === "mag" });
    }
    const fit = fitMagRange(fitSeries);
    curMagMin = savedMagMin ?? fit.min;
    curMagMax = savedMagMax ?? fit.max;

    const allSeries = input.uSeries;
    const legForCursor = mergedLegend ?? input.legend ?? [];
    const labelBySeries = new Map<number, string>();
    for (const le of legForCursor) labelBySeries.set(le.seriesIdx, le.label);
    let lastFreqCursorIdx: number | null | undefined = undefined;

    const opts: uPlot.Options = {
      width: w, height: h, series: allSeries,
      scales: {
        x: { distr: 3, log: 10, min: savedXMin ?? F_MIN_WORK, max: savedXMax ?? F_MAX_WORK },
        mag: { auto: false, range: () => [curMagMin, curMagMax] as uPlot.Range.MinMax },
        phase: { auto: false, range: () => [curPhaseMin, curPhaseMax] as uPlot.Range.MinMax },
      },
      axes,
      legend: { show: false },
      cursor: { drag: { x: false, y: false, setScale: false } },
      hooks: {
        setCursor: [
          (u: uPlot) => {
            const idx = u.cursor.idx;
            if (idx === lastFreqCursorIdx) return;
            lastFreqCursorIdx = idx;
            if (idx == null || idx < 0 || idx >= u.data[0].length) {
              setCursorFreq("—"); setCursorSPL("—"); setCursorPhase("—");
              setCursorValues([]);
              return;
            }
            const f = u.data[0][idx];
            setCursorFreq(f != null ? fmtFreq(f) : "—");

            // Collect values for all visible series
            const vals: { label: string; color: string; value: string }[] = [];
            let firstSPL: string | null = null;
            let firstPhase: string | null = null;

            for (let si = 1; si < u.series.length; si++) {
              if (!u.series[si].show) continue;
              const orig = allSeries[si] as any;
              if (!orig) continue;
              const v = u.data[si]?.[idx];
              if (v == null || !isFinite(v)) continue;
              const isMag = orig.scale === "mag";
              const isPhase = orig.scale === "phase";
              const unit = isMag ? " " + yLabel : isPhase ? "°" : ""; // b141.104 (4.15): dB without measurements
              const formatted = v.toFixed(1) + unit;
              const color = orig.stroke ?? "#ccc";
              const label = labelBySeries.get(si) ?? orig.label ?? `s${si}`;

              vals.push({ label, color, value: formatted });

              if (isMag && !firstSPL) firstSPL = formatted;
              if (isPhase && !firstPhase) firstPhase = formatted;
            }

            setCursorSPL(firstSPL ?? "—");
            setCursorPhase(firstPhase ?? "—");
            setCursorValues(vals);
          },
        ],
        draw: [
          // Floor bounce overlay: рисуем вертикальные полосы на null-частотах
          (u: uPlot) => {
            const nullFreqs = input.floorBounceNulls;
            if (!nullFreqs || nullFreqs.length === 0) return;
            const ctx = u.ctx;
            const plotLeft = u.bbox.left;
            const plotTop = u.bbox.top;
            const plotWidth = u.bbox.width;
            const plotHeight = u.bbox.height;

            ctx.save();
            ctx.fillStyle = "rgba(255, 165, 0, 0.12)";

            for (const f of nullFreqs) {
              const xPos = u.valToPos(f, "x", true);
              if (xPos < plotLeft || xPos > plotLeft + plotWidth) continue;
              // Ширина полосы: ~2% от plot width, min 2px
              const bandWidth = Math.max(2, plotWidth * 0.015);
              ctx.fillRect(xPos - bandWidth / 2, plotTop, bandWidth, plotHeight);
            }

            ctx.restore();
          },
          // Exclusion zones — semi-transparent gray bands
          (u: uPlot) => {
            const bd = activeBand();
            if (!bd?.exclusionZones?.length) return;
            const ctx = u.ctx;
            const plotLeft = u.bbox.left;
            const plotTop = u.bbox.top;
            const plotHeight = u.bbox.height;
            const plotRight = plotLeft + u.bbox.width;

            ctx.save();

            ctx.fillStyle = "rgba(128, 128, 128, 0.15)";
            for (const zone of bd.exclusionZones) {
              const x1 = u.valToPos(zone.startHz, "x", true);
              const x2 = u.valToPos(zone.endHz, "x", true);
              const left = Math.max(x1, plotLeft);
              const right = Math.min(x2, plotRight);
              if (right > left) {
                ctx.fillRect(left, plotTop, right - left, plotHeight);
              }
            }

            ctx.restore();
          },
          // PEQ bands — vertical dashed lines for all enabled bands
          (u: uPlot) => {
            const bd = activeBand();
            if (!bd?.peqBands?.length) return;
            const selIdx = selectedPeqIdx();
            const ctx = u.ctx;
            const plotLeft = u.bbox.left;
            const plotTop = u.bbox.top;
            const plotRight = plotLeft + u.bbox.width;
            const plotBottom = plotTop + u.bbox.height;
            const dpr = devicePixelRatio || 1;

            // The draggable handle sits on the filter's OWN curve (b141.104,
            // audit 4.6) — drawn only while the PEQ curve is on the chart.
            const peqSi = u.series.findIndex((s) => s.label === "PEQ dB");
            const dragging = peqDragging();

            for (let i = 0; i < bd.peqBands.length; i++) {
              const pb = bd.peqBands[i];
              if (!pb.enabled) continue;
              const cx = u.valToPos(pb.freq_hz, "x", true);
              if (cx < plotLeft || cx > plotRight) continue;

              const isSel = i === selIdx;
              ctx.save();
              ctx.strokeStyle = isSel ? PEQ_COLOR : "rgba(255,159,67,0.35)";
              ctx.lineWidth = isSel ? 2 : 1;
              ctx.setLineDash(isSel ? [6, 4] : [4, 4]);
              ctx.beginPath();
              ctx.moveTo(cx, plotTop);
              ctx.lineTo(cx, plotBottom);
              ctx.stroke();

              // b141.4: draw a filled circle handle at the (freq, gain) point so
              // users can SEE that PEQ points are grabbable (was an invisible
              // hit-zone). Mirrors the crossover-marker style below.
              let cy: number | null = null;
              if (peqSi >= 0) cy = u.valToPos(peqHandleDb(pb) + peqFileShiftDb, "mag", true);
              if (cy != null && cy >= plotTop && cy <= plotBottom) {
                const r = (isSel ? 5 : 3.5) * dpr;
                ctx.setLineDash([]);
                ctx.fillStyle = isSel ? PEQ_COLOR : "rgba(255,159,67,0.55)";
                ctx.strokeStyle = "#1e1e24";
                ctx.lineWidth = 1.5 * dpr;
                ctx.beginPath();
                ctx.arc(cx, cy, r, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
              }

              if (isSel) {
                ctx.setLineDash([]);
                ctx.fillStyle = PEQ_COLOR;
                ctx.font = `${Math.round(10 * dpr)}px sans-serif`;
                ctx.textAlign = "center";
                const fLabel = pb.freq_hz >= 1000 ? (pb.freq_hz / 1000).toFixed(1) + "k" : Math.round(pb.freq_hz).toString();
                // During an active drag show live freq · gain · Q.
                const label = dragging
                  ? `${fLabel} · ${pb.gain_db >= 0 ? "+" : ""}${pb.gain_db.toFixed(1)}dB · Q${pb.q.toFixed(2)}`
                  : fLabel;
                ctx.fillText(label, cx, plotTop - 4 * dpr);
              }
              ctx.restore();
            }
          },
          // Crossover markers (SUM mode)
          (u: uPlot) => {
            const xoList = input.crossovers;
            if (!xoList || xoList.length === 0) { publishXoX({}); return; }
            const xoPos: Record<string, number> = {};
            const overLeft = u.over.getBoundingClientRect().left;

            const ctx = u.ctx;
            const dpr = devicePixelRatio || 1;
            const plotLeft = u.bbox.left;
            const plotTop = u.bbox.top;
            const plotRight = plotLeft + u.bbox.width;
            const plotBottom = plotTop + u.bbox.height;

            const hov = hoveredXo();
            const drg = draggingXo();

            ctx.save();
            for (let xi = 0; xi < xoList.length; xi++) {
              const xo = xoList[xi];
              // Use drag override freq if this is the one being dragged
              const f = (drg === xi && dragFreq() != null) ? dragFreq()! : xo.freq;
              const cx = u.valToPos(f, "x", true);
              if (cx < plotLeft || cx > plotRight) continue;
              xoPos[xo.bandId] = overLeft + u.valToPos(f, "x", false);

              const isHov = hov === xi;
              const isDrg = drg === xi;

              // Y position from dB level (crossover point on target curve)
              let cy = u.valToPos(xo.dbLevel, "mag", true);
              const radius = isDrg ? 10 * dpr : isHov ? 9 * dpr : 7 * dpr;
              // Clamp to plot area
              cy = Math.max(plotTop + radius + 2, Math.min(plotBottom - radius - 2, cy));

              // Vertical dashed line
              ctx.strokeStyle = isDrg ? PEQ_DRAG_COLOR : isHov ? PEQ_HOVER_COLOR : PEQ_BASE_COLOR;
              ctx.lineWidth = isDrg ? 2 : 1.5;
              ctx.setLineDash([6, 4]);
              ctx.beginPath();
              ctx.moveTo(cx, plotTop);
              ctx.lineTo(cx, plotBottom);
              ctx.stroke();

              // Circle marker at dB level
              ctx.setLineDash([]);
              ctx.fillStyle = isDrg ? PEQ_DRAG_COLOR : isHov ? PEQ_HOVER_COLOR : PEQ_BASE_COLOR;
              ctx.strokeStyle = "#1e1e24";
              ctx.lineWidth = 2 * dpr;
              ctx.beginPath();
              ctx.arc(cx, cy, radius, 0, Math.PI * 2);
              ctx.fill();
              ctx.stroke();

              // Frequency label above marker
              ctx.fillStyle = isDrg ? PEQ_DRAG_COLOR : isHov ? PEQ_HOVER_COLOR : PEQ_BASE_COLOR;
              ctx.font = `bold ${Math.round(11 * dpr)}px sans-serif`;
              ctx.textAlign = "center";
              ctx.fillText(fmtCrossoverFreq(f), cx, cy - radius - 6 * dpr);
            }
            ctx.restore();
            publishXoX(xoPos);
          },
          // PEQ band dots on PEQ response curve (reads mutable activePeqDots)
          (u: uPlot) => {
            const dots = activePeqDots;
            if (!dots || dots.dataIndices.size === 0) return;
            // b140.3.1.6 defensive: dots are band-mode-only. If we somehow
            // ended up in SUM with stale state, skip rather than draw onto
            // an unrelated series.
            if (isSum() || !activeBand()) return;
            const si = dots.seriesIdx;
            if (si >= u.series.length || !(u.series[si] as any).show) return;
            const ctx = u.ctx;
            const dpr = devicePixelRatio || 1;
            // High-Q markers (b137): bands whose Q exceeds qWarnAt(freq) get
            // a yellow stroke. b141.104 (audit 4.6): one dot per enabled
            // filter at (its freq, its own level) — no longer the nearest
            // bin of the summed PEQ curve, where neighbours pulled it off.
            const bd = activeBand();
            const peqBands = bd?.peqBands ?? [];
            const highQ = highQIndices(peqBands);
            ctx.save();
            for (let bandIdx = 0; bandIdx < peqBands.length; bandIdx++) {
              const pb = peqBands[bandIdx];
              if (!pb.enabled) continue;
              const cx = u.valToPos(pb.freq_hz, "x", true);
              const cy = u.valToPos(peqHandleDb(pb) + peqFileShiftDb, "mag", true);
              // b141.137: a filter outside the zoomed range was drawn over the
              // axis labels (42.7 Hz at a 60 Hz start).
              if (!pointInBox(cx, cy, u.bbox)) continue;
              const isHighQ = highQ.has(bandIdx);
              const r = 4 * dpr;
              ctx.beginPath();
              ctx.arc(cx, cy, r, 0, 2 * Math.PI);
              ctx.fillStyle = PEQ_COLOR;
              ctx.fill();
              ctx.strokeStyle = isHighQ ? "#d97706" : "#fff";
              ctx.lineWidth = (isHighQ ? 2 : 1.5) * dpr;
              ctx.stroke();
            }
            ctx.restore();
          },
        ],
      },
    };

    try {
      cacheOrigStrokes(input.uSeries);
      chart = new uPlot(opts, input.uData as uPlot.AlignedData, containerRef);
      // Destroy old chart AFTER new one is in the DOM — no visual gap
      if (oldChart) { try { oldChart.destroy(); } catch (_) {} }
    } catch (e) {
      console.error("uPlot error:", e);
      if (oldChart) { try { oldChart.destroy(); } catch (_) {} }
    }

    // Update legend state (visibility was already applied to series before chart creation)
    if (mergedLegend && mergedLegend.length > 0) {
      setLegendEntries(mergedLegend);
      setShowLegend(true);
    } else {
      setLegendEntries([]);
      setShowLegend(false);
    }

    // Cache crossover points for mouse interaction
    currentCrossovers = input.crossovers ?? [];

    // Attach crossover mouse handlers to uPlot's overlay div (it captures all mouse events)
    if (chart && chart.over && currentCrossovers.length > 0) {
      const over = chart.over;
      over.addEventListener("mousemove", handleXoMouseMove);
      over.addEventListener("mousedown", handleXoMouseDown);
      over.addEventListener("dblclick", handleXoDblClick);
    }

    // PEQ double-click: add new band at cursor frequency (align tab only)
    // PEQ drag: mousedown on PEQ dots to drag freq/gain
    if (chart && chart.over) {
      chart.over.addEventListener("dblclick", handlePeqDblClick);
      chart.over.addEventListener("mousedown", handlePeqMouseDown);
      chart.over.addEventListener("mousemove", handlePeqHover);
      chart.over.addEventListener("wheel", handlePeqWheel, { passive: false });
    }

    // Zoom box (Ctrl+drag) + right-click undo zoom
    if (chart && chart.over) {
      chart.over.addEventListener("mousedown", handleZoomBoxDown);
      chart.over.addEventListener("contextmenu", handleContextMenu);
    }
    window.addEventListener("mousemove", handleZoomBoxMove);
    window.addEventListener("mouseup", handleZoomBoxUp);
  }

  onMount(() => {
    if (!containerRef) return;
    const observer = new ResizeObserver(() => {
      if (chart && containerRef) {
        const rect = containerRef.getBoundingClientRect();
        chart.setSize({ width: Math.max(rect.width, 400), height: Math.max(rect.height, 200) });
      }
    });
    observer.observe(containerRef);
    onCleanup(() => observer.disconnect());
  });

  // IR/Step: saved user zoom for restore after rebuild
  let irUserXScale: { min: number; max: number } | null = null;
  let irUserYScale: { min: number; max: number } | null = null;

  function irSaveScales() {
    if (chart && chart.scales["y"]) {
      const xs = chart.scales["x"];
      const ys = chart.scales["y"];
      if (xs?.min != null && xs?.max != null) irUserXScale = { min: xs.min, max: xs.max };
      if (ys?.min != null && ys?.max != null) irUserYScale = { min: ys.min, max: ys.max };
    }
  }

  function irRestoreScales() {
    if (chart && irUserXScale) {
      // Guard: discard stale X scales with unreasonable range (>5000ms = not IR data)
      const xRange = irUserXScale.max - irUserXScale.min;
      if (xRange > 0 && xRange < 5000) {
        irCurXMin = irUserXScale.min;
        irCurXMax = irUserXScale.max;
        try { chart.setScale("x", irUserXScale); } catch(_){}
      } else {
        irUserXScale = null;
      }
    }
    if (irUserYScale) {
      irCurYMin = irUserYScale.min;
      irCurYMax = irUserYScale.max;
      if (chart) try { chart.setScale("y", irUserYScale); } catch(_){}
    }
  }

  // IR/Step: save scales → redraw from cached curves, preserving Y zoom
  function irToggleRedraw() {
    irSaveScales();
    setIrRedrawTrigger(v => v + 1);
  }

  // IR/Step: save X scale → redraw with Y auto-fit (visibility changed)
  function irToggleRedrawAutoY() {
    irSaveScales();
    irUserYScale = null;
    setIrRedrawTrigger(v => v + 1);
  }

  // Helper: sync persistent IR/Step show signals from category visibility in legendEntries
  // Called after row/category/Sigma toggles on IR/Step tab to keep signals in sync

  // applyIrShowStatesToChart removed — standard legendEntries flow handles visibility

  function gdToggleRedraw() {
    const pTab = plotTab();
    if (pTab === "gd") {
      // Save GD Y scale before rebuild
      if (chart && chart.scales["y"]) {
        const ys = chart.scales["y"];
        if (ys.min != null && ys.max != null) { gdUserYMin = ys.min; gdUserYMax = ys.max; }
      }
      renderTimeTab("gd", isSum(), activeBand());
    }
  }

  // Redraw when selected PEQ index changes (for vertical dashed line)
  createEffect(() => {
    const _sel = selectedPeqIdx(); // track
    if (chart) chart.redraw(false, false);
  });


  // Fast PEQ update during drag — recompute PEQ + corrected in-place, no chart rebuild.
  // rAF-throttled: one IPC per frame, the latest band state wins (a 120 Hz
  // mouse queued an unbounded number of compute_peq_complex requests).
  let peqFastGen = 0;
  let peqFastPending: BandState | null = null;
  let peqFastRaf = 0;
  function peqFastUpdate(band: BandState) {
    peqFastPending = band;
    if (peqFastRaf) return;
    peqFastRaf = requestAnimationFrame(() => {
      peqFastRaf = 0;
      const b = peqFastPending;
      peqFastPending = null;
      if (b) void peqFastUpdateNow(b);
    });
  }
  async function peqFastUpdateNow(band: BandState) {
    const gen = ++peqFastGen;
    if (!chart || !band.peqBands?.length || band.id !== chartBandId) return;
    const peqSi = chart.series.findIndex(s => s.label === "PEQ dB");
    if (peqSi < 0) return;
    const freq = chart.data[0];
    if (!freq || freq.length === 0) return;

    const enabledBands = band.peqBands.filter((b: PeqBand) => b.enabled);
    if (enabledBands.length === 0) return;

    try {
      const [pm] = await invoke<[number[], number[]]>("compute_peq_complex", {
        freq: Array.from(freq), bands: enabledBands, sampleRate: exportSampleRate(),
      });
      if (!chart || gen !== peqFastGen) return;

      const newData = [...chart.data];
      newData[peqSi] = pm.map((v) => v + peqFileShiftDb);

      // Also update corrected = meas + peq + xs (xs stays constant during drag)
      const label = (s: uPlot.Series) => (typeof s.label === "string" ? s.label : "");
      const corrSi = chart.series.findIndex(s =>
        label(s).includes("Corrected") && (s as any).scale === "mag"
      );
      const measSi = chart.series.findIndex(s =>
        (s as any).scale === "mag" && s !== chart!.series[0] &&
        !label(s).startsWith("Target") && !label(s).startsWith("PEQ") &&
        !label(s).includes("Corrected") && !label(s).includes("°")
      );
      if (corrSi > 0 && measSi > 0) {
        const measData = chart.data[measSi];
        const oldCorr = chart.data[corrSi];
        const oldPeq = chart.data[peqSi];
        if (measData && oldCorr && oldPeq) {
          const corrData = new Array(freq.length);
          for (let i = 0; i < freq.length; i++) {
            const xs = (oldCorr[i] ?? 0) - (measData[i] ?? 0) - (oldPeq[i] ?? 0);
            corrData[i] = (measData[i] ?? 0) + (newData[peqSi] as number[])[i] + xs;
          }
          newData[corrSi] = corrData;
        }
      }

      // Update dot positions for new PEQ frequencies
      const newDotIndices = new Set<number>();
      for (const pb of enabledBands) {
        let bestIdx = 0, bestDist = Infinity;
        for (let k = 0; k < freq.length; k++) {
          const d = Math.abs(freq[k] - pb.freq_hz);
          if (d < bestDist) { bestDist = d; bestIdx = k; }
        }
        newDotIndices.add(bestIdx);
      }
      activePeqDots = { seriesIdx: peqSi, dataIndices: newDotIndices };

      chart.setData(newData as uPlot.AlignedData, false);
      chart.redraw(false, false);
    } catch (e) { console.error("[PEQ drag] fast update failed:", e); }
  }

  // ----------------------------------------------------------------
  // b141.24 (audit): redraw-only effect for IR/Step.
  //
  // Visibility, dB/Lin, ZONES and snapshot toggles do not touch the impulses.
  // Replaying renderIrStepChart over the cached curves keeps them instant
  // instead of re-running the DSP (~65 IPC calls, 0.3–1.5 s per click). The
  // cache is honoured only while its data identity still matches; a stale or
  // missing entry falls through to the normal recompute path, so this can
  // make the chart late but never wrong.
  // ----------------------------------------------------------------
  createEffect(() => {
    const n = irRedrawTrigger();
    if (n === 0) return;
    untrack(() => {
      const pTab = plotTab();
      if (pTab !== "ir") return;
      const sumMode = isSum();
      const band = activeBand();
      const key = irDataKey(pTab, sumMode, band);
      if (!lastIrChart || lastIrChart.key !== key) {
        setIrRenderTrigger(v => v + 1);
        return;
      }
      const args = [...lastIrChart.args] as Parameters<typeof renderIrStepChart>;
      args[7] = { db: irDbMode(), masking: irShowMasking() };
      lastIrChart = { key, args };
      renderIrStepChart(...args);
    });
  });

  // ----------------------------------------------------------------
  // Main reactive effect (debounced during PEQ drag)
  // ----------------------------------------------------------------
  let debounceTimer: ReturnType<typeof setTimeout> | null = null;
  createEffect(() => {
    const showPhase = appState.showPhase;
    const showMag = appState.showMag;
    const showTarget = appState.showTarget;
    const sumMode = isSum();
    const band = activeBand();
    void bandsVersion();
    void lang();
    void (band ? freqSnapshots(band.id) : null);
    const dragging = peqDragging();
    const pTab = plotTab();
    if(!sumMode||pTab!=="freq")setEdge(null);
    void irRenderTrigger(); // track: force IR re-render from legend band toggles

    // b141.2: Export-tab preview is computed inside renderExportTab from the
    // export/FIR signals below. Read them HERE so the effect registers them as
    // dependencies — otherwise changing Sample Rate / Taps / Window / any FIR
    // param leaves the preview stale until some other tracked signal fires,
    // while the exported WAV already uses the new values (preview ≠ export).
    if (pTab === "export" || pTab === "freq") {
      exportSampleRate(); exportTaps(); exportWindow();
      firMaxBoost(); firNoiseFloor(); firIterations(); firFreqWeighting();
      firNarrowbandLimit(); firNbSmoothingOct(); firNbMaxExcess();
    }
    if (sumMode && pTab === "freq") {
      edge();
      sumPhaseAutoRef();
      sumPhaseManualRefMs();
    }

    if (debounceTimer) clearTimeout(debounceTimer);

    // During PEQ drag: skip full rebuild, use fast in-place update — only
    // on the chart of the band being edited. b141.104 (audit 4.25): within
    // 400 ms of a wheel step a band switch drew the new band's PEQ into the
    // old band's chart; it now falls through to the (debounced) rebuild.
    if (dragging && chart && pTab === "freq" && !sumMode && band && band.id === chartBandId) {
      peqFastUpdate(band);
      return;
    }
    // b141.43: a PEQ gesture (chart drag, chart or table wheel) on the IR/GD
    // or Export tab used to rebuild — FIR included — on every step. Keep the
    // chart; the gesture's end flips peqDragging and re-runs this effect.
    if (dragging && pTab !== "freq") return;

    // Detect current chart type by its contents (not by pTab, which is already the NEW tab)
    const hasLabel = (substr: string) => chart?.series.some(s => typeof s.label === "string" && s.label.includes(substr));
    const chartIsIr = chart && chart.scales["y"] && (hasLabel("IR") || hasLabel("Step"));
    const chartIsGd = chart && chart.scales["y"] && hasLabel("GD");
    const chartIsMag = chart && chart.scales["mag"];

    // Save scales based on what the current chart IS
    if (chartIsIr) {
      irSaveScales();
    }
    if (chartIsGd) {
      const ys = chart!.scales["y"];
      const xs = chart!.scales["x"];
      if (ys?.min != null && ys?.max != null) { gdUserYMin = ys.min; gdUserYMax = ys.max; }
      // b141.39: GD shares the log-frequency X range with SPL/Export.
      if (xs?.min != null && xs?.max != null) { persistedXMin = xs.min; persistedXMax = xs.max; }
    }
    if (chartIsMag) {
      const ms = chart!.scales["mag"];
      const xs = chart!.scales["x"];
      if (ms?.min != null && ms?.max != null) { persistedMagMin = ms.min; persistedMagMax = ms.max; }
      if (xs?.min != null && xs?.max != null) { persistedXMin = xs.min; persistedXMax = xs.max; }
    }
    // Clear IR saved scales only when switching AWAY from IR tab to non-IR tab
    if (!chartIsIr && (pTab !== "ir")) {
      irUserXScale = null;
      irUserYScale = null;
    }
    // Destroy upfront ONLY when switching across incompatible chart types;
    // same-tab rebuilds swap oldChart seamlessly when new uPlot mounts (zero flash).
    const switchingChartKind =
      (pTab === "ir" && !chartIsIr)
      || (pTab !== "ir" && !!chartIsIr)
      || (pTab === "gd" && !chartIsGd)
      || (pTab !== "gd" && !!chartIsGd);
    if (pTab !== "freq") {
      chartBandId = null;
      detachZoomBoxWindowListeners();
    }
    if (switchingChartKind) {
      try { if (chart) { chart.destroy(); chart = undefined; } } catch (_) { chart = undefined; }
    }

    if (pTab === "ir" || pTab === "gd") {
      renderTimeTab(pTab, sumMode, band);
      return;
    }

    if (pTab === "export") {
      renderExportTab(band);
      return;
    }

    // Freq tab (default)
    const doRender = () => {
      if (sumMode) {
        renderSumMode(showPhase, showMag, showTarget);
      } else if (band) {
        renderBandMode(band, showPhase, showMag, showTarget);
      } else {
        try { if (chart) { chart.destroy(); chart = undefined; } } catch (_) { chart = undefined; }
        chartBandId = null;
        setShowLegend(false);
        setCursorFreq("—"); setCursorSPL("—"); setCursorPhase("—");
      }
    };

    if (debounceTimer) clearTimeout(debounceTimer);
    if (dragging) {
      debounceTimer = setTimeout(doRender, 150);
    } else {
      doRender();
    }
  });

  // ----------------------------------------------------------------
  // Export tab: Model vs FIR realization
  // ----------------------------------------------------------------
  async function renderExportTab(band: BandState | null, renderOpts?: { keepY?: boolean }) {
    const gen = ++renderGen;
    const myExport = ++exportRenderGen;
    // b141.104 (audit 4.5): until this band's FIR is in, there is nothing a
    // SNAP may take — it used to save the previous band's FIR.
    lastExportBandId = null;
    // Nothing to show: no chart, no metrics, no FIR route of another band.
    const clearExport = () => {
      try { if (chart) { chart.destroy(); chart = undefined; } } catch (_) { chart = undefined; }
      setShowLegend(false); setExportFirRoute(null); setExportMetrics(null); setExpSnapGroups([]);
      setCursorFreq("—"); setCursorSPL("—"); setCursorPhase("—"); setCursorValues([]);
    };
    if (!band || !band.target) {
      clearExport();
      setExportComputing(false);
      return;
    }

    let spinTimer: ReturnType<typeof setTimeout> | null = setTimeout(() => {
      spinTimer = null;
      if (myExport === exportRenderGen) setExportComputing(true);
    }, 80);
    try {
      const sr = exportSampleRate();
      const taps = exportTaps();
      const win = exportWindow();
      const peqBands = band.peqBands?.filter((b: PeqBand) => b.enabled) ?? [];

      // b139.4b: Export tab uses the canonical BandEvaluator. The standalone
      // 5–40k log grid keeps the result independent of whether the band has a
      // measurement attached. b141.19: shared with the WAV export via
      // buildFirGrid so preview and file are one computation, not two.
      // b141.69 (audit stage 2 A5): THE export request, not a hand-built copy
      // of it — a field added in one place would not reach the other and the
      // preview would drift from the WAV.
      const targetLevelDb = band.target.reference_level_db ?? 0;
      const evalRes = await evaluateBandFull(firExportRequest(band));
      if (gen !== renderGen) return;
      if (!evalRes.fir || !evalRes.targetMag) {
        clearExport();
        return;
      }
      setExportFirRoute(evalRes.fir.route);
      const freq = evalRes.freq;
      const targetMag = evalRes.targetMag;
      const peqMagArr = peqBands.length > 0 ? evalRes.peqMag : [];
      const modelPhase = evalRes.combinedTargetPhase ?? evalRes.targetPhase ?? new Array(freq.length).fill(0);
      const firResult = {
        realized_mag: evalRes.fir.realizedMag,
        realized_phase: evalRes.fir.realizedPhase,
        impulse: evalRes.fir.impulse,
        norm_db: evalRes.fir.normDb,
        causality: evalRes.fir.causality,
        taps: evalRes.fir.taps,
        sample_rate: evalRes.fir.sampleRate,
      };
      const target = band.target;

      // Status label reflects the user's linear-phase choice + subsonic state
      // (b141.104, audit 4.23: HP min + LP lin reads «Mixed-Phase»).
      const phaseLabel = exportPhaseLabel(
        target.high_pass, target.low_pass, hasActiveSubsonicProtect(target.high_pass)) + (band.phaseTrims?.length?" + φ FIR":"");
      // Normalize model mag (combined = target+peq, shifted by FIR norm)
      const normModelMag = targetMag.map((v: number, i: number) => (v + (peqMagArr[i] ?? 0)) - firResult.norm_db);

      // b141.37: pre-ring and the pre-peak floor are measured separately —
      // the floor used to pass as ringing on short filters (export-metrics.ts).
      const zone = ringZone(band as BandState);
      const pre = analyzePreRing(firResult.impulse, firResult.sample_rate, zone.ms);

      // Max magnitude error in passband (realized vs model)
      const modelMag = targetMag.map((v: number, i: number) => v + (peqMagArr[i] ?? 0));
      const hpF = band.target.high_pass?.freq_hz ?? 20;
      const lpF = band.target.low_pass?.freq_hz ?? F_MAX_REF;
      const pbLo = Math.max(20, hpF * 1.2);
      const pbHi = Math.min(F_MAX_REF, lpF * 0.8);
      let maxErr = 0;
      for (let i = 0; i < freq.length; i++) {
        if (freq[i] >= pbLo && freq[i] <= pbHi) {
          const err = Math.abs(firResult.realized_mag[i] - (modelMag[i] - firResult.norm_db));
          if (err > maxErr) maxErr = err;
        }
      }

      // Group delay ripple from realized phase (in passband)
      const gdFromPhase = (ph: number[], f: number[]): number[] => {
        const gd: number[] = [];
        for (let i = 0; i < ph.length; i++) {
          let d: number;
          if (i === 0) d = (ph[1] - ph[0]) / (f[1] - f[0]);
          else if (i === ph.length - 1) d = (ph[i] - ph[i - 1]) / (f[i] - f[i - 1]);
          else d = (ph[i + 1] - ph[i - 1]) / (f[i + 1] - f[i - 1]);
          gd.push(-d / 360 * 1000); // degrees → ms
        }
        return gd;
      };
      const gd = gdFromPhase(firResult.realized_phase, freq);
      let gdMin = Infinity, gdMax = -Infinity;
      for (let i = 0; i < freq.length; i++) {
        if (freq[i] >= pbLo && freq[i] <= pbHi && isFinite(gd[i])) {
          if (gd[i] < gdMin) gdMin = gd[i];
          if (gd[i] > gdMax) gdMax = gd[i];
        }
      }
      const gdRipple = isFinite(gdMax - gdMin) ? gdMax - gdMin : 0;

      setExportMetrics({
        taps: firResult.taps, sampleRate: firResult.sample_rate, window: win,
        phaseLabel,
        // b141.130: the file's own attenuation, «Уровень» is not in the WAV.
        peqCount: peqBands.length, normDb: firResult.norm_db - targetLevelDb,
        causality: Math.round(firResult.causality * 100),
        preRingMs: Math.round(pre.preRingMs * 100) / 100,
        preRingThresholdDb: pre.thresholdDb, preRingLimited: pre.limited,
        floorDb: pre.floorDb,
        ringZoneMs: zone.ms, ringZoneHz: zone.hz, ringZoneLinear: zone.linear,
        passbandLoHz: pbLo, passbandHiHz: pbHi,
        maxMagErr: Math.round(maxErr * 100) / 100,
        gdRippleMs: Math.round(gdRipple * 100) / 100,
        ultrasonicLpHz: evalRes.fir.ultrasonicLpHz,
      });

      // Derive colors from band
      const bandColor = band.color ?? PEQ_COLOR;
      const ecf = bandColorFamily(bandColor);
      const expClr = { model: ecf.target, fir: ecf.corrected, modelPhase: ecf.targetPhase, firPhase: ecf.correctedPhase };
      setExportColors(expClr);

      // Render chart seamlessly (destroy oldChart after new uPlot mounts — zero flash)
      const oldExpChart = chart;
      chart = undefined;
      if (!containerRef) {
        if (oldExpChart) { try { oldExpChart.destroy(); } catch (_) {} }
        return;
      }
      const rect = containerRef.getBoundingClientRect();

      // Wrap phase for display. b141.100: an inverted band's file is negated
      // — show its phase (and the model's) +180°.
      const wrappedModelPhase = wrapPhase(polarityPhase(modelPhase as number[], !!band.inverted));
      const wrappedFirPhase = wrapPhase(polarityPhase(firResult.realized_phase, !!band.inverted));

      const opts: uPlot.Options = {
        width: Math.max(rect.width, 400), height: Math.max(rect.height, 200),
        series: [
          {},
          { label: "Model dB", stroke: expClr.model, width: 2, scale: "mag" },
          { label: "FIR dB", stroke: expClr.fir, width: 2, scale: "mag" },
          { label: "Model °", stroke: expClr.modelPhase, width: 1, dash: [4, 4], scale: "phase" },
          { label: "FIR °", stroke: expClr.firPhase, width: 1, dash: [4, 4], scale: "phase" },
        ],
        scales: {
          // b141.39: keep the user's frequency and phase zoom across rebuilds
          // (taps / rate / window / band edits all rebuild this chart).
          x: { ...keptLogXRange(persistedXMin, persistedXMax, F_MIN_WORK, F_MAX_WORK), distr: 3 },
          mag: { auto: false, range: () => [curMagMin, curMagMax] as uPlot.Range.MinMax },
          phase: { auto: false, range: () => [curPhaseMin, curPhaseMax] as uPlot.Range.MinMax },
        },
        axes: [
          { stroke: "#9b9ba6", grid: { stroke: "rgba(255,255,255,0.12)" }, ticks: { stroke: "rgba(255,255,255,0.20)" }, ...(freqAxisTicks as Partial<uPlot.Axis>) },
          { label: "dB", scale: "mag", stroke: "#9b9ba6", grid: { stroke: "rgba(255,255,255,0.12)" }, ticks: { stroke: "rgba(255,255,255,0.20)" },
            values: (_u: uPlot, vals: number[]) => vals.map(v => v == null ? "" : v.toFixed(1)), size: 50 },
          { label: L("Фаза (°)", "Phase (°)"), scale: "phase", side: 1, stroke: "#9b9ba6",
            grid: { show: false }, ticks: { stroke: "rgba(255,255,255,0.20)" } },
        ],
        legend: { show: false },
        cursor: { drag: { x: false, y: false, setScale: false } },
        hooks: {
          setCursor: [(() => {
            let lastExpCursorIdx: number | null | undefined = undefined;
            return (u: uPlot) => {
              const idx = u.cursor.idx;
              if (idx === lastExpCursorIdx) return;
              lastExpCursorIdx = idx;
              if (idx == null || idx < 0 || idx >= u.data[0].length) { setCursorFreq("—"); setCursorSPL("—"); setCursorValues([]); return; }
              const f = u.data[0][idx];
              setCursorFreq(f != null ? fmtFreq(f) : "—");
              // b141.104 (audit 4.20): hidden curves are not read out.
              const at = (k: number) => (u.series[k]?.show === false ? null : u.data[k]?.[idx]);
              const m = at(1); const r = at(2);
              const mp = at(3); const rp = at(4);
              const vals: { label: string; color: string; value: string }[] = [];
              if (m != null) vals.push({ label: "Model", color: expClr.model, value: (m as number).toFixed(1) + " dB" });
              if (r != null) vals.push({ label: "FIR", color: expClr.fir, value: (r as number).toFixed(1) + " dB" });
              if (mp != null) vals.push({ label: "Model°", color: expClr.modelPhase, value: (mp as number).toFixed(1) + "°" });
              if (rp != null) vals.push({ label: "FIR°", color: expClr.firPhase, value: (rp as number).toFixed(1) + "°" });
              setCursorValues(vals);
              setCursorSPL(vals.map(v => `${v.label}: ${v.value}`).join(" ") || "—");
            };
          })()],
        },
      };
      // Compute Y fit range from the visible data. Only auto-fit if not
      // already zoomed (persistedMagMin is from freq tab zoom) and not a
      // redraw that keeps the view (SNAP/CLR).
      const expFit = fitExportMagRange([
        { values: normModelMag, visible: untrack(showExpModel) },
        { values: firResult.realized_mag, visible: untrack(showExpFir) },
      ]);
      if (expFit && persistedMagMin == null && !renderOpts?.keepY) {
        curMagMin = expFit.min;
        curMagMax = expFit.max;
      }
      if (!isSum()) setShowLegend(false);
      // Save FIR data for snapshot capture
      lastExportData.freq = [...freq]; lastExportData.mag = [...firResult.realized_mag]; lastExportData.phase = [...wrappedFirPhase];
      lastExportBandId = band.id;
      // Export snapshots
      const expData: (number | null)[][] = [freq, normModelMag, firResult.realized_mag, wrappedModelPhase, wrappedFirPhase];
      const nextExpGroups: {
        num: string; color: string; magIdx: number | null; phIdx: number | null; magOn: boolean; phOn: boolean;
      }[] = [];
      {
        const snaps = untrack(() => plotSnapshots(band.id, "export"));
        const interpSnap = (srcFreq: number[], srcData: number[]) =>
          interpOnGrid(srcFreq, srcData, freq, { outside: "nan" }) as number[];
        // b141.9: wrapped phase — shortest-arc interp (no bogus mid-wrap bins).
        const interpSnapPh = (srcFreq: number[], srcData: number[]) =>
          interpPhaseOnGrid(srcFreq, srcData, freq, { outside: "nan" }) as number[];
        for (const snap of snaps) {
          if (!snap.freq || (!snap.exportMag && !snap.exportPhase)) continue;
          const num = snap.label.match(/^Snap (\d+)/)?.[1] ?? snap.label;
          let magIdx: number | null = null;
          let phIdx: number | null = null;
          const magOn = expSnapVis.get(`${snap.label}:mag`) ?? true;
          const phOn = expSnapVis.get(`${snap.label}:ph`) ?? true;
          if (snap.exportMag) {
            magIdx = opts.series.length;
            opts.series.push({ label: snap.label, stroke: snap.color, width: 1, dash: [4, 3], scale: "mag", show: magOn });
            expData.push(interpSnap(snap.freq, snap.exportMag));
          }
          if (snap.exportPhase) {
            phIdx = opts.series.length;
            opts.series.push({ label: snap.label + " °", stroke: snap.color + "80", width: 1, dash: [4, 3], scale: "phase", show: phOn });
            expData.push(interpSnapPh(snap.freq, snap.exportPhase));
          }
          nextExpGroups.push({ num, color: snap.color, magIdx, phIdx, magOn, phOn });
        }
      }
      setExpSnapGroups(nextExpGroups);
      try {
        chart = new uPlot(opts, expData as uPlot.AlignedData, containerRef);
        if (oldExpChart) { try { oldExpChart.destroy(); } catch (_) {} }
        // Apply persisted visibility
        if (!showExpModel()) chart.setSeries(1, { show: false });
        if (!showExpFir()) chart.setSeries(2, { show: false });
        if (!showExpModelPh()) chart.setSeries(3, { show: false });
        if (!showExpFirPh()) chart.setSeries(4, { show: false });
      } catch (e) {
        console.error(e);
        if (oldExpChart) { try { oldExpChart.destroy(); } catch (_) {} }
      }
    } catch (e) {
      console.error("Export tab render failed:", e);
    } finally {
      if (spinTimer) { clearTimeout(spinTimer); spinTimer = null; }
      // b141.104 (audit 4.4): every exit clears the «Расчёт FIR…» overlay —
      // a render overtaken by another tab (gen check above) used to leave it
      // up for good. A newer Export render owns the flag, so only the latest
      // one clears it.
      if (myExport === exportRenderGen) setExportComputing(false);
    }
  }

  /** b141.104 (audit 4.17): redraw the Export chart in place (SNAP/CLR) —
   *  the FIR comes from the evaluator cache, the view is kept. */
  function exportRedraw() {
    if (plotTab() !== "export") return;
    const xs = chart?.scales["x"];
    if (xs?.min != null && xs?.max != null && xs.min > 0) { persistedXMin = xs.min; persistedXMax = xs.max; }
    void renderExportTab(activeBand(), { keepY: true });
  }

  // ----------------------------------------------------------------
  // IR / Step / GD rendering (time-domain tabs)
  // ----------------------------------------------------------------
  /** b141.24: identity of the data behind the cached IR/Step curves — see
   *  `irDataCacheKey` for why it is shaped the way it is. */
  function irDataKey(mode: string, sumMode: boolean, band: BandState | null): string {
    return untrack(() => irDataCacheKey({
      mode,
      sumMode,
      bandId: band?.id ?? null,
      excludedBands: irExcludedBands(),
      bandsVersion: bandsVersion(),
      sampleRate: exportSampleRate(),
    }));
  }

  async function renderTimeTab(mode: "ir" | "gd", sumMode: boolean, band: BandState | null) {
    const gen = ++renderGen;
    if (mode === "ir") lastIrBandId = null; else lastGdBandId = null;
    // Snapshot toggle state — untrack to prevent main effect re-trigger on toggle
    const irCfg = untrack(() => ({
      db: irDbMode(),
      masking: irShowMasking(),
    }));

    // Collect bands with phase data (phase must be non-empty array)
    const allWithPhase = sumMode
      ? appState.bands.filter(b => b.measurement?.phase && b.measurement.phase.length > 0)
      : (band?.measurement?.phase && band.measurement.phase.length > 0 ? [band] : []);
    // In SUM mode, filter by band visibility from legend matrix (for coherent sum only)
    const excluded = untrack(() => irExcludedBands());
    const bands = sumMode
      ? allWithPhase.filter(b => !excluded.has(b.name))
      : allWithPhase;
    // All bands for per-band curves (including excluded from sum)
    const allBands = allWithPhase;
    // b141.104 (audit 4.3/4.10): what feeds the Σ target / corrected on
    // IR/Step and GD — every band the legend keeps in the sum, as on SPL.
    // A band without measurement phase still has a target; it enters the Σ
    // target alone (its measurement cannot be summed coherently, so Σ meas
    // and Σ corrected leave it out instead of summing it at zero phase).
    const sumBands: BandState[] = sumMode
      ? untrack(() => appState.bands
          .filter((b) => !excluded.has(b.name))
          .map((b) => (!b.measurement || (b.measurement.phase && b.measurement.phase.length > 0)
            ? b
            : { ...b, measurement: null } as BandState)))
      : [];
    // Polarity / alignment delay of each Σ band, read before any await.
    const targetDelayed = untrack(() => targetCarriesDelay(appState.bands as BandState[]));
    const sumMeta = untrack(() => sumBands.map((b) => ({
      sign: (b.inverted ? -1 : 1) as 1 | -1,
      delay: typeof b.alignmentDelay === "number" ? b.alignmentDelay : 0,
    })));

    // Read alignment delays synchronously as plain array (store proxy safe)
    // untrack: prevent creating tracking dependency on .alignmentDelay
    // (effect is already triggered by bandsVersion signal from markDirty)
    const irDelayByName: Record<string, number> = {};
    untrack(() => {
      for (let i = 0; i < appState.bands.length; i++) {
        const d = appState.bands[i].alignmentDelay;
        const v = typeof d === "number" ? d : 0;
        irDelayByName[appState.bands[i].name] = v;
      }
    });

    // b141.117: a project of targets only (no band has measured phase) still
    // draws the Σ target / corrected on IR/Step and GD — the early return was
    // for "no measurement", and it hid the Σ target with its DELAY (b141.114).
    const targetOnlySum = sumMode && allBands.length === 0 && sumBands.length > 0;
    if (allBands.length === 0 && !targetOnlySum) {
      try { if (chart) { chart.destroy(); chart = undefined; } } catch (_) { chart = undefined; }
      setLegendEntries([]);
      setShowLegend(false);
      setCursorFreq("—"); setCursorSPL("—"); setCursorPhase("—");
      return;
    }

    try {
      // For GD: compute from phase directly (no IPC needed)
      if (mode === "gd") {
        if (bands.length === 0 && !targetOnlySum) return;
        const freq = bands.length > 0 ? [...bands[0].measurement!.freq] : [];

        let measGd: { freqOut: number[]; gdMs: number[] } | null = null;
        if (bands.length === 0) {
          // target-only Σ: no measurement GD, the grid comes from evaluateSum below
        } else if (sumMode) {
          // b141.65 (audit stage 2 B1): each band is resampled onto ONE common
          // grid first (fence outside its own range, delay-aware phase). The
          // sum ran index-wise over bands[0]'s grid although the grids differ
          // (user_4way: 1011 pts from 20 Hz vs 484 pts from 1220 Hz) — GD at
          // 500 Hz −0.97 ms instead of 0.007, Σ at 8 kHz 74 dB instead of 90.
          // b141.104 (audit 4.7): GD of the complex sum itself, with the
          // alignment delays analytic — unwrapping the summed phase on 512
          // points aliased at HF (3 ms → > 10 % off above 12.3 kHz).
          const gdFreq = buildCommonGrid(bands as BandState[]);
          measGd = {
            freqOut: gdFreq,
            gdMs: sumGroupDelayMs(gdFreq, bands.map((sb) => {
              const m = sb.measurement!;
              return {
                mag: interpOnGrid(m.freq, m.magnitude, gdFreq, { outside: -200 }) as number[],
                phase: interpPhaseOnGrid(m.freq, m.phase!, gdFreq, { outside: 0, mag: m.magnitude }) as number[],
                sign: (sb.inverted ? -1 : 1) as 1 | -1,
                delay: irDelayByName[sb.name] ?? 0,
              };
            })),
          };
        } else {
          // Band mode: unwrap phase before GD computation (prevents spikes
          // at ±180° boundaries)
          measGd = computeGroupDelay(freq, unwrapDegrees([...bands[0].measurement!.phase!]));
        }
        if (gen !== renderGen) return;

        // b139.4b: target / corrected GD share BandEvaluator's
        // target+peq computation on the measurement grid.
        const gdEval = (!sumMode && band && band.targetEnabled)
          // b141.68 (P5): same request as the SPL view (no explicit grid) → cache hit.
          ? await evaluateBandFull({ band, sampleRate: exportSampleRate() }).catch((e) => { console.error("[GD] band eval failed:", e); return null; })
          : null;
        if (gen !== renderGen) return;

        let targetGdMs: number[] | null = null;
        let corrGdMs: number[] | null = null;
        let gdGrid: number[] | null = measGd?.freqOut ?? null;
        if (sumMode) {
          // b141.12: Σ target / corrected GD from evaluateSum's coherent
          // phases (call is served from the b141.7 cache — same params as
          // the SPL render), resampled onto the measurement GD grid so all
          // series share one x-axis.
          const sumRes = sumBands.length > 0
            ? await evaluateSum(sumBands, { sampleRate: exportSampleRate(), targetDelayed })
              .catch((e) => { console.error("[GD] sum eval failed:", e); return null; })
            : null;
          if (gen !== renderGen) return;
          if (sumRes) {
            gdGrid ??= sumRes.freq;
            const grid = gdGrid;
            // b141.104 (audit 4.7): from the per-band parts (polarity and
            // alignment delay applied analytically), not the wrapped Σ phase.
            // b141.113/114: the Σ target carries DELAY only without measurements (TARGET_DELAY, sum.ts).
            const toGd = (per: Array<{ mag: number[]; phase: number[] } | null>, delayed: boolean): number[] | null => {
              const parts = per.map((p, i) => (p ? { ...p, ...sumMeta[i], delay: delayed ? sumMeta[i].delay : 0 } : null));
              if (!parts.some((p) => p)) return null;
              const gd = sumGroupDelayMs(sumRes.freq, parts);
              return interpOnGrid(sumRes.freq, gd, grid, { outside: "nan" }) as number[];
            };
            if (sumRes.sumTargetMag) targetGdMs = toGd(sumRes.perBandTarget, sumRes.targetDelayed);
            if (sumRes.sumCorrectedPhase) corrGdMs = toGd(sumRes.perBandCorrected, true);
          }
        } else {
          // Target GD (band mode). b141.13: phases are WRAPPED (±180 from
          // Rust atan2) — differentiating across a wrap produced narrow
          // ±(360/df) spikes (thousands of ms). Unwrap first, like the
          // measurement and SUM paths do.
          if (gdEval && gdEval.targetPhase) {
            const tgd = computeGroupDelay(freq, unwrapDegrees(gdEval.targetPhase));
            targetGdMs = tgd.gdMs;
          }
          // Corrected GD: read evalRes.correctedPhase directly. Single source
          // of truth — Gaussian/subsonic reconstruction is unified with target.
          if (gdEval && gdEval.correctedPhase) {
            const cgd = computeGroupDelay(freq, unwrapDegrees(gdEval.correctedPhase));
            corrGdMs = cgd.gdMs;
          }
        }

        if (!gdGrid) return;
        const measGdMs = measGd?.gdMs ?? gdGrid.map(() => NaN);

        // GD colors from band
        const bandColor = (!sumMode && band) ? band.color : DEFAULT_GD_COLORS.meas;
        const cf = bandColorFamily(bandColor);
        const stripAlpha = (c: string) => c.length === 9 ? c.slice(0, 7) : c;
        const gdClr = { meas: stripAlpha(cf.meas), target: cf.target, corr: cf.corrected };
        setGdColors(gdClr);

        // Snapshot visibility (untracked)
        const gdCfg = untrack(() => ({ meas: showGdMeas(), target: showGdTarget(), corr: showGdCorr() }));

        // Save corrected GD data for snapshot capture
        // Save GD data for snapshot: use corrected if available and visible, else measurement
        lastGdData.freq = [...gdGrid];
        if (corrGdMs && gdCfg.corr) {
          lastGdData.gdMs = [...corrGdMs];
        } else if (gdCfg.meas) {
          lastGdData.gdMs = [...measGdMs];
        } else if (targetGdMs && gdCfg.target) {
          lastGdData.gdMs = [...targetGdMs];
        } else {
          lastGdData.gdMs = [];
        }

        lastGdBandId = !sumMode && band ? band.id : null;
        // b141.116: the opaque colour is for the legend text; the measurement
        // LINE keeps its family's transparency so Corr GD stays on top.
        renderGdChart(gdGrid, measGdMs, targetGdMs, corrGdMs, { ...gdClr, meas: cf.meas }, gdCfg);
        return;
      }

      // IR or Step: compute via IPC.
      if (sumMode) {
        // ============================================================
        // SUM MODE: per-band IR/Step + coherent sum IR/Step
        // ============================================================
        // b141.117: targets only → every band draws its target (a magnitude-only
        // measurement has no IR to show, as in the Σ).
        const irBands: BandState[] = targetOnlySum
          ? untrack(() => appState.bands.map((b) => (b.measurement ? { ...b, measurement: null } as BandState : b)))
          : allBands;

        // Per-band curves (all bands, incl. excluded from the sum) come from
        // evaluateBandFull(includeIr) — the same cached wide-grid pipeline the
        // band tab uses — with the band's alignment delay applied as a
        // time-domain shift. (2026-09-05 audit: the inline meas/target/corr
        // computations here ran on the 20 Hz measurement grid, which clamps
        // to DC and gave a non-physical Step plateau; they also duplicated
        // ~200 lines of evaluator DSP inside the view.)
        const shiftIr = (
          c: { time: number[]; impulse: number[]; step: number[] }, delaySec: number,
        ): { timeMs: number[]; impulse: number[]; step: number[] } => {
          const dt = c.time.length > 1 ? c.time[1] - c.time[0] : 0;
          const k = dt > 0 ? Math.round(delaySec / dt) : 0;
          const roll = (a: number[]) => {
            if (k === 0) return a;
            const out = new Array<number>(a.length);
            for (let i = 0; i < a.length; i++) {
              const j = i - k; // positive delay = later
              out[i] = j >= 0 && j < a.length ? a[j] : 0;
            }
            return out;
          };
          return { timeMs: c.time.map(t => t * 1000), impulse: roll(c.impulse), step: roll(c.step) };
        };
        const perBand = await Promise.all(irBands.map(async (sb) => {
          const res = await evaluateBandFull({
            band: sb, freq: sb.measurement?.freq, includeIr: true, sampleRate: exportSampleRate(),
          }).catch((e) => { console.error("[SUM IR] band eval failed:", e); return null; });
          return { sb, res };
        }));
        if (gen !== renderGen) return;

        // Σ measurement IR — populated by evaluateSum below (single source of truth).
        let measSum: { timeMs: number[]; impulse: number[]; step: number[] } | null = null;
        const measBands: IrBandData[] = [];
        const targetBands: IrBandData[] = [];
        const corrBands: IrBandData[] = [];
        for (const { sb, res } of perBand) {
          if (!res?.ir) continue;
          const delay = irDelayByName[sb.name] ?? 0;
          const wrap = (c: { time: number[]; impulse: number[]; step: number[] }, played: boolean, delayed = true): IrBandData => {
            const sh = shiftIr(c, delayed ? delay : 0);
            // b141.104 (audit 4.2): target / corrected as the band plays —
            // with its polarity, as in Σ and on the band's own IR tab.
            const inv = played && !!sb.inverted;
            return { bandName: sb.name, bandColor: sb.color, timeMs: sh.timeMs,
              impulse: polarityAmplitude(sh.impulse, inv), step: polarityAmplitude(sh.step, inv) };
          };
          if (res.ir.measurement) measBands.push(wrap(res.ir.measurement, false));
          if (res.ir.target) targetBands.push(wrap(res.ir.target, true, targetOnlySum)); // b141.113/114: DELAY on targets only without measured phase (TARGET_DELAY)
          if (res.ir.corrected) corrBands.push(wrap(res.ir.corrected, true));
        }

        // Σ target IR — populated by evaluateSum below (single source of truth).
        let targetSum: { timeMs: number[]; impulse: number[]; step: number[] } | null = null;

        // Σ corrected IR — populated by evaluateSum below (single source of truth).
        let corrSum: { timeMs: number[]; impulse: number[]; step: number[] } | null = null;

        // Σ IR/Step from evaluateSum's unified frequency-domain coherent sum.
        try {
          // b141.104 (audit 4.3): the legend's exclusions reach the Σ curves.
          const sumResult = sumBands.length > 0
            ? await evaluateSum(sumBands, { includeIr: true, sampleRate: exportSampleRate(), targetDelayed })
            : null;
          if (gen === renderGen && sumResult?.ir) {
            if (sumResult.ir.measurement) {
              measSum = {
                timeMs: sumResult.ir.measurement.time.map(t => t * 1000),
                impulse: sumResult.ir.measurement.impulse,
                step: sumResult.ir.measurement.step,
              };
            }
            if (sumResult.ir.target) {
              targetSum = {
                timeMs: sumResult.ir.target.time.map(t => t * 1000),
                impulse: sumResult.ir.target.impulse,
                step: sumResult.ir.target.step,
              };
            }
            if (sumResult.ir.corrected) {
              corrSum = {
                timeMs: sumResult.ir.corrected.time.map(t => t * 1000),
                impulse: sumResult.ir.corrected.impulse,
                step: sumResult.ir.corrected.step,
              };
            }
          }
        } catch (e) {
          console.warn("SUM IR failed:", e);
        }
        if (gen !== renderGen) return;

        // Priority: corrected → target → measurement
        {
          const src = corrSum ?? (corrBands.length > 0 ? corrBands[0] : null)
            ?? targetSum ?? (targetBands.length > 0 ? targetBands[0] : null)
            ?? measSum ?? (measBands.length > 0 ? measBands[0] : null);
          if (src) {
            let pkIdx = 0, pkV = 0;
            for (let i = 0; i < src.impulse.length; i++) { if (Math.abs(src.impulse[i]) > pkV) { pkV = Math.abs(src.impulse[i]); pkIdx = i; } }
            const pkT = src.timeMs[pkIdx] ?? 0;
            lastIrData.timeMs = src.timeMs.map(t => t - pkT);
            lastIrData.impulse = [...src.impulse]; lastIrData.step = [...src.step];
          }
        }

        const sumArgs: Parameters<typeof renderIrStepChart> =
          [measBands, measSum, targetBands, targetSum, corrBands, corrSum,
           preRingZoneMs(irBands), irCfg];
        lastIrChart = { key: irDataKey(mode, sumMode, band), args: sumArgs };
        renderIrStepChart(...sumArgs);

      } else {
        // ============================================================
        // BAND MODE: single band IR/Step (wrap into per-band format)
        // ============================================================
        // b139.4c: BandEvaluator returns measurement / target / corrected
        // impulses in one shot. No inline compute_impulse, compute_cross_section
        // or addGaussianMinPhase here — single source of truth.
        const freq = [...allBands[0].measurement!.freq];
        const irEval = await evaluateBandFull({ band: band!, freq, includeIr: true, sampleRate: exportSampleRate() })
          .catch((e) => { console.error("[IR] band eval failed:", e); return null; });
        if (gen !== renderGen) return;
        if (!irEval || !irEval.ir?.measurement) {
          return;
        }
        const irMeas = irEval.ir.measurement;
        const measBands: IrBandData[] = [{
          bandName: band!.name,
          bandColor: band!.color,
          timeMs: irMeas.time.map(t => t * 1000),
          impulse: irMeas.impulse,
          step: irMeas.step,
        }];

        // b141.99: an inverted band plays with its polarity flipped (in the
        // convolver or, with «INV в WAV», in the file) — show its target and
        // corrected impulse/step that way, as the SPL tab shows its phase.
        // The measurement stays as measured.
        const flip = (a: number[]) => polarityAmplitude(a, !!band!.inverted);
        const targetBands: IrBandData[] = irEval.ir.target ? [{
          bandName: band!.name,
          bandColor: band!.color,
          timeMs: irEval.ir.target.time.map(t => t * 1000),
          impulse: flip(irEval.ir.target.impulse),
          step: flip(irEval.ir.target.step),
        }] : [];

        const corrBands: IrBandData[] = irEval.ir.corrected ? [{
          bandName: band!.name,
          bandColor: band!.color,
          timeMs: irEval.ir.corrected.time.map(t => t * 1000),
          impulse: flip(irEval.ir.corrected.impulse),
          step: flip(irEval.ir.corrected.step),
        }] : [];

        // Save IR data for snapshot capture
        // Priority: corrected → target → measurement
        {
          const src = corrBands.length > 0 ? corrBands[0]
            : targetBands.length > 0 ? targetBands[0]
            : measBands[0];
          if (src) {
            let pkIdx = 0, pkV = 0;
            for (let i = 0; i < src.impulse.length; i++) { if (Math.abs(src.impulse[i]) > pkV) { pkV = Math.abs(src.impulse[i]); pkIdx = i; } }
            const pkT = src.timeMs[pkIdx] ?? 0;
            lastIrData.timeMs = src.timeMs.map(t => t - pkT);
            lastIrData.impulse = [...src.impulse]; lastIrData.step = [...src.step];
          }
        }

        const bandArgs: Parameters<typeof renderIrStepChart> =
          [measBands, null, targetBands, null, corrBands, null,
           band ? preRingZoneMs([band] as BandState[]) : null, irCfg];
        lastIrChart = { key: irDataKey(mode, sumMode, band), args: bandArgs };
        lastIrBandId = band!.id;
        renderIrStepChart(...bandArgs);
      }
    } catch (e) {
      console.error("Time tab render failed:", e);
    }
  }

  function renderIrStepChart(
    measBands: IrBandData[],
    measSum: { timeMs: number[]; impulse: number[]; step: number[] } | null,
    targetBands: IrBandData[],
    targetSum: { timeMs: number[]; impulse: number[]; step: number[] } | null,
    corrBands: IrBandData[],
    corrSum: { timeMs: number[]; impulse: number[]; step: number[] } | null,
    preRingMs: number | null,
    irCfg: { db: boolean; masking: boolean },
  ) {
    const oldIrChart = chart;
    chart = undefined;
    if (!containerRef) {
      if (oldIrChart) { try { oldIrChart.destroy(); } catch (_) {} }
      return;
    }
    const rect = containerRef.getBoundingClientRect();
    const w = Math.max(rect.width, 400);
    const h = Math.max(rect.height, 200);
    const isDb = irCfg.db;
    const inSum = isSum();
    const toDb = (v: number) => { const a = Math.abs(v); return a > 1e-8 ? 20 * Math.log10(a / 100) : -200; };
    const stripAlpha = (c: string) => c.length === 9 ? c.slice(0, 7) : c;

    // Reference time axis: first measurement band's raw timeMs (no peak alignment);
    // a project of targets only (b141.117) takes the first target's.
    const refBand = measBands[0] ?? targetBands[0] ?? targetSum;
    if (!refBand) {
      if (oldIrChart) { try { oldIrChart.destroy(); } catch (_) {} }
      return;
    }
    const timeMs = [...refBand.timeMs];

    // Find peak time for view centering only (no shifting)
    let refPeakIdx = 0, refPeakVal = 0;
    for (let i = 0; i < refBand.impulse.length; i++) {
      if (Math.abs(refBand.impulse[i]) > refPeakVal) { refPeakVal = Math.abs(refBand.impulse[i]); refPeakIdx = i; }
    }
    const peakTimeMs = refBand.timeMs[refPeakIdx] ?? 0;
    const xViewMin = peakTimeMs - 30;
    const xViewMax = peakTimeMs + 30;
    // Set mutable X range (used by range function, zoomX, scrollX)
    // Guard: discard stale freq-range scales (e.g. 20–20000 from SPL tab)
    if (irUserXScale) {
      const xRange = irUserXScale.max - irUserXScale.min;
      if (xRange <= 0 || xRange >= 5000) irUserXScale = null;
    }
    if (!irUserXScale) {
      irCurXMin = xViewMin;
      irCurXMax = xViewMax;
    } else {
      irCurXMin = irUserXScale.min;
      irCurXMax = irUserXScale.max;
    }
    // b141.11: zone = 2 periods of the lowest LINEAR-PHASE crossover (the
    // actual pre-ringing source). null = min-phase system, zone disabled.
    const maskingMs = preRingMs ?? 0;
    const maskingActive = irCfg.masking && preRingMs != null;

    // Resample srcData onto timeMs grid (linear interpolation)
    const resampleOnto = (srcTime: number[], srcData: number[]): number[] => {
      return timeMs.map(t => {
        if (t < srcTime[0] || t > srcTime[srcTime.length - 1]) return isDb ? -200 : 0;
        let lo = 0, hi2 = srcTime.length - 1;
        while (hi2 - lo > 1) { const mid = (lo + hi2) >> 1; if (srcTime[mid] <= t) lo = mid; else hi2 = mid; }
        const dt = srcTime[hi2] - srcTime[lo];
        const frac = dt > 0 ? (t - srcTime[lo]) / dt : 0;
        const v = srcData[lo] + frac * (srcData[hi2] - srcData[lo]);
        return isDb ? toDb(v) : v;
      });
    };

    const applyDb = (data: number[]): number[] => isDb ? data.map(toDb) : data;
    const emptyData = timeMs.map(() => NaN);

    // Build series + data + legend
    const uSeries: uPlot.Series[] = [{}];
    const uDataArr: number[][] = [timeMs];
    const irLegend: LegendEntry[] = [];
    let sIdx = 1;

    // SUM-specific colors — white/silver to avoid collision with band colors (VituixCAD convention: sum = white)
    const sumClr = {
      measIr: SUM_MEAS_COLOR, measStep: SUM_MEAS_COLOR,
      targetIr: SUM_TARGET_COLOR, targetStep: SUM_TARGET_COLOR,
      corrIr: SUM_CORRECTED_COLOR, corrStep: SUM_CORRECTED_COLOR,
    };

    // Helper: add IR+Step series for a band or sum
    // b140.3.6: linear-domain resample + cumsum-derived step. Resampling
    // step independently with linear interp breaks impulse↔step coupling
    // (step[i] should equal cumulative integral of impulse), which made
    // corrected step appear visually offset from corrected impulse.
    const resampleLinear = (srcTime: number[], srcData: number[]): number[] => {
      return timeMs.map(t => {
        if (t < srcTime[0] || t > srcTime[srcTime.length - 1]) return 0;
        let lo = 0, hi2 = srcTime.length - 1;
        while (hi2 - lo > 1) {
          const mid = (lo + hi2) >> 1;
          if (srcTime[mid] <= t) lo = mid; else hi2 = mid;
        }
        const dt = srcTime[hi2] - srcTime[lo];
        const frac = dt > 0 ? (t - srcTime[lo]) / dt : 0;
        return srcData[lo] + frac * (srcData[hi2] - srcData[lo]);
      });
    };
    const stepFromImpulseCumsum = (impLinear: number[]): number[] => {
      let acc = 0;
      const raw = new Array<number>(impLinear.length);
      for (let i = 0; i < impLinear.length; i++) { acc += impLinear[i]; raw[i] = acc; }
      let peak = 0;
      for (const v of raw) { const av = Math.abs(v); if (av > peak) peak = av; }
      return peak > 0 ? raw.map(v => (v / peak) * 100) : raw;
    };

    const addIrStepPair = (
      label: string, irColor: string, stepColor: string,
      bandTimeMs: number[], impulse: number[], step: number[],
      lineWidth: number, category: "measurement" | "target" | "corrected",
      dash: boolean,
    ) => {
      // Resample onto reference grid if different time axis
      const sameGrid = bandTimeMs.length === timeMs.length
        && Math.abs((bandTimeMs[0] ?? 0) - (timeMs[0] ?? 0)) < 0.001
        && Math.abs((bandTimeMs[bandTimeMs.length - 1] ?? 0) - (timeMs[timeMs.length - 1] ?? 0)) < 0.001;
      let irData: number[];
      let stData: number[];
      if (sameGrid) {
        irData = applyDb(impulse);
        stData = applyDb(step);
      } else {
        const impLin = resampleLinear(bandTimeMs, impulse);
        irData = applyDb(impLin);
        stData = applyDb(stepFromImpulseCumsum(impLin));
      }

      uSeries.push({ label: label + " IR", stroke: irColor, width: lineWidth, scale: "y", show: true, dash: dash ? [6, 4] : undefined });
      uDataArr.push(irData);
      irLegend.push({ label: label + " IR", color: irColor, dash, visible: true, seriesIdx: sIdx, category });
      sIdx++;

      uSeries.push({ label: label + " Step", stroke: stepColor, width: lineWidth, scale: "y", show: true, dash: dash ? [6, 4] : undefined });
      uDataArr.push(stData);
      irLegend.push({ label: label + " Step", color: stepColor, dash, visible: true, seriesIdx: sIdx, category });
      sIdx++;
    };

    // --- Measurement per-band ---
    for (const rawBd of measBands) {
      if (inSum) {
        const cf = bandColorFamily(rawBd.bandColor);
        addIrStepPair(rawBd.bandName, stripAlpha(cf.meas), stripAlpha(cf.measPhase), rawBd.timeMs, rawBd.impulse, rawBd.step, 1.5, "measurement", false);
      } else {
        const cf = bandColorFamily(rawBd.bandColor);
        addIrStepPair("Measurement", stripAlpha(cf.meas), stripAlpha(cf.measPhase), rawBd.timeMs, rawBd.impulse, rawBd.step, 1.5, "measurement", false);
        lastIrMeasData.timeMs = [...rawBd.timeMs]; lastIrMeasData.impulse = [...rawBd.impulse]; lastIrMeasData.step = [...rawBd.step];
      }
    }
    // Measurement sum
    if (measSum) {
      addIrStepPair("\u03A3 meas", sumClr.measIr, sumClr.measStep, measSum.timeMs, measSum.impulse, measSum.step, 2, "measurement", false);
    }

    // --- Target per-band ---
    for (const rawBd of targetBands) {
      if (inSum) {
        const cf = bandColorFamily(rawBd.bandColor);
        addIrStepPair(rawBd.bandName + " tgt", cf.target, cf.targetPhase, rawBd.timeMs, rawBd.impulse, rawBd.step, 1.5, "target", true);
      } else {
        const cf = bandColorFamily(rawBd.bandColor);
        addIrStepPair("Target", cf.target, cf.targetPhase, rawBd.timeMs, rawBd.impulse, rawBd.step, 2, "target", true);
        lastIrTargetData.timeMs = [...rawBd.timeMs]; lastIrTargetData.impulse = [...rawBd.impulse]; lastIrTargetData.step = [...rawBd.step];
      }
    }
    if (!inSum && targetBands.length === 0) {
      lastIrTargetData.timeMs = []; lastIrTargetData.impulse = []; lastIrTargetData.step = [];
    }
    // Target sum
    if (targetSum) {
      addIrStepPair("\u03A3 target", sumClr.targetIr, sumClr.targetStep, targetSum.timeMs, targetSum.impulse, targetSum.step, 2, "target", true);
    }

    // --- Corrected per-band ---
    for (const rawBd of corrBands) {
      if (inSum) {
        const cf = bandColorFamily(rawBd.bandColor);
        // b140.3.7: stable label (no delay value in suffix). The delay
        // changes after AUTO alignment; embedding it in the label flips the
        // bandVisMap key, which lost user toggle state on every realign.
        // Delay is still shown in the Delay column of the SUM table.
        addIrStepPair(rawBd.bandName + " corr+XO", cf.corrected, cf.correctedPhase, rawBd.timeMs, rawBd.impulse, rawBd.step, 1.5, "corrected", false);
      } else {
        const cf = bandColorFamily(rawBd.bandColor);
        addIrStepPair("Corrected", cf.corrected, cf.correctedPhase, rawBd.timeMs, rawBd.impulse, rawBd.step, 2, "corrected", false);
        lastIrCorrData.timeMs = [...rawBd.timeMs]; lastIrCorrData.impulse = [...rawBd.impulse]; lastIrCorrData.step = [...rawBd.step];
      }
    }
    if (!inSum && corrBands.length === 0) {
      lastIrCorrData.timeMs = []; lastIrCorrData.impulse = []; lastIrCorrData.step = [];
    }
    // Corrected sum
    if (corrSum) {
      addIrStepPair("\u03A3 corrected", sumClr.corrIr, sumClr.corrStep, corrSum.timeMs, corrSum.impulse, corrSum.step, 2, "corrected", false);
    }

    // IR/Step snapshots — data stored in LINEAR units, apply dB conversion via same pipeline as live data
    if (!inSum) {
      const band = activeBand();
      const snaps = band ? plotSnapshots(band.id, "ir") : [];
      for (const snap of snaps) {
        if (!snap.timeMs) continue;
        const hasIr = snap.impulse && snap.impulse.length > 0;
        const hasSt = snap.step && snap.step.length > 0;
        if (!hasIr && !hasSt) continue;
        const sameSnGrid = snap.timeMs.length === timeMs.length
          && Math.abs((snap.timeMs[0] ?? 0) - (timeMs[0] ?? 0)) < 0.001;
        if (hasIr) {
          // Use same dB conversion pipeline as live data (resampleOnto applies toDb, applyDb for same grid)
          const irData = sameSnGrid ? applyDb(snap.impulse!) : resampleOnto(snap.timeMs, snap.impulse!);
          uSeries.push({ label: snap.label + " IR", stroke: snap.color, width: 1, scale: "y", show: true, dash: [4, 3] });
          uDataArr.push(irData);
          irLegend.push({ label: snap.label + " IR", color: snap.color, dash: true, visible: true, seriesIdx: sIdx, category: "snapshot" });
          sIdx++;
        }
        if (hasSt) {
          const stData = sameSnGrid ? applyDb(snap.step!) : resampleOnto(snap.timeMs, snap.step!);
          uSeries.push({ label: snap.label + " Step", stroke: snap.color + "80", width: 1, scale: "y", show: true, dash: [4, 3] });
          uDataArr.push(stData);
          irLegend.push({ label: snap.label + " Step", color: snap.color + "80", dash: true, visible: true, seriesIdx: sIdx, category: "snapshot" });
          sIdx++;
        }
      }
    }

    // Restore visibility persistence BEFORE Y-range so hidden series are excluded from auto-fit
    if (inSum) {
      for (const e of irLegend) {
        const saved = sumVisMap.get(e.label);
        if (saved !== undefined) e.visible = saved;
      }
    } else {
      for (const e of irLegend) {
        const saved = bandVisMap.get(catKey(e));
        if (saved !== undefined) e.visible = saved;
      }
    }
    for (const e of irLegend) {
      if (!e.visible && e.seriesIdx < uSeries.length) {
        (uSeries[e.seriesIdx] as any).show = false;
      }
    }

    // b141.104 (audit 4.8): the pre-ringing zone hangs off the peak of the
    // curve that rings — corrected, else target (a visible one first) — not
    // off the first measurement, whose peak can sit elsewhere.
    const zonePeakMs = (() => {
      const vis = (lbl: string) => irLegend.find((e) => e.label === lbl)?.visible !== false;
      const cands: { lbl: string; c: { timeMs: number[]; impulse: number[] } | null | undefined }[] = inSum
        ? [{ lbl: "Σ corrected IR", c: corrSum }, { lbl: "Σ target IR", c: targetSum }]
        : [{ lbl: "Corrected IR", c: corrBands[0] }, { lbl: "Target IR", c: targetBands[0] }];
      const pick = cands.find((k) => k.c && k.c.impulse.length > 0 && vis(k.lbl))
        ?? cands.find((k) => k.c && k.c.impulse.length > 0);
      if (!pick?.c) return peakTimeMs;
      let pk = 0, pv = -1;
      for (let i = 0; i < pick.c.impulse.length; i++) {
        const a = Math.abs(pick.c.impulse[i]);
        if (a > pv) { pv = a; pk = i; }
      }
      return pick.c.timeMs[pk] ?? peakTimeMs;
    })();

    // Y range — only from visible series and visible X window (±30ms around peak)
    let yMin = Infinity, yMax = -Infinity;
    const xData = uDataArr[0];
    for (let s = 1; s < uDataArr.length; s++) {
      // Skip hidden series
      if (s < uSeries.length && (uSeries[s] as any).show === false) continue;
      const arr = uDataArr[s];
      for (let j = 0; j < arr.length; j++) {
        // Only consider data within visible X window
        if (xData[j] < xViewMin || xData[j] > xViewMax) continue;
        const v = arr[j];
        if (v > -190 && v < yMin) yMin = v;
        if (v > -190 && v > yMax) yMax = v;
      }
    }
    if (!isFinite(yMin)) { yMin = isDb ? -80 : -1.1; yMax = isDb ? 0 : 1.1; }
    const pad = isDb ? 5 : Math.max(0.05, (yMax - yMin) * 0.05);
    // Set mutable Y range (will be used by range function and fitData)
    const fitYMin = isDb ? Math.max(yMin - pad, -80) : yMin - pad;
    const fitYMax = yMax + pad;
    // If saved scale from irSaveScales, use it; otherwise auto-fit
    if (irUserYScale) {
      irCurYMin = irUserYScale.min;
      irCurYMax = irUserYScale.max;
    } else {
      irCurYMin = fitYMin;
      irCurYMax = fitYMax;
    }

    if (!inSum) setShowLegend(false);
    setCursorValues([]);

    const opts: uPlot.Options = {
      width: w, height: h,
      series: uSeries,
      scales: {
        x: { auto: false, range: () => [irCurXMin, irCurXMax] as uPlot.Range.MinMax },
        y: { auto: false, range: () => [irCurYMin, irCurYMax] as uPlot.Range.MinMax },
      },
      axes: [
        { label: L("мс", "ms"), stroke: "#9b9ba6", grid: { stroke: "rgba(255,255,255,0.12)" }, ticks: { stroke: "rgba(255,255,255,0.20)" },
          values: (_u: uPlot, vals: number[]) => vals.map(v => v == null ? "" : v.toFixed(1)) },
        { label: isDb ? "dBr" : "%", scale: "y", stroke: "#9b9ba6", grid: { stroke: "rgba(255,255,255,0.12)" }, ticks: { stroke: "rgba(255,255,255,0.20)" },
          values: (_u: uPlot, vals: number[]) => vals.map(v => v == null ? "" : isDb ? v.toFixed(0) : v.toFixed(0) + "%"), size: 50 },
      ],
      legend: { show: false },
      cursor: { drag: { x: false, y: false, setScale: false } },
      hooks: {
        draw: maskingActive ? [(u: uPlot) => {
          const ctx = u.ctx;
          const plotLeft = u.bbox.left;
          const plotTop = u.bbox.top;
          const plotHeight = u.bbox.height;
          const peakX = u.valToPos(zonePeakMs, "x", true);
          const maskStartX = u.valToPos(zonePeakMs - maskingMs, "x", true);
          const clampedMaskStart = Math.max(maskStartX, plotLeft);

          ctx.save();
          if (peakX > clampedMaskStart) {
            const nSteps = 30;
            const maskWidthX = peakX - clampedMaskStart;
            if (isDb) {
              ctx.fillStyle = "rgba(34, 197, 94, 0.20)";
              ctx.beginPath();
              for (let s = 0; s <= nSteps; s++) {
                const t = s / nSteps;
                const db = -40 - 40 * t;
                if (s === 0) ctx.moveTo(peakX, u.valToPos(db, "y", true));
                else ctx.lineTo(peakX - t * maskWidthX, u.valToPos(db, "y", true));
              }
              const yBot = u.valToPos(-80, "y", true);
              ctx.lineTo(clampedMaskStart, yBot); ctx.lineTo(peakX, yBot);
              ctx.closePath(); ctx.fill();
              ctx.fillStyle = "rgba(234, 179, 8, 0.16)";
              ctx.beginPath();
              for (let s = 0; s <= nSteps; s++) {
                const t = s / nSteps;
                const db = -26 - 40 * t;
                if (s === 0) ctx.moveTo(peakX, u.valToPos(db, "y", true));
                else ctx.lineTo(peakX - t * maskWidthX, u.valToPos(db, "y", true));
              }
              ctx.lineTo(clampedMaskStart, yBot); ctx.lineTo(peakX, yBot);
              ctx.closePath(); ctx.fill();
            } else {
              ctx.fillStyle = "rgba(234, 179, 8, 0.16)";
              ctx.beginPath();
              for (let s = 0; s <= nSteps; s++) { const t = s / nSteps; ctx.lineTo(peakX - t * maskWidthX, u.valToPos(5.0 * Math.exp(-3 * t), "y", true)); }
              for (let s = nSteps; s >= 0; s--) { const t = s / nSteps; ctx.lineTo(peakX - t * maskWidthX, u.valToPos(-5.0 * Math.exp(-3 * t), "y", true)); }
              ctx.closePath(); ctx.fill();
              ctx.fillStyle = "rgba(34, 197, 94, 0.20)";
              ctx.beginPath();
              for (let s = 0; s <= nSteps; s++) { const t = s / nSteps; ctx.lineTo(peakX - t * maskWidthX, u.valToPos(1.0 * Math.exp(-4 * t), "y", true)); }
              for (let s = nSteps; s >= 0; s--) { const t = s / nSteps; ctx.lineTo(peakX - t * maskWidthX, u.valToPos(-1.0 * Math.exp(-4 * t), "y", true)); }
              ctx.closePath(); ctx.fill();
            }
          }
          if (maskStartX > plotLeft + 2) {
            ctx.fillStyle = "rgba(239, 68, 68, 0.10)";
            ctx.fillRect(plotLeft, plotTop, maskStartX - plotLeft, plotHeight);
          }
          // b141.12: the zone is ~1-2 ms wide under the frequency-aware
          // model — mark its start with a dashed boundary so it reads at
          // the default ±30 ms view, not only when zoomed in.
          if (maskStartX >= plotLeft && peakX > maskStartX) {
            ctx.strokeStyle = "rgba(34, 197, 94, 0.85)";
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(maskStartX, plotTop);
            ctx.lineTo(maskStartX, plotTop + plotHeight);
            ctx.stroke();
            ctx.setLineDash([]);
          }
          ctx.restore();
        }] : [],
        setCursor: [(() => {
          let lastIrCursorIdx: number | null | undefined = undefined;
          return (u: uPlot) => {
            const idx = u.cursor.idx;
            if (idx === lastIrCursorIdx) return;
            lastIrCursorIdx = idx;
            if (idx == null || idx < 0 || idx >= u.data[0].length) { setCursorFreq("—"); setCursorSPL("—"); setCursorValues([]); return; }
            const t = u.data[0][idx];
            setCursorFreq(t != null ? (t as number).toFixed(2) + " ms" : "—");
            const vals: { label: string; color: string; value: string }[] = [];
            for (let si = 1; si < u.series.length; si++) {
              if (!u.series[si].show) continue;
              const v = u.data[si]?.[idx];
              if (v == null || !isFinite(v as number) || (v as number) <= -190) continue;
              const stroke = (uSeries[si] as any)?.stroke;
              vals.push({
                label: String(u.series[si].label ?? ""),
                color: typeof stroke === "string" && stroke !== "transparent" ? stroke : "#ccc",
                value: isDb ? `${(v as number).toFixed(0)} dB` : `${(v as number).toFixed(1)}%`,
              });
            }
            setCursorValues(vals);
            setCursorSPL("—");
          };
        })()],
      },
    };
    try {
      chart = new uPlot(opts, uDataArr as uPlot.AlignedData, containerRef);
      if (oldIrChart) { try { oldIrChart.destroy(); } catch (_) {} }
      // Restore user zoom if saved (irCurYMin/Max already set from data or saved scale)
      if (irUserXScale) {
        irRestoreScales();
      }
      setLegendEntries(irLegend);
      setShowLegend(true);
    } catch (e) {
      console.error("IR chart error:", e);
      if (oldIrChart) { try { oldIrChart.destroy(); } catch (_) {} }
    }
  }

  function renderGdChart(
    freq: number[], measGdMs: number[],
    targetGdMs: number[] | null, corrGdMs: number[] | null,
    clr: { meas: string; target: string; corr: string } = defaultGdColors,
    cfg: { meas: boolean; target: boolean; corr: boolean } = { meas: true, target: true, corr: true },
  ) {
    const oldGdChart = chart;
    chart = undefined;
    if (!containerRef) {
      if (oldGdChart) { try { oldGdChart.destroy(); } catch (_) {} }
      return;
    }
    const rect = containerRef.getBoundingClientRect();
    const w = Math.max(rect.width, 400);
    const h = Math.max(rect.height, 200);

    const emptyData = freq.map(() => NaN);
    const uSeries: uPlot.Series[] = [{}];
    const uDataArr: number[][] = [freq];

    // Series 1: Measurement GD
    uSeries.push({ label: "Meas GD", stroke: clr.meas, width: 1.5, scale: "y", show: cfg.meas });
    uDataArr.push(measGdMs);

    // Series 2: Target GD
    uSeries.push({ label: "Target GD", stroke: clr.target, width: 1.5, dash: [6, 3], scale: "y", show: cfg.target });
    uDataArr.push(targetGdMs ?? emptyData);

    // Series 3: Corrected GD
    uSeries.push({ label: "Corr GD", stroke: clr.corr, width: 1.5, scale: "y", show: cfg.corr });
    uDataArr.push(corrGdMs ?? emptyData);

    // GD snapshots
    const gdSnapEntries: LegendEntry[] = [];
    {
      const band = activeBand();
      const snaps = band ? plotSnapshots(band.id, "gd") : [];
      for (const snap of snaps) {
        if (snap.freq && snap.gdMs) {
          const snapData = freq.map(f => {
            if (f < snap.freq![0] || f > snap.freq![snap.freq!.length - 1]) return NaN;
            let lo = 0, hi = snap.freq!.length - 1;
            while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (snap.freq![mid] <= f) lo = mid; else hi = mid; }
            const dt = snap.freq![hi] - snap.freq![lo];
            const frac = dt > 0 ? (f - snap.freq![lo]) / dt : 0;
            return snap.gdMs![lo] + frac * (snap.gdMs![hi] - snap.gdMs![lo]);
          });
          const vis = bandVisMap.get(snap.label) !== false;
          const sIdx = uSeries.length;
          uSeries.push({ label: snap.label, stroke: snap.color, width: 1.5, dash: [4, 3], scale: "y", show: vis });
          uDataArr.push(snapData);
          gdSnapEntries.push({ label: snap.label, color: snap.color, dash: true, visible: vis, seriesIdx: sIdx, category: "snapshot" });
        }
      }
    }

    // b141.104 (audit 4.19): initial range from the visible curves only.
    let yMin = Infinity, yMax = -Infinity;
    for (let s = 1; s < uDataArr.length; s++) {
      if ((uSeries[s] as any).show === false) continue;
      for (const v of uDataArr[s]) { if (isFinite(v)) { if (v < yMin) yMin = v; if (v > yMax) yMax = v; } }
    }
    const pad = Math.max(0.5, (yMax - yMin) * 0.1);
    if (!isFinite(yMin)) { yMin = -5; yMax = 20; }
    // Restore persisted GD Y scale if available (from toggle redraw)
    if (gdUserYMin != null && gdUserYMax != null) {
      yMin = gdUserYMin; yMax = gdUserYMax;
      gdUserYMin = null; gdUserYMax = null;
    } else {
      yMin -= pad; yMax += pad;
    }
    gdCurYMin = yMin; gdCurYMax = yMax;

    const inSum = isSum();
    const stripAlpha = (c: string) => c.length === 9 ? c.slice(0, 7) : c;
    const gdLegend: LegendEntry[] = [];
    if (measGdMs.some((v) => Number.isFinite(v))) {
      gdLegend.push({ label: inSum ? "\u03A3 meas GD" : "Meas GD", color: stripAlpha(clr.meas), dash: false, visible: cfg.meas, seriesIdx: 1, category: "measurement" });
    }
    if (targetGdMs != null) {
      gdLegend.push({ label: inSum ? "\u03A3 target GD" : "Target GD", color: clr.target, dash: true, visible: cfg.target, seriesIdx: 2, category: "target" });
    }
    if (corrGdMs != null) {
      gdLegend.push({ label: inSum ? "\u03A3 corrected GD" : "Corr GD", color: clr.corr, dash: false, visible: cfg.corr, seriesIdx: 3, category: "corrected" });
    }
    gdLegend.push(...gdSnapEntries);

    setCursorValues([]);

    const opts: uPlot.Options = {
      width: w, height: h,
      series: uSeries,
      scales: {
        x: { ...keptLogXRange(persistedXMin, persistedXMax, F_MIN_WORK, F_MAX_WORK), distr: 3 },
        y: { auto: false, range: () => [gdCurYMin, gdCurYMax] as uPlot.Range.MinMax },
      },
      axes: [
        { stroke: "#9b9ba6", grid: { stroke: "rgba(255,255,255,0.12)" }, ticks: { stroke: "rgba(255,255,255,0.20)" }, ...(freqAxisTicks as Partial<uPlot.Axis>) },
        { label: L("мс", "ms"), scale: "y", stroke: "#9b9ba6", grid: { stroke: "rgba(255,255,255,0.12)" }, ticks: { stroke: "rgba(255,255,255,0.20)" },
          values: (_u: uPlot, vals: number[]) => vals.map(v => v == null ? "" : v.toFixed(1)), size: 50 },
      ],
      legend: { show: false },
      cursor: { drag: { x: false, y: false, setScale: false } },
      hooks: {
        setCursor: [(() => {
          let lastGdCursorIdx: number | null | undefined = undefined;
          return (u: uPlot) => {
            const idx = u.cursor.idx;
            if (idx === lastGdCursorIdx) return;
            lastGdCursorIdx = idx;
            if (idx == null || idx < 0 || idx >= u.data[0].length) { setCursorFreq("—"); setCursorSPL("—"); setCursorValues([]); return; }
            const f = u.data[0][idx];
            setCursorFreq(f != null ? fmtFreq(f) : "—");
            const at = (k: number) => (u.series[k]?.show === false ? null : u.data[k]?.[idx]);
            const vals: { label: string; color: string; value: string }[] = [];
            const m = at(1); if (m != null && isFinite(m as number)) vals.push({ label: "Meas", color: clr.meas, value: (m as number).toFixed(2) + " ms" });
            const t = at(2); if (t != null && isFinite(t as number)) vals.push({ label: "Target", color: clr.target, value: (t as number).toFixed(2) + " ms" });
            const c = at(3); if (c != null && isFinite(c as number)) vals.push({ label: "Corr", color: clr.corr, value: (c as number).toFixed(2) + " ms" });
            setCursorValues(vals);
            setCursorSPL(vals.length > 0 ? vals.map(v => v.value).join(" / ") : "—");
          };
        })()],
      },
    };
    try {
      cacheOrigStrokes(uSeries);
      chart = new uPlot(opts, uDataArr as uPlot.AlignedData, containerRef);
      if (oldGdChart) { try { oldGdChart.destroy(); } catch (_) {} }
      setLegendEntries(gdLegend);
      setShowLegend(gdLegend.length > 0);
    } catch (e) {
      console.error(e);
      if (oldGdChart) { try { oldGdChart.destroy(); } catch (_) {} }
    }
  }

  // ----------------------------------------------------------------
  // Single band rendering
  // ----------------------------------------------------------------
  async function renderBandMode(band: BandState, showPhase: boolean, showMag: boolean, showTarget: boolean) {
    const gen = ++renderGen;
    if (chartBandId !== band.id) chartBandId = null; // block SNAP during band switch until new chart is up
    zoomCenter = 0; // reset before async — will be recalculated from measurement
    // b141.77: the EXPORTED FIR's realized response, drawn as «FIR» next to the
    // model «Corrected». Same request as the WAV export (metadata only, shared
    // cache), started now — in parallel with the main evaluation and with the
    // export settings read synchronously so the render effect tracks them.
    const firPromise = band.targetEnabled && (band.measurement || (band.peqBands?.length ?? 0) > 0)
      ? evaluateBandFull(firExportRequest(band, { omitImpulse: true })).catch((e) => {
          console.warn("[SPL FIR] export FIR failed:", e); return null;
        })
      : Promise.resolve(null);
    try {
      // b139.2: migrated to canonical BandEvaluator. Adapter below preserves
      // the legacy { measurement, freq, targetMag, targetPhase } shape so the
      // ~700-line renderBandMode body keeps reading result.measurement.foo
      // unchanged. Equivalence proven by b139.1 unit tests (max diff 1e-9).
      const evalRes = await evaluateBandFull({ band, sampleRate: exportSampleRate() });
      if (gen !== renderGen) return; // stale render, discard

      // b140.3.2: when extension is available, switch the chart's display grid
      // to the wide extendedFreq and resample existing native fields onto it
      // with NaN outside native (so they render only inside native range — the
      // synthesized "extension" portion is drawn separately as a faded series).
      if (evalRes.extendedFreq && evalRes.nativeRange && evalRes.extendedMeasurementMag) {
        const extFreq = evalRes.extendedFreq;
        const srcFreq = evalRes.freq;
        const fLo = srcFreq[0], fHi = srcFreq[srcFreq.length - 1];
        const interp = (src: number[] | null): number[] | null =>
          src ? interpOnGrid(srcFreq, src, extFreq, { outside: "nan" }) as number[] : null;
        // b141.9: phase arrays are wrapped (±180) — shortest-arc interp so
        // the LR-crossover wrap at fc doesn't draw a bogus mid-value bin.
        const interpPh = (src: number[] | null): number[] | null =>
          src ? interpPhaseOnGrid(srcFreq, src, extFreq, { outside: "nan" }) as number[] : null;
        evalRes.measurementMag = interp(evalRes.measurementMag);
        evalRes.measurementPhase = interpPh(evalRes.measurementPhase);
        evalRes.targetMag = interp(evalRes.targetMag);
        evalRes.targetPhase = interpPh(evalRes.targetPhase);
        evalRes.peqMag = interp(evalRes.peqMag) ?? new Array(extFreq.length).fill(0);
        evalRes.peqPhase = interpPh(evalRes.peqPhase) ?? new Array(extFreq.length).fill(0);
        evalRes.correctedMag = interp(evalRes.correctedMag);
        evalRes.correctedPhase = interpPh(evalRes.correctedPhase);
        evalRes.combinedTargetMag = interp(evalRes.combinedTargetMag);
        evalRes.combinedTargetPhase = interpPh(evalRes.combinedTargetPhase);
        evalRes.crossSectionMag = interp(evalRes.crossSectionMag);
        evalRes.crossSectionPhase = interpPh(evalRes.crossSectionPhase);
        evalRes.freq = extFreq;
      }

      const result = {
        freq: evalRes.freq,
        targetMag: evalRes.targetMag,
        targetPhase: evalRes.targetPhase,
        measurement: band.measurement
          ? {
              ...band.measurement,
              freq: evalRes.freq,
              magnitude: evalRes.measurementMag ?? band.measurement.magnitude,
              phase: evalRes.measurementPhase ?? band.measurement.phase,
            }
          : null,
      };

      if (!result.freq) {
        try { if (chart) { chart.destroy(); chart = undefined; } } catch (_) { chart = undefined; }
        chartBandId = null;
        setShowLegend(false);
        setCursorFreq("—"); setCursorSPL("—"); setCursorPhase("—");
        return;
      }

      // Compute zoom anchor: avg magnitude in passband (adaptive to HP/LP), or 0 dB without measurement
      if (result.measurement) {
        // Determine passband from actual HP/LP filters
        const [effLow, effHigh] = passbandRange(band.target.high_pass?.freq_hz, band.target.low_pass?.freq_hz);

        let s = 0, n = 0;
        for (let i = 0; i < result.measurement.freq.length; i++) {
          const v = result.measurement.magnitude[i];
          if (!isFinite(v)) continue; // b140.3.2: skip NaN bins outside native range
          if (result.measurement.freq[i] >= effLow && result.measurement.freq[i] <= effHigh) {
            s += v; n++;
          }
        }
        zoomCenter = n > 0 ? s / n : 0;
      } else {
        zoomCenter = 0;
      }

      // Строим серии для одной полосы
      const uSeries: uPlot.Series[] = [{}];
      const uData: (number | null)[][] = [result.freq];
      const legend: LegendEntry[] = [];
      let sIdx = 1;

      const measVisible = true;

      // Derive color family from band color
      const cf = bandColorFamily(band.color);

      if (result.measurement && showMag) {
        uSeries.push({ label: result.measurement.name + " dB", stroke: cf.meas, width: 1.5, scale: "mag" });
        uData.push(result.measurement.magnitude);
        legend.push({ label: "Measurement", color: cf.meas, dash: false, visible: measVisible, seriesIdx: sIdx, category: "measurement" });
        sIdx++;

        if (showPhase && result.measurement.phase) {
          uSeries.push({ label: result.measurement.name + " \u00B0", stroke: cf.measPhase, width: 1, dash: [6, 3], scale: "phase" });
          uData.push(wrapPhase(result.measurement.phase));
          legend.push({ label: "Meas \u00B0", color: cf.measPhase, dash: true, visible: measVisible, seriesIdx: sIdx, category: "measurement" });
          sIdx++;
        }
      }

      if (showTarget && result.targetMag && result.targetMag.length > 0) {
        uSeries.push({ label: "Target dB", stroke: cf.target, width: 1.5, dash: [8, 4], scale: "mag" });
        uData.push(result.targetMag);
        legend.push({ label: "Target", color: cf.target, dash: false, visible: true, seriesIdx: sIdx, category: "target" });
        sIdx++;
      }

      if (showTarget && result.targetPhase && result.targetPhase.length > 0 && showPhase) {
        // b141.104 (audit 4.1): every phase curve of the band goes through
        // the one polarity rule — Corrected°, FIR°, Corr FIR° below too.
        const phase = polarityPhase(result.targetPhase, !!band.inverted);
        uSeries.push({ label: "Target \u00B0", stroke: cf.targetPhase, width: 1, dash: [4, 4], scale: "phase" });
        uData.push(wrapPhase(phase));
        legend.push({ label: "Target \u00B0", color: cf.targetPhase, dash: true, visible: true, seriesIdx: sIdx, category: "target" });
        sIdx++;
      }

      // Corrected curve = measurement + PEQ + cross-section (filters + makeup)
      let peqDotsInfo: { seriesIdx: number; dataIndices: Set<number> } | undefined;
      // b141.96: no PEQ (e.g. right after «Очистить») = no dots. The old
      // indices survived and were drawn on whatever series took the PEQ slot.
      activePeqDots = null;
      const hasPeq = band.peqBands && band.peqBands.length > 0;
      const hasFilters = band.targetEnabled && (band.target.high_pass || band.target.low_pass);
      if (!result.measurement && hasPeq && showMag && evalRes.peqMag) {
        const firForShift = await firPromise;
        if (gen !== renderGen) return;
        peqFileShiftDb = firForShift?.fir
          ? (band.target.reference_level_db ?? 0) - firForShift.fir.normDb
          : 0;
        const peqOnly = evalRes.peqMag.map((v: number) => v + zoomCenter + peqFileShiftDb);
        const enabledBands = band.peqBands!.filter((b: PeqBand) => b.enabled);
        const dotIndices = new Set<number>();
        for (const pb of enabledBands) {
          let bestIdx = 0, bestDist = Infinity;
          for (let k = 0; k < result.freq!.length; k++) {
            const d = Math.abs(result.freq![k] - pb.freq_hz);
            if (d < bestDist) { bestDist = d; bestIdx = k; }
          }
          dotIndices.add(bestIdx);
        }
        const peqSIdx = sIdx;
        uSeries.push({ label: "PEQ dB", stroke: PEQ_COLOR, width: 1.5, scale: "mag", points: { show: false } });
        uData.push(peqOnly);
        legend.push({ label: "PEQ", color: PEQ_COLOR, dash: false, visible: true, seriesIdx: sIdx, category: "peq" });
        sIdx++;
        peqDotsInfo = { seriesIdx: peqSIdx, dataIndices: dotIndices };
        activePeqDots = peqDotsInfo;
      }
      if (result.measurement && (hasPeq || hasFilters)) {
        try {
          const isHybrid = exportHybridPhase();

          // PEQ correction. b139.4b: use evalRes.peqMag/peqPhase (already
          // computed by BandEvaluator on measurement.freq grid) instead of a
          // duplicate compute_peq_complex IPC.
          let peqMag: number[] | null = null;
          let peqPhase: number[] | null = null;
          if (hasPeq) {
            const pm = evalRes.peqMag;
            const pp = evalRes.peqPhase;
            peqMag = pm;
            peqPhase = pp;

            // PEQ-only response curve (0 dB baseline) with dots at PEQ band frequencies
            if (showMag) {
              // b141.140: at the level it has in the exported file — the file
              // is normalized to peak at 0 dB, so a +20 dB shelf does not put
              // +20 dB into the signal. Shift = the FIR's normalization gain
              // (level-free); 0 dBr baseline otherwise (normalized later).
              const firForShift = await firPromise;
              if (gen !== renderGen) return;
              peqFileShiftDb = firForShift?.fir
                ? (band.target.reference_level_db ?? 0) - firForShift.fir.normDb
                : 0;
              const peqOnly = pm.map((v: number) => v + zoomCenter + peqFileShiftDb);
              // Collect dot indices for PEQ band markers
              const enabledBands = band.peqBands!.filter((b: PeqBand) => b.enabled);
              const dotIndices = new Set<number>();
              for (const pb of enabledBands) {
                let bestIdx = 0, bestDist = Infinity;
                for (let k = 0; k < result.freq!.length; k++) {
                  const d = Math.abs(result.freq![k] - pb.freq_hz);
                  if (d < bestDist) { bestDist = d; bestIdx = k; }
                }
                dotIndices.add(bestIdx);
              }
              const peqSIdx = sIdx;
              uSeries.push({
                label: "PEQ dB", stroke: PEQ_COLOR, width: 1.5, scale: "mag",
                points: { show: false },
              });
              uData.push(peqOnly);
              legend.push({ label: "PEQ", color: PEQ_COLOR, dash: false, visible: true, seriesIdx: sIdx, category: "peq" });
              sIdx++;
              peqDotsInfo = { seriesIdx: peqSIdx, dataIndices: dotIndices };
              activePeqDots = peqDotsInfo;
            }
          }

          // b139.4c: corrected mag/phase come from BandEvaluator (single
          // unified path through reconstructTargetPhase). The view-specific
          // passband normalization (corrOffset) stays here.
          // b141.124 (external audit 2026-10-29): `correctedMag` is null only when
          // the filter section failed. A «measurement + PEQ» stand-in was drawn
          // here as «Corrected», without the crossovers the file has; b141.118
          // closed this for Σ only. Now there is simply no such curve.
          const fullCorrected = evalRes.correctedMag ? [...evalRes.correctedMag] : null;

          // Normalize corrected to target in passband (b82.06)
          let corrOffsetUsed = 0;
          let firDevForPhase: number[] | null = null;
          let fileForPhase: number[] | null = null;
          if (result.targetMag && fullCorrected) {
            const [eL, eH] = passbandRange(band.target.high_pass?.freq_hz, band.target.low_pass?.freq_hz);
            let dSum = 0, dN = 0;
            for (let k = 0; k < result.measurement.freq.length; k++) {
              const t = result.targetMag[k], c = fullCorrected[k];
              if (!isFinite(t) || !isFinite(c)) continue; // b140.3.2 NaN-safe
              if (result.measurement.freq[k] >= eL && result.measurement.freq[k] <= eH) {
                dSum += t - c;
                dN++;
              }
            }
            const corrOffset = dN > 0 ? dSum / dN : 0;
            corrOffsetUsed = Math.abs(corrOffset) > 0.01 ? corrOffset : 0;
            if (Math.abs(corrOffset) > 0.01) {
              for (let k = 0; k < fullCorrected.length; k++) {
                if (isFinite(fullCorrected[k])) fullCorrected[k] += corrOffset;
              }
            }
          }

          if (showMag) {
            const corrLabel = isHybrid ? "Corrected + XO" : "Corrected";
            if (fullCorrected) {
            uSeries.push({
              label: corrLabel + " dB",
              stroke: cf.corrected,
              width: 2.5,
              scale: "mag",
            });
            uData.push(fullCorrected);
            legend.push({ label: corrLabel, color: cf.corrected, dash: false, visible: true, seriesIdx: sIdx, category: "corrected" });
            sIdx++;
            }

            // b141.77/78: measurement × the exported FIR = «Corrected» + what the
            // file does beyond the model (realized − requested, fir::band).
            // Same level as «Corrected», so the two overlay where they agree.
            const firRes = await firPromise;
            if (gen !== renderGen) return;
            if (firRes?.fir && firRes.fir.devMag.length > 0) {
              const dev = interpOnGrid(firRes.freq, firRes.fir.devMag, result.freq!, { logSpace: true, outside: "clamp" }) as number[];
              const nyq = firRes.fir.sampleRate / 2;
              if (fullCorrected) {
              const firCorr = fullCorrected.map((c: number, k: number) =>
                result.freq![k] < nyq && isFinite(c) ? c + dev[k] : NaN);
              uSeries.push({ label: "Corr FIR dB", stroke: cf.corrected, width: 1.5, dash: [2, 3], scale: "mag" });
              uData.push(firCorr);
              legend.push({ label: "Corr FIR", color: cf.corrected, dash: false, visible: true, seriesIdx: sIdx, category: "corrfir" });
              sIdx++;
              }

              // b141.79: THE curve that goes into the file (the Export tab's
              // «FIR»): the realized filter response itself. b141.140: at the
              // file's own level, on the 0 dBr baseline like PEQ — the file
              // peaks at 0 dB, so this curve never rises above 0. Lifting it
              // onto «target + PEQ» drew a band with a +20 dB shelf at +16 dB.
              {
                const rMag = resampleOnLogGrid(firRes.freq, firRes.fir.realizedMag, result.freq!);
                const fileMag = rMag.map((v, k) => result.freq![k] < nyq ? v + zoomCenter : NaN);
                uSeries.push({ label: "FIR dB", stroke: cf.target, width: 1.5, scale: "mag" });
                uData.push(fileMag);
                legend.push({ label: "FIR", color: cf.target, dash: false, visible: true, seriesIdx: sIdx, category: "fir" });
                sIdx++;
                fileForPhase = resampleOnLogGrid(firRes.freq, firRes.fir.realizedPhase, result.freq!);
              }
              firDevForPhase = interpPhaseOnGrid(firRes.freq, firRes.fir.devPhase, result.freq!, { logSpace: true, outside: "clamp" }) as number[];
            }
          }

          // b139.4c: corrected phase from BandEvaluator (Gaussian/subsonic
          // reconstruction is unified with target \u2014 bug fix for SPL tab).
          const fullCorrectedPhase: number[] | null = evalRes.correctedPhase
            ? polarityPhase(evalRes.correctedPhase, !!band.inverted)
            : null;
          if (fullCorrectedPhase && showPhase) {
            const phaseLabel = isHybrid ? "Corrected + XO" : "Corrected";
            uSeries.push({
              label: phaseLabel + " \u00B0",
              stroke: cf.correctedPhase,
              width: 1.5,
              dash: [4, 4],
              scale: "phase",
            });
            uData.push(wrapPhase(fullCorrectedPhase));
            legend.push({ label: phaseLabel + " \u00B0", color: cf.correctedPhase, dash: true, visible: true, seriesIdx: sIdx, category: "corrected" });
            sIdx++;
          }
          if (fullCorrectedPhase && showPhase && firDevForPhase) {
            const dv = firDevForPhase;
            uSeries.push({ label: "Corr FIR °", stroke: cf.correctedPhase, width: 1, dash: [2, 3], scale: "phase" });
            uData.push(wrapPhase(fullCorrectedPhase.map((p, k) => p + (dv[k] ?? 0))));
            legend.push({ label: "Corr FIR °", color: cf.correctedPhase, dash: true, visible: false, seriesIdx: sIdx, category: "corrfir" });
            sIdx++;
          }
          if (showPhase && fileForPhase) {
            uSeries.push({ label: "FIR °", stroke: cf.targetPhase, width: 1, dash: [4, 4], scale: "phase" });
            uData.push(wrapPhase(polarityPhase(fileForPhase, !!band.inverted)));
            legend.push({ label: "FIR °", color: cf.targetPhase, dash: true, visible: true, seriesIdx: sIdx, category: "fir" });
            sIdx++;
          }
        } catch (e) {
          console.warn("Correction computation failed:", e);
        }
      }

      // Floor bounce
      let floorBounceNulls: number[] | undefined;
      const fb = band.settings?.floorBounce;
      if (fb && fb.enabled) {
        const fbResult = computeFloorBounce(fb.speakerHeight, fb.micHeight, fb.distance);
        floorBounceNulls = fbResult.nullFreqs;
      }

      // b140.3.2: faded extension series — measurement / corrected synthesized
      // outside the native measurement range via target shape + Hilbert phase.
      // null inside native (existing solid series covers it); values outside
      // come from evaluateBandFull's extendedMeasurement/CorrectedMag.
      if (
        showMag &&
        evalRes.extendedFreq && evalRes.nativeRange &&
        evalRes.extendedMeasurementMag
      ) {
        const [fLo, fHi] = evalRes.nativeRange;
        const fadedMeas = cf.meas.startsWith("#") && cf.meas.length === 7
          ? cf.meas + "60" : cf.meas;
        const extMeasOnly = evalRes.extendedFreq.map((f, j) =>
          (f < fLo || f > fHi) ? evalRes.extendedMeasurementMag![j] : null,
        );
        uSeries.push({
          label: "Meas (ext)",
          stroke: fadedMeas,
          width: 1.5,
          dash: [3, 3],
          scale: "mag",
          spanGaps: false as any,
        });
        uData.push(extMeasOnly as unknown as number[]);
        legend.push({
          label: "Meas (ext)", color: fadedMeas, dash: true,
          visible: measVisible, seriesIdx: sIdx, category: "measurement",
        });
        sIdx++;

        if (evalRes.extendedCorrectedMag && (hasPeq || hasFilters)) {
          const fadedCorr = cf.corrected.startsWith("#") && cf.corrected.length === 7
            ? cf.corrected + "60" : cf.corrected;
          const extCorrOnly = evalRes.extendedFreq.map((f, j) =>
            (f < fLo || f > fHi) ? evalRes.extendedCorrectedMag![j] : null,
          );
          uSeries.push({
            label: "Corr (ext)",
            stroke: fadedCorr,
            width: 1.5,
            dash: [3, 3],
            scale: "mag",
            spanGaps: false as any,
          });
          uData.push(extCorrOnly as unknown as number[]);
          legend.push({
            label: "Corr (ext)", color: fadedCorr, dash: true,
            visible: true, seriesIdx: sIdx, category: "corrected",
          });
          sIdx++;
        }
      }

      // --- Snapshot overlays (per-band, drawn on top of live & ext curves) ---
      const snaps = freqSnapshots(band.id);
      // b141.104 (audit 4.24): a snapshot ends where its own grid ends (a
      // gap, as on GD/Export) — it was continued by a flat line of its edge
      // value.
      const gapOutside = (a: (number | null)[]): (number | null)[] =>
        a.map((v) => (v == null || !Number.isFinite(v) ? null : v));
      for (const snap of snaps) {
        const sameGrid = snap.freq.length === result.freq!.length
          && snap.freq[0] === result.freq![0]
          && snap.freq[snap.freq.length - 1] === result.freq![result.freq!.length - 1];
        const interpolateArr = (srcArr: (number | null)[]): (number | null)[] => {
          if (sameGrid) return gapOutside(srcArr);
          return gapOutside(interpOnGrid(snap.freq, srcArr, result.freq!, { outside: "nan" }));
        };
        // b141.9: wrapped phase — shortest-arc interp (null gaps still propagate).
        const interpolatePhaseArr = (srcArr: (number | null)[]): (number | null)[] => {
          if (sameGrid) return gapOutside(srcArr);
          return gapOutside(interpPhaseOnGrid(snap.freq, srcArr, result.freq!, { outside: "nan" }));
        };

        const snapMag = snap.mag.length > 0 ? interpolateArr(snap.mag) : null;
        const snapPhase = snap.phase.length > 0 ? interpolatePhaseArr(snap.phase) : null;

        // Magnitude series (only if captured with at least one finite point)
        if (snapMag && snapMag.some((v) => v != null)) {
          uSeries.push({
            label: `${snap.label} dB`,
            stroke: snap.color,
            width: 2,
            dash: [5, 3],
            scale: "mag",
            _alreadyNormalized: snap.alreadyNormalized === true,
          } as uPlot.Series);
          uData.push(snapMag);
          legend.push({ label: snap.label, color: snap.color, dash: true, visible: true, seriesIdx: sIdx, category: "snapshot" });
          sIdx++;
        }

        // Phase series (only if captured)
        if (snapPhase && snapPhase.some((v) => v != null)) {
          uSeries.push({
            label: `${snap.label} \u00B0`,
            stroke: snap.color,
            width: 1.25,
            dash: [2, 2],
            scale: "phase",
          });
          uData.push(snapPhase);
          legend.push({ label: `${snap.label} \u00B0`, color: snap.color, dash: true, visible: true, seriesIdx: sIdx, category: "snapshot" });
          sIdx++;
        }
      }

      // Normalize live mag series to dBr (0 = passband level); WYSIWYG
      // snapshots captured from chart.data are already in dBr.
      if (zoomCenter !== 0) {
        for (let i = 0; i < uSeries.length; i++) {
          const sr = uSeries[i] as any;
          if (sr.scale === "mag" && !sr._alreadyNormalized) {
            uData[i] = uData[i].map((v) => v != null && isFinite(v) ? v - zoomCenter : v);
          }
        }
      }
      zoomCenter = 0; // after normalization, center is 0 dBr

      if (gen !== renderGen) return;
      requestAnimationFrame(() => {
        if (gen !== renderGen || !containerRef) return;
        chartBandId = band.id;
        renderChart({
          freq: result.freq!,
          uSeries,
          uData,
          hasMeasurements: !!result.measurement,
          legend,
          floorBounceNulls,
        });
      });
    } catch (e) {
      console.error("Band render failed:", e);
    }
  }

  /** SUM mode rendering via evaluateSum. */
  async function renderSumMode(showPhase: boolean, showMag: boolean, showTarget: boolean) {
    // b140.3.1.6: PEQ dots are band-mode-only — clear before rendering SUM.
    activePeqDots = null;
    const gen = ++renderGen;
    chartBandId = null;
    zoomCenter = 0;
    // 2026-09-05 audit: no JSON clone here — it minted fresh measurement
    // objects on every render, so the identity-keyed eval cache missed on
    // every Σ toggle (full N-band DSP per click). evaluateSum snapshots the
    // scalar fields itself and keys measurements by identity.
    const pair=junction();
    const bands: BandState[] = pair?[pair.a,pair.b]:appState.bands;
    // b141.78: each band's EXPORTED FIR (metadata only, shared cache), started
    // with the export settings read now — for the Σ «FIR» row.
    const firPromises = bands.map((b) => b.targetEnabled && b.measurement
      ? evaluateBandFull(firExportRequest(b, { omitImpulse: true })).catch(() => null)
      : Promise.resolve(null));
    try {
      const result = await evaluateSum(bands, {
        sampleRate: exportSampleRate(),
        targetDelayed: untrack(() => targetCarriesDelay(appState.bands as BandState[])),
      });
      if (gen !== renderGen) return;

      const freq = result.freq;
      const uSeries: uPlot.Series[] = [{}];
      const uData: (number | null)[][] = [freq];
      const legend: LegendEntry[] = [];
      let sIdx = 1;

      // Compute HF arrival reference delay so Σ phase stays readable at HF (a7)
      const corrGdParts = bands.map((b, i) => {
        const pb = result.perBandCorrected[i];
        if (!pb) return null;
        return {
          mag: pb.mag,
          phase: pb.phase,
          sign: (b.inverted ? -1 : 1) as 1 | -1,
          delay: b.alignmentDelay ?? 0,
        };
      });
      const tgtGdParts = bands.map((b, i) => {
        const pb = result.perBandTarget[i];
        if (!pb) return null;
        return {
          mag: pb.mag,
          phase: pb.phase,
          sign: (b.inverted ? -1 : 1) as 1 | -1,
          delay: result.targetDelayed ? (b.alignmentDelay ?? 0) : 0,
        };
      });
      const highestHpHz = bands.reduce((mx, b) => {
        if (!b.targetEnabled) return mx;
        const hp = b.target.high_pass?.freq_hz ?? 0;
        return hp > mx ? hp : mx;
      }, 0);
      const autoRefSec = result.correctedCoherent && corrGdParts.some(Boolean)
        ? sumHfRefDelaySeconds(freq, corrGdParts, highestHpHz)
        : result.targetDelayed && tgtGdParts.some(Boolean)
          ? sumHfRefDelaySeconds(freq, tgtGdParts, highestHpHz)
          : 0;
      setSumAutoRefDelayMs(autoRefSec * 1000);
      const refDelaySec = untrack(sumPhaseAutoRef)
        ? autoRefSec
        : untrack(sumPhaseManualRefMs) / 1000;
      const tgtRefDelaySec = result.targetDelayed ? refDelaySec : 0;

      if (showTarget) {
        // Per-band target curves (visible:false by default — populate the
        // legend grid so each band has a Target cell to toggle on demand).
        for (let i = 0; i < bands.length; i++) {
          const pb = result.perBandTarget[i];
          if (!pb) continue;
          const cf = bandColorFamily(bands[i].color);
          uSeries.push({
            label: `${bands[i].name} tgt`, stroke: cf.target, width: 1.5,
            dash: [8, 4], scale: "mag",
          });
          uData.push(pb.mag);
          legend.push({
            label: `${bands[i].name} tgt`, color: cf.target, dash: false,
            visible: false, seriesIdx: sIdx, category: "target",
          });
          sIdx++;
          if (showPhase) {
            uSeries.push({
              label: `${bands[i].name} tgt °`, stroke: cf.targetPhase,
              width: 1, dash: [4, 4], scale: "phase",
            });
            const tgtBandDelay = result.targetDelayed ? (bands[i].alignmentDelay ?? 0) : 0;
            uData.push(maskStopbandPhase(pb.mag, wrapPhase(phaseEnteringSum(freq, pb.phase, !!bands[i].inverted, tgtBandDelay - tgtRefDelaySec))));
            legend.push({
              label: `${bands[i].name} tgt °`, color: cf.targetPhase, dash: true,
              visible: false, seriesIdx: sIdx, category: "target",
            });
            sIdx++;
          }
        }

        if (result.sumTargetMag) {
          uSeries.push({
            label: "Σ цель", stroke: SUM_TARGET_COLOR, width: 2.5,
            dash: [8, 4], scale: "mag",
          });
          uData.push(result.sumTargetMag);
          legend.push({
            label: "Σ цель", color: SUM_TARGET_COLOR, dash: true,
            visible: true, seriesIdx: sIdx, category: "target",
          });
          sIdx++;
          if (showPhase && result.sumTargetPhase) {
            uSeries.push({
              label: "Σ цель °", stroke: SUM_TARGET_PHASE_COLOR,
              width: 1.5, dash: [4, 4], scale: "phase",
            });
            uData.push(wrapPhase(shiftPhaseByRefDelay(freq, result.sumTargetPhase, tgtRefDelaySec)));
            legend.push({
              label: "Σ цель °", color: SUM_TARGET_PHASE_COLOR, dash: true,
              visible: true, seriesIdx: sIdx, category: "target",
            });
            sIdx++;
          }
        }
      }

      // b140.3.1: Σ Corrected + per-band corrected.
      if (showMag && result.sumCorrectedMag) {
        const sumLabel = result.correctedCoherent ? "Σ corr" : "Σ corr (incoh)";
        uSeries.push({
          label: sumLabel, stroke: SUM_CORRECTED_COLOR, width: 3, scale: "mag",
        });
        uData.push(result.sumCorrectedMag);
        legend.push({
          label: sumLabel, color: SUM_CORRECTED_COLOR, dash: false,
          visible: true, seriesIdx: sIdx, category: "corrected",
        });
        sIdx++;
        if (showPhase && result.correctedCoherent && result.sumCorrectedPhase) {
          uSeries.push({
            label: "Σ corr °", stroke: SUM_CORRECTED_COLOR,
            width: 1.5, dash: [4, 4], scale: "phase",
          });
          uData.push(wrapPhase(shiftPhaseByRefDelay(freq, result.sumCorrectedPhase, refDelaySec)));
          legend.push({
            label: "Σ corr °", color: SUM_CORRECTED_COLOR, dash: true,
            visible: true, seriesIdx: sIdx, category: "corrected",
          });
          sIdx++;
        }
      }

      if (showMag) {
        for (let i = 0; i < bands.length; i++) {
          const pb = result.perBandCorrected[i];
          if (!pb) continue;
          const cf = bandColorFamily(bands[i].color);
          uSeries.push({
            label: `${bands[i].name} corr+XO`,
            stroke: cf.corrected, width: 1.5, scale: "mag",
          });
          uData.push(pb.mag);
          legend.push({
            label: `${bands[i].name} corr+XO`, color: cf.corrected, dash: false,
            visible: false, seriesIdx: sIdx, category: "corrected",
          });
          sIdx++;
          // b141.154: the band's phase as it enters Σ corr (polarity + delay),
          // toggled with its magnitude cell (pairing by the « °» suffix).
          if (showPhase && result.correctedCoherent) {
            uSeries.push({ label: `${bands[i].name} corr+XO °`, stroke: cf.correctedPhase, width: 1, dash: [4, 4], scale: "phase" });
            uData.push(maskStopbandPhase(pb.mag, wrapPhase(phaseEnteringSum(freq, pb.phase, !!bands[i].inverted, (bands[i].alignmentDelay ?? 0) - refDelaySec))));
            legend.push({ label: `${bands[i].name} corr+XO °`, color: cf.correctedPhase, dash: true, visible: false, seriesIdx: sIdx, category: "corrected" });
            sIdx++;
          }
        }

        // b141.78: «FIR» = each band's corrected + what its exported FIR does
        // beyond the model; Σ FIR is their coherent sum with the same delays
        // and polarity as Σ corr — the sum the convolver will really play.
        const firResults = await Promise.all(firPromises);
        if (gen !== renderGen) return;
        const firParts = bands.map((b, i) => {
          const pb = result.perBandCorrected[i];
          const fr = firResults[i];
          if (!pb || !fr?.fir || fr.fir.devMag.length === 0) return null;
          const dm = interpOnGrid(fr.freq, fr.fir.devMag, freq, { logSpace: true, outside: "clamp" }) as number[];
          const dp = interpPhaseOnGrid(fr.freq, fr.fir.devPhase, freq, { logSpace: true, outside: "clamp" }) as number[];
          return {
            mag: pb.mag.map((v, k) => v + dm[k]),
            phase: pb.phase.map((v, k) => v + (dp[k] ?? 0)),
            sign: (b.inverted ? -1 : 1) as 1 | -1,
            delay: b.alignmentDelay ?? 0,
          };
        });
        for (let i = 0; i < bands.length; i++) {
          const fp = firParts[i];
          if (!fp) continue;
          const cf = bandColorFamily(bands[i].color);
          uSeries.push({ label: `${bands[i].name} FIR`, stroke: cf.corrected, width: 1.5, dash: [2, 3], scale: "mag" });
          uData.push(fp.mag);
          legend.push({ label: `${bands[i].name} FIR`, color: cf.corrected, dash: true, visible: false, seriesIdx: sIdx, category: "corrfir" });
          sIdx++;
          if (showPhase && result.correctedCoherent) {
            uSeries.push({ label: `${bands[i].name} FIR °`, stroke: cf.correctedPhase, width: 1, dash: [2, 3], scale: "phase" });
            uData.push(maskStopbandPhase(fp.mag, wrapPhase(phaseEnteringSum(freq, fp.phase, fp.sign < 0, fp.delay - refDelaySec))));
            legend.push({ label: `${bands[i].name} FIR °`, color: cf.correctedPhase, dash: true, visible: false, seriesIdx: sIdx, category: "corrfir" });
            sIdx++;
          }
        }
        const firSum = result.correctedCoherent ? coherentSum(freq, firParts) : null;
        if (firSum) {
          uSeries.push({ label: "Σ corr FIR", stroke: SUM_CORRECTED_COLOR, width: 2, dash: [2, 3], scale: "mag" });
          uData.push(firSum.mag);
          legend.push({ label: "Σ corr FIR", color: SUM_CORRECTED_COLOR, dash: true, visible: true, seriesIdx: sIdx, category: "corrfir" });
          sIdx++;
          if (showPhase) {
            uSeries.push({ label: "Σ corr FIR °", stroke: SUM_CORRECTED_COLOR, width: 1, dash: [2, 3], scale: "phase" });
            uData.push(wrapPhase(shiftPhaseByRefDelay(freq, firSum.phase, refDelaySec)));
            legend.push({ label: "Σ corr FIR °", color: SUM_CORRECTED_COLOR, dash: true, visible: false, seriesIdx: sIdx, category: "corrfir" });
            sIdx++;
          }
        }
      }

      if (legend.some(e=>e.category==="corrfir"&&e.label==="Σ corr FIR")) {
        for(const e of legend){
          e.visible=e.category==="corrfir"&&!e.label.endsWith("°");
          if(e.visible){const sr=uSeries[e.seriesIdx];sr.dash=[];sr.width=e.label.startsWith("Σ")?2.4:1.4;}
        }
      }
      // b142: per-band protective (subsonic) and nested crossover overlay curves
      // on Σ SPL, toggled live via checkboxes in .cursor-readout.
      const showSubOverlay = untrack(sumShowSubsonic);
      const showNestOverlay = untrack(sumShowNested);
      for (let i = 0; i < bands.length; i++) {
        const b = bands[i];
        if (!b.targetEnabled) continue;
        const refLvl = b.target.reference_level_db ?? 0;
        if (hasActiveSubsonicProtect(b.target.high_pass)) {
          const subHz = b.target.high_pass!.freq_hz / 8;
          const subMag = subsonicMagDb(freq, subHz).map((v) => v + refLvl);
          uSeries.push({
            label: `${b.name} sub ${Math.round(subHz)} Hz`,
            stroke: b.color,
            width: 1.75,
            dash: [2, 3],
            scale: "mag",
            show: showSubOverlay,
            _sumOverlay: "subsonic",
          } as uPlot.Series);
          uData.push(subMag);
          sIdx++;
        }
        const nestedOv = bandNestedOverlayMagDb(freq, b.target.high_pass, b.target.low_pass, refLvl);
        if (nestedOv) {
          uSeries.push({
            label: `${b.name} nested (${nestedOv.summary})`,
            stroke: b.color,
            width: 1.75,
            dash: [7, 3, 2, 3],
            scale: "mag",
            show: showNestOverlay,
            _sumOverlay: "nested",
          } as uPlot.Series);
          uData.push(nestedOv.mag);
          sIdx++;
        }
      }

      // b140.3.1.6: collect crossover points so handles render and mouse
      // handlers (drag / dbl-click) work in New SUM, parity with Legacy.
      const crossovers = getCrossovers().filter(x=>!pair||x.bandId===pair.a.id);
      if (result.sumTargetMag) {
        for (const xo of crossovers) {
          let bestIdx = 0;
          let bestDist = Infinity;
          const logXo = Math.log10(xo.freq);
          for (let j = 0; j < freq.length; j++) {
            const d = Math.abs(Math.log10(freq[j]) - logXo);
            if (d < bestDist) { bestDist = d; bestIdx = j; }
          }
          const v = result.sumTargetMag[bestIdx];
          if (isFinite(v)) xo.dbLevel = v;
        }
      }

      if (gen !== renderGen) return;
      requestAnimationFrame(() => {
        if (gen !== renderGen) return;
        renderChart({
          freq,
          uSeries,
          uData,
          hasMeasurements: false,
          legend,
          crossovers,
        });
      });
    } catch (e) {
      console.error("SUM (New) render failed:", e);
    }
  }

  // ----------------------------------------------------------------
  // Crossover mouse handlers (SUM mode only)
  // ----------------------------------------------------------------
  function xoHitTest(clientX: number, _clientY: number): number | null {
    if (!chart || currentCrossovers.length === 0) return null;
    // Use chart.over for coordinate mapping (it receives the mouse events)
    const overEl = chart.over ?? containerRef;
    const rect = overEl?.getBoundingClientRect();
    if (!rect) return null;
    const mx = clientX - rect.left;

    const HIT_RADIUS_X = 16; // CSS pixels — click anywhere on the vertical line
    for (let i = 0; i < currentCrossovers.length; i++) {
      const xo = currentCrossovers[i];
      const drg = draggingXo();
      const f = (drg === i && dragFreq() != null) ? dragFreq()! : xo.freq;
      const xPos = chart.valToPos(f, "x", false); // CSS pixels
      if (Math.abs(mx - xPos) < HIT_RADIUS_X) return i;
    }
    return null;
  }

  function handleXoMouseMove(e: MouseEvent) {
    if (!isSum() || draggingXo() != null) return;
    const hit = xoHitTest(e.clientX, e.clientY);
    const prev = hoveredXo();
    setHoveredXo(hit);
    if (chart?.over) {
      chart.over.style.cursor = hit != null ? "ew-resize" : "";
    }
    // Redraw to show hover state change
    if (hit !== prev && chart) chart.redraw(false, false);
  }

  function handleXoMouseDown(e: MouseEvent) {
    if (!isSum() || e.button !== 0) return;
    const hit = xoHitTest(e.clientX, e.clientY);
    if (hit == null) return;

    e.preventDefault();
    e.stopPropagation();
    setDraggingXo(hit);
    setDragFreq(currentCrossovers[hit].freq);

    const onMove = (ev: MouseEvent) => {
      if (!chart || draggingXo() == null) return;
      const overEl = chart.over ?? containerRef;
      const rect = overEl?.getBoundingClientRect();
      if (!rect) return;
      const mx = ev.clientX - rect.left;
      let newFreq = chart.posToVal(mx, "x");
      if (!isFinite(newFreq) || newFreq < 20) newFreq = 20;
      if (newFreq > F_MAX_WORK) newFreq = F_MAX_WORK;

      // Clamp between adjacent crossovers
      const allEdges=getCrossovers();
      const xi=allEdges.findIndex(x=>x.bandId===currentCrossovers[draggingXo()!]?.bandId);
      if(xi<0)return;
      const MIN_GAP = 1.1; // minimum ratio between adjacent crossovers
      if (xi > 0) {
        const prevFreq = allEdges[xi - 1].freq;
        if (newFreq < prevFreq * MIN_GAP) newFreq = prevFreq * MIN_GAP;
      }
      if (xi < allEdges.length - 1) {
        const nextFreq = allEdges[xi + 1].freq;
        if (newFreq > nextFreq / MIN_GAP) newFreq = nextFreq / MIN_GAP;
      }

      newFreq = Math.round(newFreq);
      setDragFreq(newFreq);
      // Only redraw marker overlay — no store update, no IPC
      if (chart) chart.redraw(false, false);
    };

    const onUp = (_ev: MouseEvent) => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);

      const xi = draggingXo();
      const finalFreq = dragFreq();
      setDraggingXo(null);
      setDragFreq(null);

      // Apply final frequency to store (triggers full re-render once)
      if (xi != null && finalFreq != null) {
        const xo = currentCrossovers[xi];
        // b141.147: the section as the store holds it, with a new frequency.
        // Rebuilt from six fields, a dragged «1 − H» low-pass lost its flag
        // and became the plain mirror of its neighbour.
        const lp = xo ? cloneFilterConfig(appState.bands.find((b) => b.id === xo.bandId)?.target.low_pass) : null;
        if(xo&&lp&&finalFreq===lp.freq_hz) { setEdge(xo.bandId); setMatrix(false); }
        else if (xo && lp) setBandLowPass(xo.bandId, { ...lp, freq_hz: finalFreq });
      }
      if (chart?.over) chart.over.style.cursor = "";
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  function handleXoDblClick(e: MouseEvent) {
    if (!isSum()) return;
    const hit = xoHitTest(e.clientX, e.clientY);
    if (hit == null) return;

    e.preventDefault();
    e.stopPropagation();

    // b141.147: the crossover is edited in its card under the plot (the
    // separate window is gone) — a double-click puts the caret in the card's
    // frequency field.
    const xo = currentCrossovers[hit];
    setMatrix(false);setEdge(xo.bandId);
    const card = document.querySelector<HTMLElement>(".studio-xo");
    const field = card?.querySelector<HTMLInputElement>("input.num-field");
    card?.scrollIntoView({ block: "nearest", inline: "nearest" });
    field?.focus();
    field?.select();
  }

  // Double-click on band SPL chart → add PEQ band at cursor frequency
  function handlePeqDblClick(e: MouseEvent) {
    if (plotTab() !== "freq" || isSum()) return;
    const bd = activeBand();
    if (!bd || !chart) return;

    const overEl = chart.over ?? containerRef;
    const rect = overEl?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    let freq = chart.posToVal(mx, "x");
    if (!isFinite(freq) || freq < 20) freq = 20;
    if (freq > F_MAX_WORK) freq = F_MAX_WORK;

    addPeqBand(bd.id, { freq_hz: Math.round(freq), gain_db: 0, q: 4.32, enabled: true, filter_type: "Peaking" });
    selectSection("peq");setSelectedPeqIdx(0); // new band is added at index 0
  }

  // ----------------------------------------------------------------
  // PEQ drag interaction: click to select, drag to move freq/gain
  // ----------------------------------------------------------------
  let peqDragIdx = -1; // index of PEQ band being dragged
  let peqDragBandId = "";
  let peqDragActive = false;
  let peqDragMoved = false; // true if mouse actually moved during drag
  let peqDragStartX = 0; // b141.4: mousedown position for the drag dead-zone
  let peqDragStartY = 0;
  // b141.104 (audit 4.6): the filter and the cursor (in data units) at
  // mousedown. The drag moves the filter by the cursor's travel from there,
  // so grabbing a few px off the handle no longer makes it jump, and a
  // shelf (handle at half its gain) keeps its gain.
  let peqDragStart: { freq: number; gain: number; type: PeqBand["filter_type"]; curFreq: number; curDb: number } | null = null;
  let peqDragTimeout: ReturnType<typeof setTimeout> | null = null;

  // b141.4: shared PEQ-dot hit-test (closest enabled dot within radius, or -1).
  // Used by both mousedown (drag) and hover (grab cursor) — single source.
  function peqHitTest(mx: number, my: number): number {
    const bd = activeBand();
    if (!chart || !bd?.peqBands?.length) return -1;
    const peqSeries = chart.series.findIndex((s) => s.label === "PEQ dB");
    if (peqSeries < 0) return -1;
    const hitRadius = 12; // px
    let bestDist = Infinity;
    let bestIdx = -1;
    for (let i = 0; i < bd.peqBands.length; i++) {
      const pb = bd.peqBands[i];
      if (!pb.enabled) continue;
      const cx = chart.valToPos(pb.freq_hz, "x");
      // b141.104 (audit 4.6): the handle, as drawn — the filter's own level.
      const cy = chart.valToPos(peqHandleDb(pb) + peqFileShiftDb, "mag");
      const dist = Math.hypot(mx - cx, my - cy);
      if (dist < hitRadius && dist < bestDist) { bestDist = dist; bestIdx = i; }
    }
    return bestIdx;
  }

  // Hover: show a grab cursor over draggable PEQ dots (discoverability).
  function handlePeqHover(e: MouseEvent) {
    if (peqDragActive || isSum() || !chart?.over) return;
    const rect = chart.over.getBoundingClientRect();
    const hit = peqHitTest(e.clientX - rect.left, e.clientY - rect.top);
    chart.over.style.cursor = hit >= 0 ? "grab" : "";
  }

  function handlePeqMouseDown(e: MouseEvent) {
    if (isSum() || !chart) return;
    const bd = activeBand();
    if (!bd?.peqBands?.length) return;

    const overEl = chart.over ?? containerRef;
    const rect = overEl?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    const bestIdx = peqHitTest(mx, my);

    if (bestIdx >= 0) {
      e.preventDefault();
      e.stopImmediatePropagation();
      peqDragIdx = bestIdx;
      peqDragBandId = bd.id;
      peqDragActive = true;
      peqDragMoved = false;
      peqDragStartX = mx;
      peqDragStartY = my;
      const pb = bd.peqBands[bestIdx];
      peqDragStart = {
        freq: pb.freq_hz, gain: pb.gain_db, type: pb.filter_type,
        curFreq: chart.posToVal(mx, "x"), curDb: chart.posToVal(my, "mag"),
      };
      selectSection("peq");setSelectedPeqIdx(bestIdx);
      window.addEventListener("mousemove", handlePeqDragMove);
      window.addEventListener("mouseup", handlePeqDragUp);
    }
  }

  function handlePeqDragMove(e: MouseEvent) {
    if (!peqDragActive || !chart || peqDragIdx < 0) return;
    const overEl = chart.over ?? containerRef;
    const rect = overEl?.getBoundingClientRect();
    if (!rect) return;

    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    // b141.4: dead-zone — ignore sub-3px movement so a slightly-shaky click
    // doesn't commit a freq/gain change. Drag begins only past the threshold.
    if (!peqDragMoved) {
      if (Math.hypot(mx - peqDragStartX, my - peqDragStartY) < 3) return;
      peqDragMoved = true; beginInteraction("PEQ drag"); setPeqDragging(true);
      if (chart.over) chart.over.style.cursor = "grabbing";
    }

    const st = peqDragStart;
    if (!st) return;
    const curFreq = chart.posToVal(mx, "x");
    const curDb = chart.posToVal(my, "mag");
    if (!isFinite(curFreq) || !isFinite(curDb) || !(st.curFreq > 0) || !isFinite(st.curDb)) return;
    // Frequency follows the cursor's travel on the log axis.
    let freq = st.freq * (curFreq / st.curFreq);
    freq = Math.max(F_MIN_WORK, Math.min(F_MAX_WORK, freq));
    // Gain: the handle (the filter's own level on the 0 dB PEQ baseline)
    // follows the cursor's vertical travel.
    const gain = peqGainAfterDrag(st.gain, curDb - st.curDb, st.type);

    updatePeqBand(peqDragBandId, peqDragIdx, {
      freq_hz: Math.round(freq),
      gain_db: Math.round(gain * 10) / 10,
    });
  }

  function handlePeqDragUp() {
    window.removeEventListener("mousemove", handlePeqDragMove);
    window.removeEventListener("mouseup", handlePeqDragUp);
    if (peqDragMoved && peqDragActive && peqDragIdx >= 0) {
      // Save scales before commit triggers rebuild
      if (chart) {
        const ms = chart.scales["mag"];
        const xs = chart.scales["x"];
        if (ms?.min != null && ms?.max != null) { persistedMagMin = ms.min; persistedMagMax = ms.max; }
        if (xs?.min != null && xs?.max != null) { persistedXMin = xs.min; persistedXMax = xs.max; }
      }
      const newIdx = commitPeqBand(peqDragBandId, peqDragIdx);
      setSelectedPeqIdx(newIdx);
    }
    if (peqDragMoved) {
      // Commit history synchronously so a quick re-drag can capture fresh
      // pre-state. peqDragging stays true for 150ms to keep PEQ rebuild quiet.
      commitInteraction();
      if (peqDragTimeout) clearTimeout(peqDragTimeout);
      peqDragTimeout = setTimeout(() => setPeqDragging(false), 150);
    }
    // Click without move — no commit, no rebuild, just selection (already set in mousedown)
    peqDragActive = false;
    peqDragIdx = -1;
    peqDragMoved = false;
    peqDragStart = null;
    if (chart?.over) chart.over.style.cursor = "grab"; // still over the dot post-release

  }

  // Scroll wheel on chart → change Q of selected PEQ band
  let peqWheelTimeout: ReturnType<typeof setTimeout> | null = null;
  // b141.43: trackpad deltas accumulate into steps (lib/wheel-step.ts) —
  // one event used to be one 15 % Q step, so a trackpad swipe ran away.
  const peqWheelAcc = newWheelAccumulator();
  function handlePeqWheel(e: WheelEvent) {
    if (isSum() || !chart) return;
    const bd = activeBand();
    const selIdx = selectedPeqIdx();
    if (!bd?.peqBands?.length || selIdx == null || selIdx < 0 || selIdx >= bd.peqBands.length) return;
    const pb = bd.peqBands[selIdx];
    if (!pb.enabled) return;

    // First scroll: check proximity to selected dot. During active scroll: skip check.
    if (!peqDragging()) {
      const overEl = chart.over ?? containerRef;
      const rect = overEl?.getBoundingClientRect();
      if (!rect) return;
      const mx = e.clientX - rect.left;
      const cx = chart.valToPos(pb.freq_hz, "x");
      // Only check X proximity (within 50px horizontal)
      if (Math.abs(mx - cx) > 50) return;
    }

    e.preventDefault();
    e.stopPropagation();
    const legacy = (e as WheelEvent & { wheelDeltaY?: number }).wheelDeltaY;
    const steps = wheelSteps({ deltaY: e.deltaY, deltaMode: e.deltaMode, wheelDeltaY: legacy }, peqWheelAcc, performance.now());
    if (steps !== 0) {
      const factor = steps > 0 ? Math.pow(1.15, steps) : Math.pow(0.85, -steps);
      const newQ = Math.max(0.1, Math.min(30, pb.q * factor));
      if (!peqDragging()) { beginInteraction("PEQ wheel"); setPeqDragging(true); }
      updatePeqBand(bd.id, selIdx!, { q: Math.round(newQ * 100) / 100 });
      peqFastUpdate(bd);
    }
    if (!peqDragging()) return;
    if (peqWheelTimeout) clearTimeout(peqWheelTimeout);
    peqWheelTimeout = setTimeout(() => { setPeqDragging(false); commitInteraction(); }, 400);
  }

  onCleanup(() => {
    window.removeEventListener("mousemove", handleZoomBoxMove);
    window.removeEventListener("mouseup", handleZoomBoxUp);
    window.removeEventListener("mousemove", handlePeqDragMove);
    window.removeEventListener("mouseup", handlePeqDragUp);
    try { if (chart) chart.destroy(); } catch (_) {}
    chart = undefined;
    chartBandId = null;
  });

  // b141.11: Export-вкладка скрыта в режиме «Сумма» — если SUM включили,
  // находясь на ней, возвращаемся на SPL.
  createEffect(() => {
    if (isSum() && plotTab() === "export") setPlotTab("freq");
  });

  return (
    <div class="plot-wrapper" classList={{"studio-axis":axisTools()}}>
      <div class="plot-tabs-strip">
        <button class={`plot-tab ${plotTab() === "freq" ? "active" : ""}`} onClick={() => setPlotTab("freq")} title={L("АЧХ + фаза (магнитуда и фаза по частоте)", "Magnitude + phase vs frequency")}>{L("АЧХ", "SPL")}</button>
        <button class={`plot-tab ${plotTab() === "ir" ? "active" : ""}`} onClick={() => setPlotTab("ir")} title={L("Импульсная и переходная характеристика", "Impulse and step response")}>{L("Импульс", "IR/Step")}</button>
        <button class={`plot-tab ${plotTab() === "gd" ? "active" : ""}`} onClick={() => setPlotTab("gd")} title={L("Групповая задержка (мс)", "Group delay (ms)")}>{L("ГВЗ", "GD")}</button>
        {/* b141.11: экспорт по-полосный — в режиме «Сумма» вкладка скрыта */}
        <Show when={!isSum()}>
          <button class={`plot-tab ${plotTab() === "export" ? "active" : ""}`} onClick={() => setPlotTab("export")} title={L("Предпросмотр модели и FIR", "Model and FIR preview")}>{L("Модель / FIR", "Model / FIR")}</button>
        </Show>
        <Show when={isSum()&&plotTab()==="freq"}>
          <span class="studio-desc">{junction()?L("Σ пары","Pair sum"):L("Σ · нормировка полос","Σ · normalized")}</span>
        </Show>
        <Show when={isSum()&&!matrix()&&plotTab()==="freq"}>
          <For each={sumLayers}>{s=>
            <Show when={legendEntries.some(s.pick)}>
              <button class="studio-mode" aria-pressed={legendEntries.filter(s.pick).every(e=>e.visible)}
                onClick={()=>toggleEntries(s.pick)}>{s.name()}</button>
            </Show>
          }</For>
        </Show>
        <span class="studio-grow"/>
        <Show when={isSum()}>
          <button class="studio-mode" aria-pressed={matrix()} onClick={()=>{setMatrix(!matrix());setEdge(null)}}>{matrix()?L("Обзор","Overview"):L("Матрица","Matrix")}</button>
        </Show>
        <button class="studio-mode" aria-pressed={axisTools()} onClick={()=>setAxisTools(!axisTools())}>{L("Масштаб","Zoom")}</button>
        <button class="studio-mode" onClick={fitData} title={L("Вписать данные","Fit data")}>⤢</button>
      </div>
      <div class="cursor-readout">
        <div class="readout-curves-area" classList={{"studio-empty":cursorValues().length===0}}>
          <span class="readout-item">
            <span class="readout-label">{plotTab() === "ir" ? L("Время:", "Time:") : L("Частота:", "Freq:")}</span>
            <span class="readout-value">{cursorFreq()}</span>
          </span>
          {/* Per-curve values at cursor — colored by curve (stable DOM via <Index>) */}
          <Index each={cursorValues().slice(0, 12)}>
            {(cv) => (
              <span class="readout-item readout-curve-val">
                <span class="readout-curve-dot" style={{ background: cv().color }} />
                <span class="readout-value" style={{ color: cv().color }}>{cv().value}</span>
              </span>
            )}
          </Index>
          <Show when={cursorValues().length > 12}>
            <span class="readout-item readout-curve-val" title={L("Показаны первые 12 кривых", "First 12 curves shown")}>
              <span class="readout-value">+{cursorValues().length - 12}</span>
            </span>
          </Show>
          <Show when={cursorValues().length === 0 && (plotTab() === "freq" || plotTab() === "export")}>
            <span class="readout-item">
              <span class="readout-label">{L("АЧХ:", "SPL:")}</span>
              <span class="readout-value">{cursorSPL()}</span>
            </span>
            <span class="readout-item">
              <span class="readout-label">{L("Фаза:", "Phase:")}</span>
              <span class="readout-value">{cursorPhase()}</span>
            </span>
          </Show>
        </div>

        {/* Σ SPL+Phase display reference time t₀ + protective/nested filter curve checkboxes (b142) */}
        <Show when={isSum() && plotTab() === "freq"}>
          {(() => {
            const shownMs = () => (sumPhaseAutoRef() ? sumAutoRefDelayMs() : sumPhaseManualRefMs());
            const refTip = () => L(
              "Опорное время фазы на графике Σ (мс). В режиме «Авто» вычитает задержку прихода ВЧ, чтобы фаза не скручивалась на высоких частотах. Задержки полос и экспорт WAV не меняются.",
              "Phase reference time t₀ on the Σ plot (ms). In “Auto” mode it removes the HF arrival delay so phase does not wrap rapidly across high frequencies. Band delays and WAV exports are unchanged.",
            );
            const subBands = () => appState.bands.filter((b) => b.targetEnabled && hasActiveSubsonicProtect(b.target.high_pass));
            const nestBands = () => appState.bands.filter((b) =>
              b.targetEnabled && (
                (b.target.high_pass?.linear_phase && (b.target.high_pass.nested?.length ?? 0) > 0)
                || (b.target.low_pass?.linear_phase && (b.target.low_pass.nested?.length ?? 0) > 0)
              ),
            );
            const subTip = () => subBands().length > 0
              ? L(
                  `Показать на графике Σ кривые защитных инфразвуковых фильтров (Butterworth 48 дБ/окт): ${subBands().map((b) => `${b.name} (${Math.round(b.target.high_pass!.freq_hz / 8)} Гц)`).join(", ")}. Включение/отключение самой защиты — чекбокс «Защита» в карточках разделов Gaussian ниже.`,
                  `Show subsonic protective filter curves (Butterworth 48 dB/oct) on the Σ plot: ${subBands().map((b) => `${b.name} (${Math.round(b.target.high_pass!.freq_hz / 8)} Hz)`).join(", ")}. Enable/disable protection via the “Sub” checkbox in Gaussian crossover cards below.`,
                )
              : L(
                  "Нет активных защитных фильтров. Защита доступна для разделов и ФВЧ типа Gaussian с частотой выше 40 Гц (чекбокс «Защита» в карточках разделов ниже).",
                  "No active protective filters. Subsonic protection is available on Gaussian HP/crossovers above 40 Hz (“Sub” checkbox in crossover cards below).",
                );
            const nestTip = () => nestBands().length > 0
              ? L(
                  `Показать на графике Σ кривые дополнительных вложенных секций полос: ${nestBands().map((b) => b.name).join(", ")}. Включение/отключение режима — чекбокс «Вложенные» слева в таблице Σ ниже.`,
                  `Show nested crossover filter curves on the Σ plot: ${nestBands().map((b) => b.name).join(", ")}. Toggle the mode via the “Nested” checkbox in the Σ strip header below.`,
                )
              : L(
                  "Нет активных вложенных секций. Включите чекбокс «Вложенные» слева в таблице Σ ниже (нужна цепочка минимум из двух связанных линейно-фазовых разделов Linkwitz-Riley или Gaussian).",
                  "No active nested sections. Enable “Nested” in the Σ strip header below (requires ≥ 2 linked Lin-φ Linkwitz-Riley or Gaussian crossovers).",
                );
            return (
              <>
                <div class="sum-overlay-toggles" hidden={!matrix()}>
                  <span class="readout-sep" />
                  <span
                    class="fb-checkbox"
                    style={{ opacity: subBands().length > 0 ? 1 : 0.45, cursor: subBands().length > 0 ? "pointer" : "default" }}
                    title={subTip()}
                    role="checkbox"
                    tabIndex={0}
                    aria-checked={sumShowSubsonic() && subBands().length > 0}
                    aria-disabled={subBands().length === 0}
                    aria-label={L("Показать защитные фильтры на графике Σ", "Show protective filters on Σ plot")}
                    onKeyDown={(e) => { if ((e.key === " " || e.key === "Enter") && subBands().length > 0) { e.preventDefault(); toggleSumOverlay("subsonic"); } }}
                    onClick={() => { if (subBands().length > 0) toggleSumOverlay("subsonic"); }}
                  >
                    <span class={`fb-check-box ${sumShowSubsonic() && subBands().length > 0 ? "checked" : ""}`} />
                    <span class="fb-check-label">
                      {L("Защитные", "Subsonic")}{subBands().length > 0 ? ` (${subBands().length})` : ""}
                    </span>
                  </span>
                  <span
                    class="fb-checkbox"
                    style={{ opacity: nestBands().length > 0 ? 1 : 0.45, cursor: nestBands().length > 0 ? "pointer" : "default" }}
                    title={nestTip()}
                    role="checkbox"
                    tabIndex={0}
                    aria-checked={sumShowNested() && nestBands().length > 0}
                    aria-disabled={nestBands().length === 0}
                    aria-label={L("Показать вложенные фильтры на графике Σ", "Show nested filters on Σ plot")}
                    onKeyDown={(e) => { if ((e.key === " " || e.key === "Enter") && nestBands().length > 0) { e.preventDefault(); toggleSumOverlay("nested"); } }}
                    onClick={() => { if (nestBands().length > 0) toggleSumOverlay("nested"); }}
                  >
                    <span class={`fb-check-box ${sumShowNested() && nestBands().length > 0 ? "checked" : ""}`} />
                    <span class="fb-check-label">
                      {L("Показать вложенные", "Show nested")}{nestBands().length > 0 ? ` (${nestBands().length})` : ""}
                    </span>
                  </span>
                </div>
                <div class="sum-phase-ref" hidden={!matrix()&&!legendEntries.some(e=>isPhaseEntry(e)&&e.visible)} title={refTip()}>
                  <span class="readout-sep" />
                  <span class="readout-label">{L("Опора графика t₀", "Plot t₀")}</span>
                  <button
                    type="button"
                    class={`tb-btn tb-btn-xs ${sumPhaseAutoRef() ? "active" : ""}`}
                    aria-pressed={sumPhaseAutoRef()}
                    onClick={() => {
                      if (sumPhaseAutoRef()) {
                        setSumPhaseManualRefMs(0);
                        setSumPhaseAutoRef(false);
                      } else {
                        setSumPhaseAutoRef(true);
                      }
                    }}
                  >{L("Авто", "Auto")}</button>
                  <input
                    type="number"
                    class="delay-input sum-phase-ref-input"
                    step={0.001}
                    aria-label={L("Опорное время фазы на графике Σ, мс", "Σ plot phase reference time, ms")}
                    value={shownMs().toFixed(3)}
                    onChange={(e) => {
                      const v = parseFloat(e.currentTarget.value);
                      if (Number.isFinite(v)) {
                        const clamped = Math.max(-100, Math.min(100, Math.round(v * 1000) / 1000));
                        setSumPhaseManualRefMs(clamped);
                        setSumPhaseAutoRef(false);
                        e.currentTarget.value = clamped.toFixed(3);
                      } else {
                        e.currentTarget.value = shownMs().toFixed(3);
                      }
                    }}
                    ref={(el) => {
                      let draft: number | null = null;
                      attachFieldWheel(el, {
                        onSteps: (steps, coarse) => {
                          const base = draft ?? shownMs();
                          draft = Math.max(-100, Math.min(100, Math.round((base + steps * 0.001 * (coarse ? 10 : 1)) * 1000) / 1000));
                          el.value = draft.toFixed(3);
                          setSumPhaseManualRefMs(draft);
                          setSumPhaseAutoRef(false);
                        },
                        onEnd: () => { draft = null; },
                      });
                    }}
                  />
                  <span class="readout-label">{L("мс", "ms")}</span>
                </div>
              </>
            );
          })()}
        </Show>

        {/* SPL smoothing — only on band SPL tab where smoothing actually applies */}
        <Show when={!isSum() && activeBand() && plotTab() === "freq"}>
          {(() => {
            const b = () => activeBand()!;
            const s = () => b().settings;
            return (
              <>
                <span class="readout-sep" />
                <span class="readout-label">{L("Сглаж.", "Smooth")}</span>
                <select
                  class="tb-select tb-select-xs"
                  value={s()?.smoothing ?? "off"}
                  onChange={(e) => setBandSmoothing(b().id, e.currentTarget.value as SmoothingMode)}
                  title={L("Сглаживание АЧХ на вкладке SPL", "SPL display smoothing")}
                >
                  <option value="off">{L("Выкл", "Off")}</option>
                  <option value="1/3">1/3</option>
                  <option value="1/6">1/6</option>
                  <option value="1/12">1/12</option>
                  <option value="1/24">1/24</option>
                  <option value="var">{L("Перем.", "Var")}</option>
                </select>
              </>
            );
          })()}
        </Show>

        {/* IR/Step dB/Lin + Σ view toggles */}
        <Show when={plotTab() === "ir"}>
          <span class="readout-sep" />
          <button class={`tb-btn tb-btn-xs ${irDbMode() ? "active" : ""}`} onClick={() => {
            // b141.104 (audit 4.16): the Y scale belongs to the mode (% vs dB) —
            // refit for the new one; the zoom history is in the old unit.
            setIrDbMode(!irDbMode()); zoomStacks["ir"] = []; irToggleRedrawAutoY();
          }}>{irDbMode() ? L("дБ", "dB") : L("Лин", "Lin")}</button>
          <Show when={isSum()}>
            <button
              class={`tb-btn tb-btn-xs ${legendEntries.some(e => e.label.endsWith(" IR") && e.visible) ? "active" : ""}`}
              title={L("Показать/скрыть импульсные характеристики", "Show/hide impulse responses")}
              onClick={() => toggleAllIrOrStep("IR")}
            >IR</button>
            <button
              class={`tb-btn tb-btn-xs ${legendEntries.some(e => e.label.endsWith(" Step") && e.visible) ? "active" : ""}`}
              title={L("Показать/скрыть переходные характеристики", "Show/hide step responses")}
              onClick={() => toggleAllIrOrStep("Step")}
            >Step</button>
            {(() => {
              const sumZone = () => preRingZoneMs(appState.bands as BandState[]);
              const zoneTitle = () => sumZone() != null
                ? L(`Зона предзвона: ${sumZone()!.toFixed(2)} мс — 2 периода нижнего линейно-фазового раздела`,
                    `Pre-ring zone: ${sumZone()!.toFixed(2)} ms — 2 periods of the lowest linear-phase crossover`)
                : L("Нет линейно-фазовых разделов — предзвон не ожидается", "No linear-phase crossovers — no pre-ringing expected");
              return (
                <button
                  class={`tb-btn tb-btn-xs ${irShowMasking() && sumZone() != null ? "active" : ""}`}
                  disabled={sumZone() == null}
                  title={zoneTitle()}
                  onClick={() => { setIrShowMasking(!irShowMasking()); irToggleRedraw(); }}
                >{L("Предзвон", "Pre-ring")}</button>
              );
            })()}
          </Show>
        </Show>

        {/* Snapshot SNAP/CLR buttons (band mode only — fixed slot, no sprawling tags) */}
        <Show when={!isSum() && activeBand()}>
          {(() => {
            const hasSnaps = () => {
              const b = activeBand();
              if (!b) return false;
              const tab = plotTab();
              return (tab === "freq" ? freqSnapshots(b.id) : plotSnapshots(b.id, tab)).length > 0;
            };
            return (
              <div class="readout-actions">
                <span class="readout-sep" />
                <button
                  type="button"
                  class="tb-btn tb-btn-xs"
                  onClick={takeSnapshot}
                  title={L("Снимок видимых кривых для сравнения", "Snapshot visible curves for comparison")}
                >{L("Снимок", "Snap")}</button>
                <button
                  type="button"
                  class="tb-btn tb-btn-xs"
                  disabled={!hasSnaps()}
                  onClick={clearSnapshots}
                  title={L("Удалить все снимки на этой вкладке", "Delete all snapshots on this tab")}
                >{L("Сброс", "Clear")}</button>
              </div>
            );
          })()}
        </Show>
      </div>

      <Show when={plotTab() === "export"}>
        {/* Export controls — SR / Taps / Window (always visible on Export tab) */}
        <div class="export-controls-row" style={{
          display: "flex", "align-items": "center", gap: "var(--space-md)",
          padding: "var(--space-xs) var(--space-lg)",
          "border-bottom": "1px solid var(--border)",
          "font-family": "var(--mono)", "font-size": "var(--fs-base)",
        }}>
          <span class="readout-label">{L("Частота", "SR")}</span>
          <select
            class="tb-select tb-select-xs"
            value={exportSampleRate()}
            onChange={(e) => setExportSampleRate(Number(e.currentTarget.value))}
            title={L("Частота дискретизации", "Sample rate")}
          >
            {STANDARD_SAMPLE_RATES.map((sr) => (
              <option value={sr}>{sr >= 1000 ? (sr / 1000) + "k" : sr}</option>
            ))}
          </select>
          <span class="readout-label">{L("Отсчёты", "Taps")}</span>
          <select
            class="tb-select tb-select-xs"
            value={exportTaps()}
            onChange={(e) => setExportTaps(Number(e.currentTarget.value))}
            title={L("Длина FIR-фильтра (отсчётов)", "FIR length (taps)")}
          >
            {STANDARD_TAPS.map((t) => (
              <option value={t}>{t >= 1024 ? (t / 1024) + "K" : t}</option>
            ))}
          </select>
          <span class="readout-label" style={{ opacity: windowIsInert() ? 0.45 : 1 }}>{L("Окно", "Win")}</span>
          <select
            class="tb-select tb-select-xs"
            value={exportWindow()}
            onChange={(e) => setExportWindow(e.currentTarget.value as WindowType)}
            disabled={windowIsInert()}
            style={{ opacity: windowIsInert() ? 0.45 : 1 }}
            title={windowIsInert()
              ? L("Окно не применяется: полоса считается аналитическим каскадом (мин-фаза без subsonic и без гауссов). Импульс получается прогоном дельты через биквады, а конец файла всегда плавно гасится на последних 5 %. Окно влияет на линейной фазе, на гауссах/Бесселе, при subsonic и на измеренных таргетах.",
                "Window not applied: the band is an analytical cascade (min phase, no subsonic, no Gaussian). The impulse is a delta run through biquads, and the file end is always faded over the last 5 %. The window matters on linear phase, Gaussian/Bessel, subsonic and measured targets.")
              : L("Оконная функция. Заметна при коротких Taps и на резких переходах таргета: агрессивное окно укорачивает предзвон, но увеличивает отклонение от таргета.",
                "Window function. Noticeable at short taps and sharp target transitions: an aggressive window shortens pre-ringing but raises the deviation from the target.")}
          >
            <FirWindowOptions />
          </select>
          <Show when={windowIsInert()}>
            <span
              style={{ color: "var(--text-muted)", "font-size": "var(--fs-sm)", "white-space": "nowrap" }}
              title={L("Аналитический каскад строит импульс через биквады и гасит только последние 5 % отсчётов собственным спадом.", "The analytical cascade builds the impulse through biquads and fades only the last 5 % of taps with its own taper.")}
            >
              {L("не применяется", "not applied")}
            </span>
          </Show>
          <button
            type="button"
            class="tb-btn tb-btn-sm"
            onClick={openFirSettings}
            title={L("Открыть все настройки FIR и контроля (WLS, макс. подъём, шумовой порог, пик SPL)", "Open full FIR and monitoring settings (WLS, max boost, noise floor, peak SPL)")}
          >{L("Параметры FIR…", "FIR settings…")}</button>
          <div style={{ "margin-left": "auto", display: "flex", "align-items": "center", gap: "var(--space-sm)" }}>
            <Show when={activeBand()?.inverted}>
              <span
                class="export-inv-badge"
                title={L("Полоса инвертирована (NOR/INV в блоке «Цель»). WAV будет записан в противофазе с суффиксом _INV.", "Band polarity is inverted (NOR/INV in Target). WAV will be written inverted with _INV suffix.")}
              >INV</span>
            </Show>
          </div>
        </div>
      </Show>

      {/* Unified single-row curve visibility bar for single-band mode (always 28px tall — zero layout jump) */}
      <Show when={!isSum()}>
        {/* SPL band curve bar */}
        <Show when={plotTab() === "freq"}>
          {(() => {
            const categories: ("measurement" | "target" | "peq" | "corrected" | "fir" | "corrfir")[] =
              ["measurement", "target", "peq", "corrected", "fir", "corrfir"];
            const catTitleMap = (cat: string) => ({
              measurement: L("Замер", "Meas"),
              target: L("Цель", "Target"),
              peq: "PEQ",
              corrected: L("Коррекция", "Corr"),
              fir: "FIR",
              corrfir: L("Через FIR", "Thru FIR"),
            }[cat] ?? cat);
            const snapNumOf = (lbl: string): string | null => lbl.match(/^Snap (\d+)(?:\b|$)/)?.[1] ?? null;
            const snapGroups = () => {
              const seen = new Set<string>();
              const nums: string[] = [];
              for (const e of legendEntries) {
                if (e.category !== "snapshot") continue;
                const n = snapNumOf(e.label);
                if (n && !seen.has(n)) { seen.add(n); nums.push(n); }
              }
              return nums;
            };
            const present = () => categories.filter(c => legendEntries.some(e => e.category === c));
            const inScale = (phase: boolean) => (e: LegendEntry) =>
              isPhaseEntry(e) === phase && categories.includes(e.category as typeof categories[number]);
            const hasAnyPhase = () => legendEntries.some(inScale(true));
            const anyMagOn = () => legendEntries.some(e => inScale(false)(e) && e.visible);
            const anyPhOn = () => legendEntries.some(e => inScale(true)(e) && e.visible);
            return (
              <div class="band-curve-bar" role="toolbar" aria-label={L("Видимость кривых", "Curve visibility")}>
                <Show when={legendEntries.length > 0}>
                  <button
                    type="button"
                    class={`bcb-master ${anyMagOn() ? "on" : ""}`}
                    onClick={() => toggleEntries(inScale(false))}
                    title={L("Показать/скрыть все кривые АЧХ (дБ)", "Show/hide all magnitude curves (dB)")}
                  >{L("дБ", "dB")}</button>
                  <Show when={hasAnyPhase()}>
                    <button
                      type="button"
                      class={`bcb-master ${anyPhOn() ? "on" : ""}`}
                      onClick={() => toggleEntries(inScale(true))}
                      title={L("Показать/скрыть все кривые фазы (°)", "Show/hide all phase curves (°)")}
                    >°</button>
                  </Show>
                  <span class="bcb-sep" />
                  <For each={present()}>
                  {(cat) => {
                    const magE = () => legendEntries.find(e => e.category === cat && !isPhaseEntry(e));
                    const magOn = () => legendEntries.some(e => e.category === cat && !isPhaseEntry(e) && e.visible);
                    const phE = () => legendEntries.find(e => e.category === cat && isPhaseEntry(e));
                    const phOn = () => legendEntries.some(e => e.category === cat && isPhaseEntry(e) && e.visible);
                    return (
                      <div class="bcb-group">
                        <Show when={magE()} fallback={
                          <button type="button" class="bcb-pill" onClick={() => toggleCategory(cat)}>{catTitleMap(cat)}</button>
                        }>
                          {(e) => (
                            <button
                              type="button"
                              class={`bcb-pill ${magOn() ? "on" : "off"}`}
                              aria-pressed={magOn()}
                              title={`${catTitleMap(cat)} (dB)`}
                              onClick={() => toggleEntries((le) => le.category === cat && !isPhaseEntry(le))}
                            >
                              <span
                                class={`bcb-swatch ${e().dash ? "bcb-swatch-dash" : ""}`}
                                style={{ "background-color": e().dash || !magOn() ? "transparent" : e().color, "border-color": e().color }}
                              />
                              <span>{catTitleMap(cat)}</span>
                            </button>
                          )}
                        </Show>
                        <Show when={phE()}>
                          {(pe) => (
                            <button
                              type="button"
                              class={`bcb-cap ${phOn() ? "on" : "off"}`}
                              aria-pressed={phOn()}
                              title={`${catTitleMap(cat)} (°)`}
                              style={{ "--cap-color": pe().color }}
                              onClick={() => toggleEntries((le) => le.category === cat && isPhaseEntry(le))}
                            >°</button>
                          )}
                        </Show>
                      </div>
                    );
                  }}
                  </For>
                  <Show when={snapGroups().length > 0}>
                    <span class="bcb-sep" />
                    <For each={snapGroups()}>
                      {(num) => {
                        const inGroup = (e: LegendEntry) => e.category === "snapshot" && snapNumOf(e.label) === num;
                        const magEntries = () => legendEntries.filter((e) => inGroup(e) && !isPhaseEntry(e));
                        const phEntries = () => legendEntries.filter((e) => inGroup(e) && isPhaseEntry(e));
                        const magOn = () => magEntries().some((e) => e.visible);
                        const phOn = () => phEntries().some((e) => e.visible);
                        const color = () => (magEntries()[0] ?? phEntries()[0])?.color ?? "#A78BFA";
                        const details = () => {
                          const src = magEntries().length > 0 ? magEntries() : phEntries();
                          const names = src.map((e) => {
                            const raw = isPhaseEntry(e) ? e.label.slice(0, -2) : e.label;
                            return raw.replace(/^Snap \d+\s*/, "") || L("кривая", "curve");
                          });
                          return `${L("Снимок", "Snap")} #${num}: ${names.join(", ")}`;
                        };
                        return (
                          <div class="bcb-group">
                            <Show when={magEntries().length > 0} fallback={
                              <button
                                type="button"
                                class={`bcb-pill ${phOn() ? "on" : "off"}`}
                                aria-pressed={phOn()}
                                title={`${details()} (°)`}
                                onClick={() => toggleEntries((le) => inGroup(le) && isPhaseEntry(le))}
                              >
                                <span class="bcb-swatch bcb-swatch-dash" style={{ "border-color": color() }} />
                                <span>#{num}</span>
                              </button>
                            }>
                              <button
                                type="button"
                                class={`bcb-pill ${magOn() ? "on" : "off"}`}
                                aria-pressed={magOn()}
                                title={`${details()} (dB)`}
                                onClick={() => toggleEntries((le) => inGroup(le) && !isPhaseEntry(le))}
                              >
                                <span class="bcb-swatch bcb-swatch-dash" style={{ "border-color": color() }} />
                                <span>#{num}</span>
                              </button>
                            </Show>
                            <Show when={phEntries().length > 0 && magEntries().length > 0}>
                              <button
                                type="button"
                                class={`bcb-cap ${phOn() ? "on" : "off"}`}
                                aria-pressed={phOn()}
                                title={`${details()} (°)`}
                                style={{ "--cap-color": color() }}
                                onClick={() => toggleEntries((le) => inGroup(le) && isPhaseEntry(le))}
                              >°</button>
                            </Show>
                          </div>
                        );
                      }}
                    </For>
                  </Show>
                </Show>
              </div>
            );
          })()}
        </Show>

        {/* IR/Step band curve bar */}
        <Show when={plotTab() === "ir"}>
          {(() => {
            const categories: ("measurement" | "target" | "corrected")[] = ["measurement", "target", "corrected"];
            const catTitleMap = (cat: string) => ({
              measurement: L("Замер", "Meas"),
              target: L("Цель", "Target"),
              corrected: L("Коррекция", "Corr"),
            }[cat] ?? cat);
            const snapNumOf = (lbl: string): string | null => lbl.match(/^Snap (\d+)(?:\b|$)/)?.[1] ?? null;
            const irSnapGroups = () => {
              const seen = new Set<string>();
              const nums: string[] = [];
              for (const e of legendEntries) {
                if (e.category !== "snapshot") continue;
                const n = snapNumOf(e.label);
                if (n && !seen.has(n)) { seen.add(n); nums.push(n); }
              }
              return nums;
            };
            const anyIrOn = () => legendEntries.some(e => e.label.endsWith(" IR") && e.visible);
            const anyStepOn = () => legendEntries.some(e => e.label.endsWith(" Step") && e.visible);
            const zone = () => {
              const b = activeBand();
              if (!b || !legendEntries.some((e) => e.category === "target" || e.category === "corrected")) return null;
              return preRingZoneMs([b] as BandState[]);
            };
            const zoneTitle = () => zone() != null
              ? L(`Зона предзвона: ${zone()!.toFixed(2)} мс — 2 периода нижнего линейно-фазового раздела`,
                  `Pre-ring zone: ${zone()!.toFixed(2)} ms — 2 periods of the lowest linear-phase crossover`)
              : L("Нет линейно-фазовых разделов — предзвон не ожидается", "No linear-phase crossovers — no pre-ringing expected");
            return (
              <div class="band-curve-bar" role="toolbar" aria-label={L("Видимость кривых", "Curve visibility")}>
                <Show when={legendEntries.length > 0}>
                  <button
                    type="button"
                    class={`bcb-master ${anyIrOn() ? "on" : ""}`}
                    onClick={() => toggleAllIrOrStep("IR")}
                    title={L("Показать/скрыть все импульсные характеристики (IR)", "Show/hide all impulse responses (IR)")}
                  >IR</button>
                  <button
                    type="button"
                    class={`bcb-master ${anyStepOn() ? "on" : ""}`}
                    onClick={() => toggleAllIrOrStep("Step")}
                    title={L("Показать/скрыть все переходные характеристики (Step)", "Show/hide all step responses (Step)")}
                  >Step</button>
                  <span class="bcb-sep" />
                  <For each={categories}>
                  {(cat) => {
                    const irE = () => legendEntries.find(e => e.category === cat && e.label.endsWith(" IR"));
                    const stE = () => legendEntries.find(e => e.category === cat && e.label.endsWith(" Step"));
                    return (
                      <Show when={irE() || stE()}>
                        <div class="bcb-group">
                          <Show when={irE()}>
                            {(e) => (
                              <button
                                class={`bcb-pill ${e().visible ? "on" : "off"}`}
                                aria-pressed={e().visible}
                                title={`${catTitleMap(cat)} · IR`}
                                onClick={() => {
                                  const idx = legendEntries.findIndex(le => le.seriesIdx === e().seriesIdx);
                                  if (idx >= 0) toggleLegendEntry(idx);
                                }}
                              >
                                <span
                                  class={`bcb-swatch ${e().dash ? "bcb-swatch-dash" : ""}`}
                                  style={{ "background-color": e().dash || !e().visible ? "transparent" : e().color, "border-color": e().color }}
                                />
                                <span>{catTitleMap(cat)}</span>
                              </button>
                            )}
                          </Show>
                          <Show when={stE()}>
                            {(se) => (
                              <button
                                class={`bcb-cap ${se().visible ? "on" : "off"}`}
                                aria-pressed={se().visible}
                                title={`${catTitleMap(cat)} · Step`}
                                style={{ "--cap-color": se().color }}
                                onClick={() => {
                                  const idx = legendEntries.findIndex(le => le.seriesIdx === se().seriesIdx);
                                  if (idx >= 0) toggleLegendEntry(idx);
                                }}
                              >Step</button>
                            )}
                          </Show>
                        </div>
                      </Show>
                    );
                  }}
                </For>
                <span class="bcb-sep" />
                <button
                  class={`bcb-pill ${irShowMasking() && zone() != null ? "on" : "off"}`}
                  disabled={zone() == null}
                  aria-pressed={irShowMasking() && zone() != null}
                  title={zoneTitle()}
                  onClick={() => { setIrShowMasking(!irShowMasking()); irToggleRedraw(); }}
                >
                  <span
                    class="bcb-swatch"
                    style={{
                      "background-color": irShowMasking() && zone() != null ? "rgba(34,197,94,0.55)" : "transparent",
                      "border-color": "rgba(34,197,94,0.75)",
                    }}
                  />
                    <span>{L("Предзвон", "Pre-ring")}</span>
                  </button>
                  <Show when={irSnapGroups().length > 0}>
                    <span class="bcb-sep" />
                    <For each={irSnapGroups()}>
                      {(num) => {
                        const inGroup = (e: LegendEntry) => e.category === "snapshot" && snapNumOf(e.label) === num;
                        const irEntries = () => legendEntries.filter((e) => inGroup(e) && e.label.endsWith(" IR"));
                        const stEntries = () => legendEntries.filter((e) => inGroup(e) && e.label.endsWith(" Step"));
                        const irOn = () => irEntries().some((e) => e.visible);
                        const stOn = () => stEntries().some((e) => e.visible);
                        const color = () => (irEntries()[0] ?? stEntries()[0])?.color.slice(0, 7) ?? "#A78BFA";
                        return (
                          <div class="bcb-group">
                            <Show when={irEntries().length > 0} fallback={
                              <button
                                type="button"
                                class={`bcb-pill ${stOn() ? "on" : "off"}`}
                                aria-pressed={stOn()}
                                title={`${L("Снимок", "Snap")} #${num} · Step`}
                                onClick={() => toggleEntries((le) => inGroup(le) && le.label.endsWith(" Step"))}
                              >
                                <span class="bcb-swatch bcb-swatch-dash" style={{ "border-color": color() }} />
                                <span>#{num}</span>
                              </button>
                            }>
                              <button
                                type="button"
                                class={`bcb-pill ${irOn() ? "on" : "off"}`}
                                aria-pressed={irOn()}
                                title={`${L("Снимок", "Snap")} #${num} · IR`}
                                onClick={() => toggleEntries((le) => inGroup(le) && le.label.endsWith(" IR"))}
                              >
                                <span class="bcb-swatch bcb-swatch-dash" style={{ "border-color": color() }} />
                                <span>#{num}</span>
                              </button>
                            </Show>
                            <Show when={stEntries().length > 0 && irEntries().length > 0}>
                              <button
                                type="button"
                                class={`bcb-cap ${stOn() ? "on" : "off"}`}
                                aria-pressed={stOn()}
                                title={`${L("Снимок", "Snap")} #${num} · Step`}
                                style={{ "--cap-color": color() }}
                                onClick={() => toggleEntries((le) => inGroup(le) && le.label.endsWith(" Step"))}
                              >Step</button>
                            </Show>
                          </div>
                        );
                      }}
                    </For>
                  </Show>
                </Show>
              </div>
            );
          })()}
        </Show>

        {/* GD band curve bar */}
        <Show when={plotTab() === "gd"}>
          <div class="band-curve-bar" role="toolbar" aria-label={L("Видимость кривых", "Curve visibility")}>
            <For each={legendEntries}>
              {(e, i) => {
                const lblMap: Record<string, string> = {
                  measurement: L("Замер", "Meas"),
                  target: L("Цель", "Target"),
                  corrected: L("Коррекция", "Corr"),
                };
                const snapNum = () => e.category === "snapshot" ? e.label.match(/^Snap (\d+)/)?.[1] : null;
                const lbl = () => snapNum() ? `#${snapNum()}` : (lblMap[e.category] ?? e.label);
                return (
                  <button
                    type="button"
                    class={`bcb-pill ${e.visible ? "on" : "off"}`}
                    aria-pressed={e.visible}
                    title={`${e.category === "snapshot" ? `${L("Снимок", "Snap")} #${snapNum()}` : lbl()} (ms)`}
                    onClick={() => toggleLegendEntry(i())}
                  >
                    <span
                      class={`bcb-swatch ${e.dash ? "bcb-swatch-dash" : ""}`}
                      style={{ "background-color": e.dash || !e.visible ? "transparent" : e.color, "border-color": e.color }}
                    />
                    <span>{lbl()}</span>
                  </button>
                );
              }}
            </For>
          </div>
        </Show>

        {/* Export band curve bar + fixed-height metrics row */}
        <Show when={plotTab() === "export"}>
          <div class="band-curve-bar" role="toolbar" aria-label={L("Видимость кривых экспорта", "Export curve visibility")}>
            <button
              class={`bcb-master ${showExpModel() || showExpFir() ? "on" : ""}`}
              title={L("Показать/скрыть кривые АЧХ (дБ)", "Show/hide magnitude curves (dB)")}
              onClick={() => {
                const v = !(showExpModel() && showExpFir());
                setShowExpModel(v); setShowExpFir(v); safeToggleSeries(1, v); safeToggleSeries(2, v);
              }}
            >{L("дБ", "dB")}</button>
            <button
              class={`bcb-master ${showExpModelPh() || showExpFirPh() ? "on" : ""}`}
              title={L("Показать/скрыть кривые фазы (°)", "Show/hide phase curves (°)")}
              onClick={() => {
                const v = !(showExpModelPh() && showExpFirPh());
                setShowExpModelPh(v); setShowExpFirPh(v); safeToggleSeries(3, v); safeToggleSeries(4, v);
              }}
            >°</button>
            <span class="bcb-sep" />
            <div class="bcb-group">
              <button
                class={`bcb-pill ${showExpModel() ? "on" : "off"}`}
                aria-pressed={showExpModel()}
                title={L("Модель · АЧХ (дБ)", "Model · SPL (dB)")}
                onClick={() => { const v = !showExpModel(); setShowExpModel(v); safeToggleSeries(1, v); }}
              >
                <span class="bcb-swatch" style={{ "background-color": showExpModel() ? exportColors().model : "transparent", "border-color": exportColors().model }} />
                <span>{L("Модель", "Model")}</span>
              </button>
              <button
                class={`bcb-cap ${showExpModelPh() ? "on" : "off"}`}
                aria-pressed={showExpModelPh()}
                title={L("Модель · фаза (°)", "Model · phase (°)")}
                style={{ "--cap-color": exportColors().modelPhase }}
                onClick={() => { const v = !showExpModelPh(); setShowExpModelPh(v); safeToggleSeries(3, v); }}
              >°</button>
            </div>
            <div class="bcb-group">
              <button
                class={`bcb-pill ${showExpFir() ? "on" : "off"}`}
                aria-pressed={showExpFir()}
                title={L("Реализованный FIR · АЧХ (дБ)", "Realized FIR · SPL (dB)")}
                onClick={() => { const v = !showExpFir(); setShowExpFir(v); safeToggleSeries(2, v); }}
              >
                <span class="bcb-swatch" style={{ "background-color": showExpFir() ? exportColors().fir : "transparent", "border-color": exportColors().fir }} />
                <span>FIR</span>
              </button>
              <button
                class={`bcb-cap ${showExpFirPh() ? "on" : "off"}`}
                aria-pressed={showExpFirPh()}
                title={L("Реализованный FIR · фаза (°)", "Realized FIR · phase (°)")}
                style={{ "--cap-color": exportColors().firPhase }}
                onClick={() => { const v = !showExpFirPh(); setShowExpFirPh(v); safeToggleSeries(4, v); }}
              >°</button>
            </div>
            <Show when={expSnapGroups().length > 0}>
              <span class="bcb-sep" />
              <For each={expSnapGroups()}>
                {(g, gi) => (
                  <div class="bcb-group">
                    <Show when={g.magIdx != null} fallback={
                      <button
                        type="button"
                        class={`bcb-pill ${g.phOn ? "on" : "off"}`}
                        aria-pressed={g.phOn}
                        title={`${L("Снимок", "Snap")} #${g.num}: FIR (°)`}
                        onClick={() => {
                          const v = !g.phOn;
                          expSnapVis.set(`Snap ${g.num}:ph`, v);
                          if (g.phIdx != null) safeToggleSeries(g.phIdx, v);
                          setExpSnapGroups((prev) => prev.map((x, k) => (k === gi() ? { ...x, phOn: v } : x)));
                        }}
                      >
                        <span class="bcb-swatch bcb-swatch-dash" style={{ "border-color": g.color }} />
                        <span>#{g.num}</span>
                      </button>
                    }>
                      <button
                        type="button"
                        class={`bcb-pill ${g.magOn ? "on" : "off"}`}
                        aria-pressed={g.magOn}
                        title={`${L("Снимок", "Snap")} #${g.num}: FIR (dB)`}
                        onClick={() => {
                          const v = !g.magOn;
                          expSnapVis.set(`Snap ${g.num}:mag`, v);
                          if (g.magIdx != null) safeToggleSeries(g.magIdx, v);
                          setExpSnapGroups((prev) => prev.map((x, k) => (k === gi() ? { ...x, magOn: v } : x)));
                        }}
                      >
                        <span class="bcb-swatch bcb-swatch-dash" style={{ "border-color": g.color }} />
                        <span>#{g.num}</span>
                      </button>
                    </Show>
                    <Show when={g.phIdx != null && g.magIdx != null}>
                      <button
                        type="button"
                        class={`bcb-cap ${g.phOn ? "on" : "off"}`}
                        aria-pressed={g.phOn}
                        title={`${L("Снимок", "Snap")} #${g.num}: FIR (°)`}
                        style={{ "--cap-color": g.color }}
                        onClick={() => {
                          const v = !g.phOn;
                          expSnapVis.set(`Snap ${g.num}:ph`, v);
                          if (g.phIdx != null) safeToggleSeries(g.phIdx, v);
                          setExpSnapGroups((prev) => prev.map((x, k) => (k === gi() ? { ...x, phOn: v } : x)));
                        }}
                      >°</button>
                    </Show>
                  </div>
                )}
              </For>
            </Show>
          </div>
          <div class="export-metrics-slot">
            <Show when={exportMetrics()}>
              {(m) => <ExportMetricsBar m={m()} />}
            </Show>
          </div>
        </Show>
      </Show>
      <div class="plot-body">
        <div class="plot-center">
          <div ref={containerRef} class="frequency-plot" />
          <Show when={exportComputing() && plotTab() === "export"}>
            <div class="plot-computing-overlay">
              <span class="plot-computing-text">{L("Расчёт FIR…", "Computing FIR…")}</span>
            </div>
          </Show>
          <div class="axis-controls axis-controls-y axis-controls-y-left">
            <button class="axis-btn" onClick={() => zoomY(0.6)} aria-label={L("Приблизить (dB)", "Zoom in (dB)")} title={L("Приблизить (dB)", "Zoom in (dB)")}>+</button>
            <button class="axis-btn" onClick={() => scrollY(1)} aria-label={L("Сдвинуть вверх (dB)", "Scroll up (dB)")} title={L("Сдвинуть вверх (dB)", "Scroll up (dB)")}>▲</button>
            <button class="axis-btn" onClick={() => scrollY(-1)} aria-label={L("Сдвинуть вниз (dB)", "Scroll down (dB)")} title={L("Сдвинуть вниз (dB)", "Scroll down (dB)")}>▼</button>
            <button class="axis-btn" onClick={() => zoomY(1.6)} aria-label={L("Отдалить (dB)", "Zoom out (dB)")} title={L("Отдалить (dB)", "Zoom out (dB)")}>−</button>
            <button class="axis-btn fit-btn" onClick={fitData} aria-label={L("Вписать данные в окно", "Fit data to view")} title={L("Вписать данные в окно", "Fit data to view")}>⤢</button>
          </div>
          <Show when={plotTab() === "freq" || plotTab() === "export"}>
            <div class="axis-controls axis-controls-y axis-controls-y-right">
              <button class="axis-btn" onClick={() => zoomPhase(0.6)} aria-label={L("Приблизить (фаза)", "Zoom in (phase)")} title={L("Приблизить (фаза)", "Zoom in (phase)")}>+</button>
              <button class="axis-btn" onClick={() => scrollPhase(1)} aria-label={L("Сдвинуть вверх (фаза)", "Scroll up (phase)")} title={L("Сдвинуть вверх (фаза)", "Scroll up (phase)")}>▲</button>
              <button class="axis-btn" onClick={() => scrollPhase(-1)} aria-label={L("Сдвинуть вниз (фаза)", "Scroll down (phase)")} title={L("Сдвинуть вниз (фаза)", "Scroll down (phase)")}>▼</button>
              <button class="axis-btn" onClick={() => zoomPhase(1.6)} aria-label={L("Отдалить (фаза)", "Zoom out (phase)")} title={L("Отдалить (фаза)", "Zoom out (phase)")}>−</button>
            </div>
          </Show>
          <div class="axis-controls axis-controls-x">
            <button class="axis-btn" onClick={() => zoomX(1.6)} aria-label={L("Отдалить (частота)", "Zoom out (freq)")} title={L("Отдалить (частота)", "Zoom out (freq)")}>−</button>
            <button class="axis-btn" onClick={() => scrollX(-1)} aria-label={L("Сдвинуть влево", "Scroll left")} title={L("Сдвинуть влево", "Scroll left")}>◀</button>
            <button class="axis-btn" onClick={() => scrollX(1)} aria-label={L("Сдвинуть вправо", "Scroll right")} title={L("Сдвинуть вправо", "Scroll right")}>▶</button>
            <button class="axis-btn" onClick={() => zoomX(0.6)} aria-label={L("Приблизить (частота)", "Zoom in (freq)")} title={L("Приблизить (частота)", "Zoom in (freq)")}>+</button>
          </div>
        </div>
      </div>
      <Show when={isSum()}>
        <SumStrip
          visEnabled={() => legendEntries.length > 0 && (plotTab() === "freq" || plotTab() === "ir" || plotTab() === "gd")}
          pairMode={() => plotTab() === "ir"}
          cell={(col, cat) => findCellEntry(col, cat)}
          cellPair={(col, cat) => findCellEntryPair(col, cat)}
          toggleCell={(e) => {
            const i = legendEntries.findIndex((le) => le.seriesIdx === (e as LegendEntry).seriesIdx);
            if (i >= 0) toggleLegendEntry(i);
          }}
          toggleColumn={toggleColumn}
          toggleCategory={toggleCategory}
          sumMember={name=>!irExcludedBands().has(name)}
          toggleMember={name=>{
            setIrExcludedBands(prev=>{const s=new Set(prev); if(s.has(name))s.delete(name);else s.add(name);return s;});
            setIrRenderTrigger(v=>v+1);
          }}
          bandIncluded={isBandColumnActive}
          convDelays={convDelays}
          xoX={xoX}
          hotXo={hotXoBand}
          onHoverXo={hoverXoBand}
        />
      </Show>
    </div>
  );
}
