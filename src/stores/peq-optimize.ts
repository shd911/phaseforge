// ---------------------------------------------------------------------------
// PEQ Auto-Fit shared store — extracted from ControlPanel.tsx (b82.06)
// ---------------------------------------------------------------------------
import { createSignal, batch } from "solid-js";
import { unwrap } from "solid-js/store";
import { invoke } from "@tauri-apps/api/core";
import type { PeqBand, PeqConfig, PeqResult, ExclusionZone, PeqOptimizedTarget, Measurement } from "../lib/types";
import { cloneFilterConfig, measurementKey, F_MAX_WORK, F_MAX_REF, fMaxForRate } from "../lib/types";
import {
  activeBand, dirtyGeneration, setPhaseTrims, setAlignmentDelay,
  appState,
  exportHybridPhase,
  exportSampleRate,
  exportTaps,
  setBandPeqBands,
  clearBandPeqBands,
  setBandPeqOptimizedTarget,
  setSelectedPeqIdx,
  settingSignal,
} from "./bands";
import type { BandState } from "./bands";
import { pushHistory, historyEpoch, historyGroup, separateHistoryEdits } from "./history";
import { passbandRange } from "../lib/band-evaluator/extension";
import { showToast } from "../lib/toast";
import { L } from "../lib/i18n";
import { comparePeqFit, describeChanges } from "../lib/peq-changes";
import {protectionFloor,rewReferences} from "../lib/rew";
import { isLinkwitz, measurementWithTransforms } from "../lib/linkwitz";

// --- Signals ---
export const [tolerance, setTolerance] = settingSignal(1.0);
export const [maxBands, setMaxBands] = settingSignal(20);
export const [gainRegularization, setGainRegularization] = settingSignal(0.0);
export const [peqFloor, setPeqFloor] = settingSignal(60); // dB below reference — don't optimize below this
// b141.87: «Без отражений» — fit the smoothed measurement (1/6 < 100 Hz since
// b141.106, 1/3 above), not the reflection ripple of a long-window export.
export const [peqSmoothFit, setPeqSmoothFit] = settingSignal(true);
// b141.92: «Подъём до» — PEQ may boost only where the target is within this
// many dB of its reference; deeper it may only cut (0 = no limit).
export const [peqBoostFloor, setPeqBoostFloor] = settingSignal(30);
export type PeqRangeMode = "auto" | "direct";
export const [peqRangeMode, setPeqRangeMode] = settingSignal<PeqRangeMode>("auto");
export const [peqDirectLow, setPeqDirectLow] = settingSignal(20);
export const [peqDirectHigh, setPeqDirectHigh] = settingSignal(F_MAX_WORK);
export const [computing, setComputing] = createSignal(false);
export const [peqError, setPeqError] = createSignal<string | null>(null);
// b141.67 (audit stage 2 B5): fit statistics are PER BAND. Global signals
// showed band A's error on band B and, after «Оптимизировать все», the
// maximum over all bands and the sum of all iterations on every band.
const [peqStats, setPeqStats] = createSignal<Record<string, { maxErr: number; iters: number }>>({});
export function maxErr(): number | null {
  const b = activeBand();
  return b ? peqStats()[b.id]?.maxErr ?? null : null;
}
export function iters(): number | null {
  const b = activeBand();
  return b ? peqStats()[b.id]?.iters ?? null : null;
}
function setBandStats(id: string, stats: { maxErr: number; iters: number } | null) {
  setPeqStats((prev) => {
    const next = { ...prev };
    if (stats) next[id] = stats; else delete next[id];
    return next;
  });
}

// --- Helpers ---
export function formatFreq(hz: number): string {
  if (hz >= 1000) return (hz / 1000).toFixed(1) + "k";
  return Math.round(hz).toString();
}


/** Narrow [lo, hi] to the span where the target is above `threshold` (dB).
 *  Leaves the range as is when the target never rises above it. */
export function trimRangeByFloor(
  freq: number[], targetMag: number[], lo: number, hi: number, threshold: number,
): [number, number] {
  let first = -1, last = -1;
  for (let i = 0; i < freq.length; i++) {
    if (targetMag[i] > threshold) { if (first < 0) first = i; last = i; }
  }
  if (first < 0) return [lo, hi];
  return [Math.max(lo, freq[first]), Math.min(hi, freq[last])];
}

/** The optimizer range is empty — reported per band, the others still run. */
export class PeqRangeError extends Error {}

interface RangeInputs {
  protectedLow:number;
  meas: Measurement;
  target: BandState["target"];
  mode: PeqRangeMode;
  directLow: number;
  directHigh: number;
  floorDb: number;
  boostFloorDb: number;
  sampleRate: number;
}

/** Plain copies of everything the PEQ range depends on — read before any await. */
function snapshotRangeInputs(b: BandState): RangeInputs {
  return {
    protectedLow:protectionFloor(b),
    meas: JSON.parse(JSON.stringify(b.measurement!)),
    target: JSON.parse(JSON.stringify(b.target)),
    mode: peqRangeMode(), directLow: peqDirectLow(), directHigh: peqDirectHigh(),
    floorDb: peqFloor(), boostFloorDb: peqBoostFloor(), sampleRate: exportSampleRate(),
  };
}

/** The frequency range the optimizer works in — the one rule for the fit and
 *  for the «Hz» row (b141.91). Auto: 20 Hz – 0.95·Nyquist, trimmed by «Порог
 *  dB» only (the old fLow/8 cap and the ×8 shown beside the button disagreed
 *  with each other and with the fit). Direct: the user's range, then the floor. */
async function resolveRange(inp: RangeInputs) {
  const { meas } = inp;
  // adaptive passband for refOffset (the one shared rule)
  const [refLow, refHigh] = passbandRange(inp.target?.high_pass?.freq_hz, inp.target?.low_pass?.freq_hz);
  let refOffset = 0, count = 0;
  for (let i = 0; i < meas.freq.length; i++) {
    if (meas.freq[i] >= Math.max(inp.protectedLow,refLow) && meas.freq[i] <= refHigh) {
      refOffset += meas.magnitude[i]; count++;
    }
  }
  refOffset = count > 0 ? refOffset / count : 0;
  const targetCurve = inp.target;
  targetCurve.reference_level_db += refOffset;
  const targetResp = await invoke<{ magnitude: number[]; phase: number[] }>("evaluate_target", {
    target: targetCurve, freq: meas.freq,
  });
  // Cap at Nyquist·0.95 of the export rate: a PEQ above Nyquist is not
  // realisable by the biquad it will be exported as.
  const fMax = fMaxForRate(inp.sampleRate);
  let range: [number, number] = inp.mode === "direct"
    ? [Math.min(inp.directLow, inp.directHigh), Math.min(Math.max(inp.directLow, inp.directHigh), fMax)]
    : [20, fMax];
  if(inp.protectedLow>0){
    range[0]=Math.max(range[0],inp.protectedLow);
    if(range[0]>=Math.min(range[1],meas.freq.at(-1)!))
      throw new PeqRangeError(L("Нет диапазона PEQ выше зоны действия защитного ФВЧ.","No PEQ range above the protective high-pass region."));
  }
  // b141.129 (external audit 2026-10-29): 21–25 kHz at 44.1 kHz lies wholly above
  // the cap and came back from Rust as «invalid freq_range».
  if (!(range[0] < range[1])) {
    throw new PeqRangeError(
      L(`заданный диапазон ${Math.round(inp.directLow)}–${Math.round(inp.directHigh)} Hz пуст: при экспорте ${inp.sampleRate} Hz оптимизатор работает до ${Math.round(fMax)} Hz`,
        `range ${Math.round(inp.directLow)}–${Math.round(inp.directHigh)} Hz is empty: at a ${inp.sampleRate} Hz export the optimizer works up to ${Math.round(fMax)} Hz`),
    );
  }
  // b141.84: the floor trims BOTH modes — in direct mode it used to be
  // ignored, and a woofer LR2 @ 250 Hz got two of its six PEQ at 3.9/5.1 kHz,
  // where the target sits ~95 dB down.
  if (inp.floorDb > 0) {
    const requested = range;
    range = trimRangeByFloor(meas.freq, targetResp.magnitude, range[0], range[1],
      targetCurve.reference_level_db - inp.floorDb);
    // b141.103 (audit 3.4): the target is above the floor only OUTSIDE the
    // requested range — the trim crosses over ([1500, 690]) and Rust rejects
    // it. Nothing in the range is worth correcting: say so.
    if (!(range[0] < range[1])) {
      throw new PeqRangeError(
        L(`в диапазоне ${Math.round(requested[0])}–${Math.round(requested[1])} Hz цель ниже порога ` +
          `«Порог dB» (${inp.floorDb} dB) — расширьте диапазон или уменьшите порог`,
          `in ${Math.round(requested[0])}–${Math.round(requested[1])} Hz the target is below the ` +
          `“Floor, dB” threshold (${inp.floorDb} dB) — widen the range or lower the floor`),
      );
    }
  }
  // b141.92: where boosts are allowed — the same trim at «Подъём до».
  const boostRange: [number, number] | null = inp.boostFloorDb > 0
    ? trimRangeByFloor(meas.freq, targetResp.magnitude, range[0], range[1],
      targetCurve.reference_level_db - inp.boostFloorDb)
    : null;
  return { targetCurve, targetResp, range, boostRange };
}

/** The optimizer's range for a band with a measurement (the «Hz» row). */
export async function peqRangeFor(b: BandState): Promise<[number, number]> {
  return (await resolveRange(snapshotRangeInputs(b))).range;
}

// --- Internal: optimize a specific band ---
// Disabled PEQ bands are kept in the table as they are; the optimizer re-fits
// only the enabled slots. Disabled filters and enabled Linkwitz transforms
// still take up «Макс. полос» (`activeBandBudget`).
import type { PeqReference, PeqAssessment, PeqField, JointPool } from "../lib/peq-assessment";

async function optimizeBand(b: BandState, references?: PeqReference[], joint=false): Promise<{ result: PeqResult; frozenBands: PeqBand[]; assessment?: PeqAssessment; pool?:JointPool }> {
  // b141.5 (audit): pre-read EVERY store-proxy field into plain objects
  // BEFORE the first await. Proxy reads after an await observe concurrent
  // user edits mid-run (mixed pre/post state, lost updates) — project rule
  // "pre-read в plain objects ДО async loop".
  const meas: Measurement = JSON.parse(JSON.stringify(b.measurement!));
  const peqBandsSnap: PeqBand[] = JSON.parse(JSON.stringify(b.peqBands ?? []));
  const exclusionZonesSnap: ExclusionZone[] = JSON.parse(JSON.stringify(b.exclusionZones ?? []));
  const fLow = b.target?.high_pass?.freq_hz ?? 20;
  const fHigh = b.target?.low_pass?.freq_hz ?? F_MAX_REF;
  // b141.67 (audit stage 2 B6): every setting is read BEFORE the first await —
  // a Standard/Hybrid switch during the run used to mix both modes in one fit.
  const isHybrid = exportHybridPhase();
  const smoothFit = peqSmoothFit(), sampleRate = exportSampleRate();
  // b141.94: no auto filter rings past half the file (the «мс» column's red).
  const maxRingMs = exportTaps() / 2 / sampleRate * 1000;
  const bandBudget = maxBands(), tol = tolerance(), gainReg = gainRegularization();
  const rangeIn = snapshotRangeInputs(b);
  const { targetResp, range: [peqLow, peqHigh], boostRange } = await resolveRange(rangeIn);

  // Disabled bands are kept in the table untouched, but they do NOT play:
  // the plot, the Σ and the FIR all skip them (evaluate.ts filters on
  // `enabled`). b141.46 (audit 2026-10-01 H2): they used to be baked into the
  // measurement as "frozen", so the optimizer fitted around a correction the
  // exported filter never contained — +6 dB left over where it reported 0.
  // b141.107: an enabled Linkwitz transform is a manual, theoretical
  // correction of the box roll-off — it stays, and the optimizer fits around
  // it on the assumed model (below f0 the measured bottom edge is not used).
  const transforms = peqBandsSnap.filter((p) => p.enabled && isLinkwitz(p));
  const frozenBands = [...peqBandsSnap.filter((p) => !p.enabled), ...transforms];
  const measMag = transforms.length
    ? measurementWithTransforms(meas.freq, meas.magnitude, transforms, fHigh)
    : meas.magnitude;
  // b141.103 (audit 3.19): `max(1, …)` let disabled filters that already fill
  // «Макс. полос» get one more — maxBands + 1 in the table.
  const activeBandBudget = bandBudget - frozenBands.length;
  if (activeBandBudget < 1) {
    throw new Error(
      L(`лимит «Макс. полос» (${bandBudget}) занят сохраняемыми фильтрами — выключенными и трансформацией Линквица (${frozenBands.length}) — ` +
        `увеличьте лимит или удалите выключенные`,
        `the “Max filters” limit (${bandBudget}) is taken by kept filters — disabled ones and Linkwitz transforms (${frozenBands.length}) — ` +
        `raise the limit or delete the disabled ones`),
    );
  }
  const config: PeqConfig = {
    max_bands: activeBandBudget,
    tolerance_db: tol,
    peak_bias: isHybrid ? 1.0 : 1.5,
    max_boost_db: isHybrid ? 60.0 : 6.0,
    max_cut_db: isHybrid ? 60.0 : 18.0,
    freq_range: [peqLow, peqHigh],
    boost_range: boostRange,
    max_ring_ms: maxRingMs,
    hybrid: isHybrid,
    gain_regularization: gainReg,
    // b141.5 (audit): optimize at the rate the biquads will actually run at.
    sample_rate: sampleRate,
  };
  const result = await invoke<PeqResult>("auto_peq_lma", {
    freq: meas.freq,
    measurementMag: measMag,
    targetMag: targetResp.magnitude,
    config,
    hpFreq: fLow,
    lpFreq: fHigh,
    exclusionZones: exclusionZonesSnap.length > 0 ? exclusionZonesSnap : null,
    smoothFit,
  });
  if (references !== undefined) {
    const args = { request: {
      freq: meas.freq, magnitude: meas.magnitude, phase: meas.phase?.length ? meas.phase : null,
      fit: measMag, target: targetResp.magnitude, config, hp: fLow, lp: fHigh,
      zones: exclusionZonesSnap, smooth: smoothFit, current: peqBandsSnap, classic: result.bands, references,
    } };
    const pool = joint ? await invoke<JointPool>("joint_peq_pool",args) : undefined;
    const assessment = pool?.assessment ?? await invoke<PeqAssessment>("assess_peq",args);
    return { result: assessment.result, frozenBands, assessment, pool };
  }
  return { result, frozenBands };
}

/** Merge kept (disabled) bands with newly optimized bands, sorted by freq */
function mergeBands(frozen: PeqBand[], optimized: PeqBand[]): PeqBand[] {
  const all = [...frozen, ...optimized];
  all.sort((a, b) => a.freq_hz - b.freq_hz);
  return all;
}

// Snapshot of target/exclusion taken at successful optimization. Used by
// peqStale to detect divergence later.
export function captureOptimizedTarget(b: BandState): PeqOptimizedTarget {
  // b141.6 (audit): clone via the single source of truth, not an ad-hoc
  // spread — this snapshot is serialized into .pfproj (peq_optimized_target).
  return {
    high_pass: cloneFilterConfig(b.target.high_pass ?? null),
    low_pass: cloneFilterConfig(b.target.low_pass ?? null),
    exclusion_zones: JSON.parse(JSON.stringify(b.exclusionZones)),
    // b141.22 (audit): the rate the biquads were fitted at — see PeqOptimizedTarget.
    sample_rate: exportSampleRate(),
    shaping: currentShaping(b),
    fit: {
      measurement_name: b.measurement?.name?.split(/[\\/]/).pop() || null,
      hybrid: exportHybridPhase(), smooth: peqSmoothFit(),
      range: peqRangeMode() === "direct" ? [peqDirectLow(), peqDirectHigh()] : null,
      floor: peqFloor(), boost_floor: peqBoostFloor(), max_filters: maxBands(),
      tolerance: tolerance(), regularization: gainRegularization(), taps: exportTaps(),
    },
    ...(exportHybridPhase() ? {} : { reference_level_db: b.target.reference_level_db }),
    ...(b.measurement ? { measurement_key: measKeyOf(b)! } : {}),
  };
}

/** Fingerprint of the band's measurement. Hashes the raw arrays: reading
 *  every element through the store proxy would subscribe a reactive caller
 *  (the stale banner) to each bin. The two property reads keep it reactive
 *  to a replaced measurement. */
function measKeyOf(b: BandState): string | null {
  const m = b.measurement;
  if (!m) return null;
  void m.magnitude; void m.freq;
  const key=measurementKey(unwrap(m));
  const inputs=rewReferences(b);
  return inputs.length?key+"|"+inputs.map(r=>[measurementKey(r),r.low.toPrecision(12),r.high.toPrecision(12),r.distance_cm?.toPrecision(12)??""].join(":")).sort().join("|"):key;
}

function currentShaping(b: BandState): NonNullable<PeqOptimizedTarget["shaping"]> {
  return {
    tilt_db_per_octave: b.target.tilt_db_per_octave ?? 0,
    tilt_ref_freq: b.target.tilt_ref_freq ?? 1000,
    low_shelf: b.target.low_shelf ? JSON.parse(JSON.stringify(b.target.low_shelf)) : null,
    high_shelf: b.target.high_shelf ? JSON.parse(JSON.stringify(b.target.high_shelf)) : null,
  };
}

/** All differences in descending priority. This is shared by UI, export and MCP. */
export function peqChanges(b: BandState) {
  if (!b.peqBands?.length || !b.peqOptimizedTarget) return [];
  const current = captureOptimizedTarget(b);
  return comparePeqFit(b.peqOptimizedTarget, current, b.target.reference_level_db);
}

export function peqStaleReason(b: BandState): string | null {
  return peqChanges(b)[0]?.reason ?? null;
}

export function peqWarning(b: BandState): string {
  return describeChanges(peqChanges(b));
}

/** True iff peqBands exist, an optimization snapshot exists, and target or
 *  exclusion zones diverge from the snapshot. Pure read — safe inside Solid
 *  reactive contexts. */
export function peqStale(b: BandState): boolean {
  return peqStaleReason(b) !== null;
}

/** b141.103 (audit 3.10): Undo (or an open / new project) during a run —
 *  the result would land on the restored state with no history entry. */
function droppedAfterUndo() {
  showToast(L("Результат оптимизации отброшен: во время расчёта была отмена или смена проекта.",
    "Optimization result dropped: an undo or project change happened during the run."), "info");
}

// --- Main actions ---
export async function handleOptimizePeq() {
  const b = activeBand();
  if (!b || !b.measurement || computing()) return;
  pushHistory("Optimize PEQ");
  const epoch = historyEpoch();
  // Snapshot the target the optimizer is about to consume — concurrent edits
  // during the await must not poison the staleness check.
  const optimizedTarget = captureOptimizedTarget(b);
  setComputing(true);
  setPeqError(null);
  try {
    const { result, frozenBands } = await optimizeBand(b);
    if (historyEpoch() !== epoch) { droppedAfterUndo(); return; }
    setBandPeqBands(b.id, mergeBands(frozenBands, result.bands));
    setBandPeqOptimizedTarget(b.id, optimizedTarget);
    setBandStats(b.id, { maxErr: result.max_error_db, iters: result.iterations });
    setSelectedPeqIdx(null);
    showToast(
      L(`PEQ оптимизирован · фильтров: ${result.bands.length} · макс. ошибка ${result.max_error_db.toFixed(2)} dB`,
        `PEQ optimized · filters: ${result.bands.length} · max error ${result.max_error_db.toFixed(2)} dB`),
    );
  } catch (e) {
    setPeqError(String(e));
    showToast(L(`Ошибка оптимизации PEQ: ${String(e)}`, `PEQ optimization error: ${String(e)}`), "warn");
  } finally {
    setComputing(false);
  }
}

/** Optimize PEQ for ALL bands that have a measurement */
export async function handleOptimizeAll() {
  const bands = appState.bands;
  const eligible = bands.filter((b) => b.measurement);
  if (eligible.length === 0 || computing()) return;
  pushHistory("Optimize all");
  const epoch = historyEpoch();
  setComputing(true);
  setPeqError(null);
  try {
    // 1. Compute ALL results first (no store writes during loop). Snapshot
    //    each band's target BEFORE its await so a concurrent target edit
    //    cannot retroactively make the post-optimize state look "fresh".
    // b141.67 (audit stage 2 P6): bands are independent — fit them in
    // parallel (async commands run on the multi-thread runtime).
    // b141.103 (audit 3.4): allSettled — one band whose fit fails (an empty
    // range after the floor trim, a Rust error) no longer throws away the
    // results of every other band.
    const settled = await Promise.allSettled(eligible.map(async (b) => {
      const name = b.name;
      const target = captureOptimizedTarget(b);
      try {
        const { result, frozenBands } = await optimizeBand(b);
        return {
          id: b.id,
          peqBands: mergeBands(frozenBands, result.bands),
          maxErr: result.max_error_db,
          iters: result.iterations,
          target,
        };
      } catch (e) {
        throw new Error(L(`«${name}»: `, `“${name}”: `) + (e instanceof Error ? e.message : String(e)));
      }
    }));
    if (historyEpoch() !== epoch) { droppedAfterUndo(); return; }
    const results = settled.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []));
    const failures = settled.flatMap((r) =>
      r.status === "rejected" ? [r.reason instanceof Error ? r.reason.message : String(r.reason)] : []);
    // 2. Apply all at once → single reactive update
    batch(() => {
      for (const r of results) {
        setBandPeqBands(r.id, r.peqBands);
        setBandPeqOptimizedTarget(r.id, r.target);
      }
      for (const r of results) setBandStats(r.id, { maxErr: r.maxErr, iters: r.iters });
      setSelectedPeqIdx(null);
    });
    if (failures.length > 0) {
      setPeqError(failures.join("; "));
      showToast(
        L(`Оптимизировано полос: ${results.length} из ${settled.length}. Не удалось: ${failures.join("; ")}`,
          `Bands optimized: ${results.length} of ${settled.length}. Failed: ${failures.join("; ")}`),
        "warn", 12000,
      );
    } else {
      showToast(
        L(`Оптимизировано полос: ${results.length} · макс. ошибка ${Math.max(...results.map(r => r.maxErr)).toFixed(2)} дБ`,
          `Bands optimized: ${results.length} · max error ${Math.max(...results.map(r => r.maxErr)).toFixed(2)} dB`),
      );
    }
  } catch (e) {
    setPeqError(String(e));
    showToast(L(`Ошибка оптимизации: ${String(e)}`, `Optimization error: ${String(e)}`), "warn");
  } finally {
    setComputing(false);
  }
}

export function handleClearPeq() {
  const b = activeBand();
  if (b) { clearBandPeqBands(b.id); setBandStats(b.id, null); }
  setSelectedPeqIdx(null);
}

// Studio preview is transactional. Resolving or closing a preview never
// replaces user filters. Exclude failed bands and check revision on apply.
export interface FitCandidate {
  id:string;name:string;key:string;old:PeqBand[];bands:PeqBand[];
  target:PeqOptimizedTarget;result:PeqResult;assessment?:PeqAssessment;pool?:JointPool;temporary?:boolean;
  a:number[];b:number[];left:number;right:number;
}
const revision=()=>historyEpoch()+":"+dirtyGeneration();
export async function previewPeq(bands:BandState[],field?:PeqField,joint=false){
  if(joint&&!field) throw Error("Missing joint fit options");
  if(computing())throw Error(L("Идёт подбор","Fit in progress"));
  const key=revision();
  setComputing(true);
  try{
    const rows:FitCandidate[]=[],errors:string[]=[];
    // Limit simultaneous FFT buffers while capturing the same input revision.
    let queue=Promise.resolve();
    const settled=await Promise.allSettled(bands.map(async b=>{
      const old:PeqBand[]=JSON.parse(JSON.stringify(b.peqBands)),target=captureOptimizedTarget(b);
      const id=b.id,name=b.name,sampleRate=exportSampleRate(),left=20,right=Math.min(30000,sampleRate*.49);
      const freq=Array.from({length:300},(_,i)=>left*(right/left)**(i/299));
      const curve=async (all:PeqBand[])=>{
        const enabled=all.filter(f=>f.enabled);
        if(!enabled.length)return freq.map(()=>0);
        const [a]=await invoke<[number[],number[]]>("compute_peq_complex",{freq,bands:enabled,sampleRate});
        return a;
      };
      const extra=field?.get(id)??[];
      const refs=field?[...rewReferences(b),...structuredClone(extra)]:undefined;
      if(refs&&refs.length>8)throw Error(L("До 8 дополнительных АЧХ, включая REW.","Up to 8 additional traces including REW."));
      const run=()=>{
        if(key!==revision())throw Error(L("Проект изменён","Project changed"));
        return optimizeBand(b,refs,joint);
      };
      const pending=field ? queue.then(run) : run();
      if(field)queue=pending.then(()=>{},()=>{});
      const {result,frozenBands,assessment,pool}=await pending;
      const next=mergeBands(frozenBands,result.bands);
      const [a,c]=await Promise.all([curve(old),curve(next)]);
      return {id,name,key,old,bands:next,target,result,assessment,pool,temporary:!!extra.length,a,b:c,left,right};
    }));
    if(key!==revision())throw Error(L("Проект изменён. Повторите расчёт.","Project changed. Recalculate."));
    settled.forEach((r,i)=>{if(r.status==="fulfilled")rows.push(r.value);else errors.push(bands[i].name+" · "+r.reason)});
    return {rows,errors};
  }finally{setComputing(false)}
}
export function applyPeqPreview(rows:FitCandidate[]){
  if(!rows.length||rows.some(r=>r.pool||r.temporary||r.key!==revision()||!appState.bands.some(b=>b.id===r.id)))return false;
  pushHistory(rows.length===1?"Optimize PEQ":"Optimize all");
  batch(()=>{
    for(const r of rows){
      setBandPeqBands(r.id,r.bands);setBandPeqOptimizedTarget(r.id,r.target);
      setBandStats(r.id,{maxErr:r.result.max_error_db,iters:r.result.iterations});
    }
    setSelectedPeqIdx(null);setPeqError(null);
  });
  return true;
}

// Only the local review dialog can commit this proposal. Use the inspected
// option on each band, not the initial PEQ-only fit from the candidate pool.
type JointChoice=Pick<import("../lib/joint-fit").JointReport["bands"][number],"id"|"delay"|"trims"|"audit">;
export function applyJointPreview(key:string,choices:JointChoice[],references:readonly unknown[][]){
  if(key!==revision()||computing()||choices.length<2||choices.length!==appState.bands.length||
    references.length!==choices.length||references.some(xs=>xs.length))return false;
  const transactions:(Omit<JointChoice,"audit">&{bands:PeqBand[];target:PeqOptimizedTarget})[]=[];
  for(const [i,v] of choices.entries()){
    const b=appState.bands[i];
    if(b.id!==v.id||!b.measurement||!b.targetEnabled||!Number.isFinite(v.delay)||Math.abs(v.delay)>10)return false;
    // The FIR has already been validated by Rust, including any Linkwitz
    // transforms. Restore muted rows only, without duplicating transforms.
    const enabled=v.audit.points.map(p=>({...p.band}));
    const bands=mergeBands(b.peqBands.filter(p=>!p.enabled).map(p=>({...p})),enabled);
    if(bands.length>maxBands()||enabled.some(p=>!p.enabled||!(p.freq_hz>0)||!(p.q>0)||
      ![p.q,p.gain_db,p.freq_hz].every(Number.isFinite)))return false;
    if(v.trims.some(t=>![t.hz,t.offset,t.slope].every(Number.isFinite)))return false;
    transactions.push({id:v.id,delay:v.delay,trims:v.trims,bands,target:captureOptimizedTarget(b)});
  }
  if(!separateHistoryEdits())return false;
  historyGroup("Fit PEQ and phase",()=>batch(()=>{
    for(const r of transactions){
      setBandPeqBands(r.id,r.bands);
      setBandPeqOptimizedTarget(r.id,r.target);
      setBandStats(r.id,null);
      setAlignmentDelay(r.id,r.delay);
      setPhaseTrims(r.id,r.trims);
    }
    setSelectedPeqIdx(null);setPeqError(null);
  }));
  return true;
}
