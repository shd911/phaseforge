/**
 * b140.14.4 — Phase 4 slice 5 (final): single-band evaluator.
 *
 * Houses `evaluateBandFull` — the canonical per-band evaluator that
 * builds magnitude / phase / cross-section / corrected curves, runs
 * optional FIR generation (Rust `generate_band_fir`, b141.70), and packages the
 * full result envelope. Also owns the supporting types:
 * FirRequestConfig, BandEvalRequest, BandEvalResult, plus the
 * `reconstructTargetPhase` and `applyMeasurementSmoothing` helpers
 * shared with `evaluateSum` in sum.ts.
 *
 * Behaviour byte-identical to the pre-b140.14.4 in-file definition —
 * locked down by golden_sum + filter-clone + routing-decision baselines.
 */
import { invoke } from "@tauri-apps/api/core";
import { trimDegrees } from "../phase-fit";
import { untrack } from "solid-js";
import type { FilterConfig, Measurement, PeqBand, TargetResponse } from "../types";
import type { BandState } from "../../stores/bands";
import { isGaussianMinPhase, smoothingConfig } from "../plot-helpers";
import { hasActiveSubsonicProtect, F_MIN_WORK, F_MAX_WORK } from "../types";
import { buildLogGrid, buildCommonGrid, interpOnGrid, resampleOnLogGrid, interpPhaseOnGrid, irTime, type ImpulseIpc } from "./grid";
import { appendNoiseFloorTail, autoRefLevel, computeExtension } from "./extension";
import { bandRequestKey, memoEval } from "./cache";

export interface FirRequestConfig {
  taps: number;
  sampleRate: number;
  window: string;
  maxBoostDb: number;
  noiseFloorDb: number;
  iterations: number;
  freqWeighting: boolean;
  narrowbandLimit: boolean;
  nbSmoothingOct: number;
  nbMaxExcessDb: number;
  /** b141.64: return the FIR without its impulse (metadata only — e.g. the
   *  WAV delay for the Σ convolver hint). Part of the cache key. */
  omitImpulse?: boolean;
}

export interface BandEvalRequest {
  band: BandState;
  /** Override the freq grid. If omitted: measurement.freq when present,
   *  otherwise a 512-point log grid 5 Hz – 40 kHz via evaluate_target_standalone. */
  freq?: number[];
  /** Pass a config to also generate FIR coefficients via generate_band_fir
   *  (only when band.targetEnabled). If omitted, fir output is undefined. */
  fir?: FirRequestConfig;
  /** Generate IR + step via compute_impulse. */
  includeIr?: boolean;
  /** b140.2.1.3: when set, overrides the per-band autoRefLevel that
   *  shifts target_curve.reference_level_db. evaluateSum uses this to
   *  apply a project-wide globalRef so multi-way bands' targets line up
   *  on the same SPL baseline (parity with renderSumMode). */
  refLevelOverride?: number;
  /** b141.5 (audit): sample rate the realized biquads run at (= export
   *  sample rate). Threaded into every compute_peq_complex call so the
   *  displayed/optimized PEQ matches the realized IIR/FIR response near
   *  Nyquist. Falls back to fir.sampleRate, then 48 kHz. */
  sampleRate?: number;
}

export interface BandEvalResult {
  freq: number[];
  measurementMag: number[] | null;
  measurementPhase: number[] | null;

  /** Pure target response: HP × LP × shelves × tilt × subsonic. Phase is
   *  reconstructed for all four Gaussian × subsonic combinations. */
  targetMag: number[] | null;
  targetPhase: number[] | null;

  /** PEQ correction (always min-phase by physics — biquads). */
  peqMag: number[];
  peqPhase: number[];

  /** Target + PEQ — what the user actually hears. */
  combinedTargetMag: number[] | null;
  combinedTargetPhase: number[] | null;

  /** b139.4c: the filter section (see `filterSection`: HP/LP, tilt, shelves,
   *  ultrasonic LP since b141.48) applied as a filter. Used for the
   *  corrected curve and sanity. */
  crossSectionMag: number[] | null;
  crossSectionPhase: number[] | null;

  /** b139.4c: corrected = measurement + PEQ + cross-section. Phase goes
   *  through reconstructTargetPhase so Gaussian/subsonic min-phase is
   *  applied uniformly with the target — fixes the SPL-tab bug where
   *  linear-Gaussian + subsonic produced corrected phase = 0. */
  correctedMag: number[] | null;
  correctedPhase: number[] | null;
  /** b141.118: the filter section could not be computed — there is no
   *  Corrected curve (null above), and Σ Corrected must not be drawn
   *  without this band. */
  correctedFailed: boolean;

  refLevel: number;

  /** b140.3.2: standard wide grid (F_MIN_WORK–F_MAX_WORK, 512 log) used for extension.
   *  Populated when measurement+targetEnabled; null otherwise. */
  extendedFreq: number[] | null;
  /** Original measurement frequency bounds [fLo, fHi]. UI uses this to
   *  separate "real" data from synthesized extension visually. */
  nativeRange: [number, number] | null;
  /** Measurement extended onto extendedFreq via target shape + boundary
   *  offset (magnitude) and Hilbert + boundary offset (phase). Full
   *  coverage of extendedFreq — caller masks via nativeRange when needed. */
  extendedMeasurementMag: number[] | null;
  extendedMeasurementPhase: number[] | null;
  /** Same extension applied to corrected (measurement+PEQ+cross-section). */
  extendedCorrectedMag: number[] | null;
  extendedCorrectedPhase: number[] | null;

  fir?: {
    impulse: number[];
    realizedMag: number[];
    realizedPhase: number[];
    taps: number;
    sampleRate: number;
    normDb: number;
    causality: number;
    /** b141.19: leading zeros in `impulse` — the band's latency in samples.
     *  N/2 for every route when the filter tail fits in half the file; less
     *  when the shift had to shrink to keep the tail. Bands that disagree
     *  here are out of sync in a convolver. */
    wavDelaySamples: number;
    /** b141.36: which Rust pipeline produced this FIR. "iir" builds the
     *  impulse by running a delta through the biquad cascade and applies a
     *  fixed raised-cosine tail taper — it never reads `window`, so the UI
     *  disables that dropdown. "cepstral" windows the impulse and does. */
    route: "iir" | "cepstral";
    /** b141.40: ultrasonic low-pass corner baked into the FIR, null if none. */
    ultrasonicLpHz: number | null;
    /** b141.78: what the exported FIR does beyond the model it was asked for
     *  (dB, wrapped °) on `freq`. «Corrected» + dev = measurement × the file. */
    devMag: number[];
    devPhase: number[];
    /** b141.53 (audit 2026-10-01 M2): peak of target + PEQ (dB) the FIR was
     *  asked for. The cepstral route clips it at «max boost»; the IIR route
     *  cannot clip a biquad, so the export warns when it exceeds the limit. */
    peakBoostDb: number;
    /** b141.101: what the FIR could not realise as asked (a crossover, shelf
     *  or PEQ at/above 0.49·sr) — user-facing text, shown with the export. */
    warnings: string[];
  };
  /** b139.4c: structured IR for the SPL/IR/Step views. Each sub-field is
   *  populated only when the underlying response exists; `time` is
   *  seconds (compute_impulse native). */
  ir?: {
    measurement?: { time: number[]; impulse: number[]; step: number[] };
    target?: { time: number[]; impulse: number[]; step: number[] };
    corrected?: { time: number[]; impulse: number[]; step: number[] };
  };
}

// ---------------------------------------------------------------------------
// Phase reconstruction — the unified version that handles all four
// Gaussian × subsonic combinations. b139.4c: replaces the legacy
// addGaussianMinPhase (since deleted from band-evaluation.ts) with one
// callable that works on any (freq, basePhase) pair regardless of caller.
// ---------------------------------------------------------------------------
/** b141.101: the target fields the minimum-phase terms depend on. */
export interface HilbertTermsTarget {
  high_pass?: FilterConfig | null;
  low_pass?: FilterConfig | null;
  tilt_db_per_octave?: number;
  tilt_ref_freq?: number;
}

/** b141.101 (audit 2026-10-23 1.3): the FIR main is minimum-phase — every
 *  present crossover min-phase, at least one present (`fir::band::min_phase_main`).
 *  Only there does the FIR give the tilt a (Hilbert) phase. */
function minPhaseMain(hp: FilterConfig | null | undefined, lp: FilterConfig | null | undefined): boolean {
  const present = [hp, lp].filter((f): f is FilterConfig => !!f);
  return present.length > 0 && present.every((f) => f.linear_phase !== true);
}

export async function reconstructTargetPhase(
  freq: number[],
  basePhase: number[],
  target: HilbertTermsTarget,
  sampleRate: number = 48000,
): Promise<number[]> {
  // b141.70 (audit stage 2 A6): the Gaussian / subsonic minimum-phase terms
  // come from Rust (`fir::band::target_hilbert_phase`) — the same function
  // the exported FIR uses, on the FIR grid with the FIR floor (b141.52).
  // The TS copy of the term selection and magnitudes is gone.
  // b141.101: plus the tilt's term on a min-phase main.
  const hp = target.high_pass, lp = target.low_pass;
  const tilt = target.tilt_db_per_octave ?? 0;
  const needs = isGaussianMinPhase(hp) || isGaussianMinPhase(lp) || hasActiveSubsonicProtect(hp)
    || (tilt !== 0 && minPhaseMain(hp, lp));
  if (!needs) return [...basePhase];
  const terms = await invoke<number[]>("compute_target_hilbert_phase", {
    freq, highPass: hp ?? null, lowPass: lp ?? null,
    tiltDbPerOctave: tilt, tiltRefFreq: target.tilt_ref_freq ?? 1000, sampleRate,
  });
  return basePhase.map((v, i) => v + (terms[i] ?? 0));
}

/** b141.71 (audit stage 2 A3): THE «Corrected» response of a band on a grid —
 *  measurement + enabled PEQ + filter section (+ a scalar level shift), its
 *  phase completed with the Gaussian/subsonic terms. It was assembled in four
 *  places (band SPL, band IR, Σ, Σ IR). PEQ and section can be passed in when
 *  the caller already has them on `freq` (the band view shares them with the
 *  combined target). */
export async function composeCorrected(
  freq: number[],
  measMag: number[],
  measPhase: number[] | null,
  band: BandState,
  sampleRate: number,
  pre?: {
    peq?: { mag: number[]; phase: number[] };
    section?: { mag: number[]; phase: number[] } | null;
    levelDb?: number;
  },
): Promise<{ mag: number[]; phase: number[] | null }> {
  const enabledPeq = (band.peqBands ?? []).filter((p: PeqBand) => p.enabled);
  const [peq, section] = await Promise.all([
    pre?.peq ?? (enabledPeq.length > 0
      ? invoke<[number[], number[]]>("compute_peq_complex", { freq, bands: enabledPeq, sampleRate })
          .then(([mag, phase]) => ({ mag, phase }))
      : Promise.resolve(null)),
    pre?.section !== undefined
      ? Promise.resolve(pre.section)
      : (band.targetEnabled ? filterSection(freq, band.target, sampleRate) : Promise.resolve(null)),
  ]);
  const lvl = pre?.levelDb ?? 0;
  const mag = measMag.map((m, i) => m + (peq?.mag[i] ?? 0) + (section?.mag[i] ?? 0) + lvl);
  if (!measPhase) return { mag, phase: null };
  const base = measPhase.map((p, i) => p + (peq?.phase[i] ?? 0) + (section?.phase[i] ?? 0));
  // b141.103 (audit 3.15): with the target off there is no filter section,
  // so no Gaussian/subsonic/tilt Hilbert term either — the phase of a filter
  // missing from the magnitude.
  const phase = band.targetEnabled
    ? await reconstructTargetPhase(freq, base, band.target, sampleRate)
    : base;
  if (band.targetEnabled && band.phaseTrims?.length) phase.forEach((v,i)=>phase[i]=v+trimDegrees(band.phaseTrims!,freq[i]));
  return { mag, phase };
}

/** b141.48 (audit 2026-10-01 H5): the filter section the FIR bakes into a
 *  band on top of the PEQ — HP/LP, tilt, shelves and, at export rates
 *  ≥ 88.2 kHz, the zero-phase ultrasonic low-pass. Level-free (the
 *  reference level is not part of it). The single builder for every
 *  «Corrected» curve (band view, band IR, Σ, Σ IR): they used HP/LP only,
 *  so the plot missed what the exported WAV contains. Phase is the analytic
 *  phase before the Gaussian/subsonic Hilbert terms (callers add those via
 *  reconstructTargetPhase).
 *  b141.118 (external audit 2026-10-29 §2): a failure THROWS. It returned
 *  null, which every caller reads as "no section" — a Corrected curve
 *  without its HP/LP that looked valid. */
const FAILED: unique symbol = Symbol("section failed");

export async function filterSection(
  freq: number[],
  target: BandState["target"],
  sampleRate: number,
): Promise<{ mag: number[]; phase: number[] }> {
  const [xm, xp] = await invoke<[number[], number[], number]>("compute_cross_section", {
    freq,
    highPass: target.high_pass ?? null,
    lowPass: target.low_pass ?? null,
    lowShelf: target.low_shelf ?? null,
    highShelf: target.high_shelf ?? null,
    tiltDbPerOctave: target.tilt_db_per_octave ?? 0,
    tiltRefFreq: target.tilt_ref_freq ?? 1000,
    sampleRate,
  });
  if (!xm || xm.length !== freq.length || !xp || xp.length !== freq.length) {
    throw new Error(`compute_cross_section: ${xm?.length ?? 0} points for a ${freq.length}-point grid`);
  }
  return { mag: xm, phase: xp };
}

/** Same grid, bin for bin. */
export function sameGridValues(a: number[], b: number[]): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

async function applyMeasurementSmoothing(m: Measurement, mode: string | null | undefined): Promise<Measurement> {
  if (!mode || mode === "off") return m;
  const config = smoothingConfig(mode as any);
  const smoothed = await invoke<number[]>("get_smoothed", {
    freq: m.freq, magnitude: m.magnitude, config,
  });
  return { ...m, magnitude: smoothed };
}

// b140.14: `resampleOnLogGrid` moved to ./band-evaluator/grid.ts and
// re-imported above. Behaviour unchanged.

// b140.14.2: `appendNoiseFloorTail` and `autoRefLevel` moved to
// ./band-evaluator/extension.ts and re-imported above. Behaviour unchanged.

/** b141.7: cached entry point. The DSP pipeline lives in
 *  `evaluateBandFullImpl`; identical requests (band content + options) are
 *  served from the content-keyed LRU in ./cache.ts as a structuredClone. */
export async function evaluateBandFull(req: BandEvalRequest): Promise<BandEvalResult> {
  // 2026-09-05 audit: the key was read from the live store proxy at call
  // time while the pipeline re-read the proxy after every await — an edit
  // during a 1 s FIR evaluation stored NEW data under the OLD key, and Undo
  // then served that poisoned entry. Snapshot the band once, key and
  // compute from the snapshot. `measurement` keeps its identity (the cache
  // keys it by object id and the pipeline never mutates it).
  // untrack: this runs synchronously inside FrequencyPlot's render effect —
  // reading the proxy here would subscribe the effect to EVERY band field
  // and re-run it on each store write made during the render (b141.32
  // regression: WebContent spun at 100 %).
  const snap = untrack(() => snapshotBandRequest(req));
  return memoEval(bandRequestKey(snap), () => evaluateBandFullImpl(snap));
}

/** Plain-object copy of the DSP-relevant band fields; measurement by reference. */
export function snapshotBandRequest(req: BandEvalRequest): BandEvalRequest {
  const b = req.band;
  const band: BandState = {
    ...b,
    target: JSON.parse(JSON.stringify(b.target)),
    peqBands: JSON.parse(JSON.stringify(b.peqBands ?? [])),
    settings: b.settings ? JSON.parse(JSON.stringify(b.settings)) : b.settings,
    measurement: b.measurement,
    phaseTrims: b.phaseTrims?.map(t=>({...t})),
  };
  // b141.42: `freq` is copied too. The Σ IR/Step view passed a band's
  // measurement grid straight from the store — a SolidJS proxy array. It ends
  // up in the result, and the cache's structuredClone throws DataCloneError on
  // a proxy: every per-band evaluation failed and Σ IR/Step drew nothing,
  // except when the band tab had already cached a plain-array result.
  const freq = req.freq ? Array.from(req.freq) : req.freq;
  return { ...req, band, freq, fir: req.fir ? { ...req.fir } : req.fir };
}

async function evaluateBandFullImpl(req: BandEvalRequest): Promise<BandEvalResult> {
  const { band } = req;
  /** Export sample rate: Nyquist for every min-phase (Hilbert) reconstruction. */
  const evalSr = req.sampleRate ?? req.fir?.sampleRate ?? 48000;

  // 1. Measurement (with smoothing).
  let measurement: Measurement | null = null;
  // b141.103 (audit 3.8): smoothing is an SPL display aid. The IR/Step
  // views (band and Σ) and the FIR use the raw measurement — the band IR
  // used to follow the on-screen smoothing while Σ IR did not.
  let irMeasurement: Measurement | null = null;
  if (band.measurement) {
    const raw: Measurement = JSON.parse(JSON.stringify(band.measurement));
    measurement = await applyMeasurementSmoothing(raw, band.settings?.smoothing);
    irMeasurement = raw;
  }

  // 2 + 3. Pick freq grid + evaluate target. The standalone branch returns
  //        magnitude+phase along with the grid in a single Tauri round-trip
  //        — reuse it instead of calling evaluate_target a second time.
  const targetCurve = JSON.parse(JSON.stringify(band.target));
  // b140.2.1.3: refLevelOverride lets evaluateSum align every band's target
  // to a project-wide globalRef (max passband-avg across bands). When unset
  // we fall back to the per-band autoRefLevel as before.
  const refLevel = req.refLevelOverride !== undefined
    ? req.refLevelOverride
    : (measurement
        ? autoRefLevel(measurement.freq, measurement.magnitude, band.target.high_pass, band.target.low_pass)
        : (targetCurve.reference_level_db ?? 0));

  let freq: number[];
  let targetMag: number[] | null = null;
  let targetPhase: number[] | null = null;

  if (req.freq && req.freq.length > 0) {
    freq = req.freq;
    if (band.targetEnabled) {
      const response = await invoke<TargetResponse>("evaluate_target", { target: targetCurve, freq });
      targetMag = response.magnitude;
      targetPhase = await reconstructTargetPhase(freq, response.phase, band.target, evalSr);
    }
  } else if (measurement) {
    freq = measurement.freq;
    if (band.targetEnabled) {
      const curveWithRef = { ...targetCurve, reference_level_db: targetCurve.reference_level_db + refLevel };
      const response = await invoke<TargetResponse>("evaluate_target", { target: curveWithRef, freq });
      targetMag = response.magnitude;
      targetPhase = await reconstructTargetPhase(freq, response.phase, band.target, evalSr);
    }
  } else {
    // Standalone: one round-trip returns the grid + the response.
    const [standaloneFreq, response] = await invoke<[number[], TargetResponse]>(
      "evaluate_target_standalone",
      { target: targetCurve, nPoints: 512, fMin: 5, fMax: 40000 },
    );
    freq = standaloneFreq;
    if (band.targetEnabled) {
      targetMag = response.magnitude;
      targetPhase = await reconstructTargetPhase(freq, response.phase, band.target, evalSr);
    }
  }

  // 3b. b141.6 (audit): when the caller supplied its own grid AND a
  //     measurement exists on a different grid, resample the measurement
  //     onto `freq` — downstream corrected/measurement curves are combined
  //     index-wise with peq/cross-section evaluated on `freq`, and the
  //     result envelope declares `result.freq = req.freq`.
  if (req.freq && req.freq.length > 0 && measurement) {
    // b141.103 (audit 3.23): every bin, not length + endpoints — two grids
    // can share both and differ inside.
    const toGrid = (m: Measurement): Measurement => {
      const mf = m.freq;
      if (sameGridValues(mf, freq)) return m;
      return {
        ...m,
        freq: [...freq],
        magnitude: resampleOnLogGrid(mf, m.magnitude, freq),
        // b141.9: measurement phase is wrapped (±180) — shortest-arc interp.
        phase: m.phase
          ? interpPhaseOnGrid(mf, m.phase, freq, { logSpace: true, outside: "clamp", mag: m.magnitude }) as number[]
          : null,
      };
    };
    const smoothed = measurement !== irMeasurement;
    measurement = toGrid(measurement);
    irMeasurement = smoothed && irMeasurement ? toGrid(irMeasurement) : measurement;
  }

  // 4. PEQ contribution (mag + phase). PEQ phase is always min-phase
  //    physically (biquads); we ask Rust for the complex response so callers
  //    that previously used only peqMag pick up the correct phase too.
  const enabledPeq = (band.peqBands ?? []).filter((p: PeqBand) => p.enabled);
  // b141.5: biquads are NOT sample-rate independent (bilinear warp near
  // Nyquist) — every PEQ evaluation must run at the realization rate.
  const peqSampleRate = req.sampleRate ?? req.fir?.sampleRate ?? 48000;
  let peqMag: number[] = new Array(freq.length).fill(0);
  let peqPhase: number[] = new Array(freq.length).fill(0);
  // b141.68 (audit stage 2 P4): PEQ and the filter section are independent —
  // one round trip instead of two in a row.
  const [peqRes, xsRes] = await Promise.all([
    enabledPeq.length > 0
      ? invoke<[number[], number[]]>("compute_peq_complex", { freq, bands: enabledPeq, sampleRate: peqSampleRate })
      : Promise.resolve(null),
    band.targetEnabled
      ? filterSection(freq, band.target, peqSampleRate).catch((e): typeof FAILED => {
          console.error("[XS] filter section failed — no Corrected curve:", e);
          return FAILED;
        })
      : Promise.resolve(null),
  ]);
  const correctedFailed = xsRes === FAILED;
  if (peqRes) {
    peqMag = peqRes[0];
    peqPhase = peqRes[1];
  }

  // 5. Combined target + PEQ (what the listener experiences after correction).
  //    Only meaningful when a target curve exists — when targetEnabled=false
  //    the combined fields stay null (callers should fall back to peqMag/peqPhase
  //    directly if they want to render PEQ-only).
  let combinedTargetMag: number[] | null = null;
  let combinedTargetPhase: number[] | null = null;
  if (targetMag && targetPhase) {
    combinedTargetMag = targetMag.map((m, i) => m + peqMag[i]);
    combinedTargetPhase = targetPhase.map((p, i) => p + peqPhase[i] + trimDegrees(band.phaseTrims ?? [],freq[i]));
  }

  // 5b. b139.4c: cross-section (HP/LP filters as a standalone curve)
  //      — used to build the corrected response (measurement + PEQ + xs).
  let crossSectionMag: number[] | null = null;
  let crossSectionPhase: number[] | null = null;
  if (band.targetEnabled && xsRes && xsRes !== FAILED) {
    crossSectionMag = xsRes.mag;
    crossSectionPhase = xsRes.phase;
  }

  // 5c. Corrected = measurement + PEQ + cross-section. Phase goes through
  //      the same Gaussian/subsonic reconstructTargetPhase as target so all
  //      four (linear × subsonic) combinations behave identically — fixes
  //      the SPL bug where corrected phase = 0 for linear-Gaussian + subsonic.
  let correctedMag: number[] | null = null;
  let correctedPhase: number[] | null = null;
  if (measurement && !correctedFailed) {
    const c = await composeCorrected(freq, measurement.magnitude, measurement.phase ?? null, band, evalSr, {
      peq: { mag: peqMag, phase: peqPhase },
      section: crossSectionMag && crossSectionPhase ? { mag: crossSectionMag, phase: crossSectionPhase } : null,
    });
    correctedMag = c.mag;
    correctedPhase = c.phase;
  }

  // 6. Optional FIR. b139.4a: send PhaseMode::Composite, which lets Rust
  //    honour the user's linear-phase choice for the main filter while
  //    keeping any subsonic-protect contribution min-phase. Composite
  //    degenerates to LinearPhase / MinimumPhase when no subsonic is on,
  //    so this single path replaces the old isLin / demotion logic.
  //
  //    b139.5.3: FIR runs on its OWN log grid (5 Hz – 0.95·Nyquist since
  //    b141.40, ≥ 512 points) — independent of the measurement grid that drives the
  //    SPL display. The display grid is fine for "what the listener
  //    perceives" but truncates the FIR's HP rolloff (no bins below 20 Hz)
  //    and its anti-aliasing headroom (no bins above 20 kHz when
  //    sr ≥ 88.2 kHz). This is the same grid the legacy
  //    generateBandImpulse used.
  let fir: BandEvalResult["fir"];
  if (req.fir && band.targetEnabled) {
    // b141.70 (audit stage 2 A1/A2/A6): the whole band → FIR request runs in
    // Rust (`fir::band::generate_band_fir`): FIR grid, target, Gaussian /
    // subsonic Hilbert terms, noise tail, PEQ, routing, config, dispatch.
    // It used to be assembled here while the release gate drove a separate
    // Rust harness; now both run the same function, and the target travels
    // whole instead of field by field.
    const cfg = req.fir;
    const result = await invoke<{
      impulse: number[]; realized_mag: number[]; realized_phase: number[];
      taps: number; sample_rate: number; norm_db: number; causality: number;
      wav_delay_samples: number; ultrasonic_lp_hz?: number | null;
      route: "iir" | "cepstral"; peak_boost_db: number; freq: number[];
      dev_mag: number[]; dev_phase: number[]; warnings?: string[];
    }>("generate_band_fir", {
      target: targetCurve,
      peq: enabledPeq,
      settings: {
        taps: cfg.taps, sample_rate: cfg.sampleRate, window: cfg.window,
        max_boost_db: cfg.maxBoostDb, noise_floor_db: cfg.noiseFloorDb,
        iterations: cfg.iterations, freq_weighting: cfg.freqWeighting,
        narrowband_limit: cfg.narrowbandLimit, nb_smoothing_oct: cfg.nbSmoothingOct,
        nb_max_excess_db: cfg.nbMaxExcessDb,
      },
      ...(band.phaseTrims?.length ? {phaseTrims:band.phaseTrims} : {}),
      omitImpulse: cfg.omitImpulse ?? false,
    });
    // b140.6: realized_mag/phase come back on the FIR grid (5 Hz – Nyquist);
    // resample onto `freq` so every consumer gets FIR on the same grid as Model.
    const realizedMagOnFreq = resampleOnLogGrid(result.freq, result.realized_mag, freq);
    const realizedPhaseOnFreq = interpPhaseOnGrid(result.freq, result.realized_phase, freq, {logSpace:true, outside:"clamp"}) as number[];
    fir = {
      impulse: result.impulse,
      realizedMag: realizedMagOnFreq,
      realizedPhase: realizedPhaseOnFreq,
      taps: result.taps,
      sampleRate: result.sample_rate,
      normDb: result.norm_db,
      causality: result.causality,
      wavDelaySamples: result.wav_delay_samples,
      route: result.route,
      ultrasonicLpHz: result.ultrasonic_lp_hz ?? null,
      peakBoostDb: result.peak_boost_db,
      warnings: result.warnings ?? [],
      // b141.78: realized − requested, on the caller's grid (see fir::band).
      devMag: interpOnGrid(result.freq, result.dev_mag, freq, { logSpace: true, outside: "clamp" }) as number[],
      devPhase: interpPhaseOnGrid(result.freq, result.dev_phase, freq, { logSpace: true, outside: "clamp" }) as number[],
    };
  }

  // 7. Optional IR / step. b139.4c: structured by curve so callers can pick
  //     measurement / target / corrected independently.
  let ir: BandEvalResult["ir"];
  if (req.includeIr) {
    ir = {};
    const measurement = irMeasurement;
    // b141.38 (external audit): the IR grid ran to the MEASUREMENT Nyquist
    // while PEQ biquads are evaluated at the export rate. With a 96 kHz
    // measurement and a 48 kHz export, a biquad above its own Nyquist is
    // periodic — a 16.9 kHz +3 dB peak reappeared as +3 dB at 31.1 kHz on
    // IR/Step. The exported filter has nothing above the export Nyquist.
    const sr = Math.min(measurement?.sample_rate ?? 48000, evalSr);
    /** Raw-grid measurement IR: only when no target is available to extend
     *  with. `interp_single` holds |H(freq[0])| flat down to DC, so a
     *  measurement starting at 20 Hz gets a non-physical step plateau
     *  (2026-09-05 audit: 37 % of peak vs 0 % for the extended corrected). */
    const rawMeasurementIr = async (irOut: NonNullable<BandEvalResult["ir"]>) => {
      if (!measurement) return;
      try {
        const r = await invoke<ImpulseIpc>(
          "compute_impulse",
          {
            freq: measurement.freq,
            magnitude: measurement.magnitude,
            phase: measurement.phase ?? new Array(measurement.freq.length).fill(0),
            sampleRate: measurement.sample_rate ?? null,
          },
        );
        irOut.measurement = { time: irTime(r), impulse: r.impulse, step: r.step };
      } catch (e) {
        console.warn("[evaluateBandFull] measurement compute_impulse failed:", e);
      }
    };
    // b140.3.3 + b140.3.4: target and corrected IR on a wide standalone
    // grid (5 Hz – min(40 kHz, Nyquist·0.95)) instead of measurement.freq.
    // Target is a model — its impulse must reflect rolloff outside the
    // measurement range too, otherwise subsonic protect (active at HP/8 ≈
    // 5–80 Hz) and supersonic shaping vanish from the rendered IR.
    // Corrected reuses the same wide grid: measurement is extended via
    // target shape + Hilbert phase (computeExtension), then PEQ and
    // cross-section are recomputed on the wide grid before convolution.
    if (band.targetEnabled) {
      try {
        const irFMax = Math.min(40000, sr / 2 * 0.95);
        const irFreqRaw = buildLogGrid(512, 5, irFMax);
        // Without a measurement refLevel already IS reference_level_db, so the
        // level counts twice here. Harmless: compute_impulse normalises the
        // impulse and step to their peaks.
        const irTargetCurve = {
          ...JSON.parse(JSON.stringify(targetCurve)),
          reference_level_db: (targetCurve.reference_level_db ?? 0) + refLevel,
        };
        const irTargetResp = await invoke<TargetResponse>("evaluate_target", {
          target: irTargetCurve, freq: irFreqRaw,
        });
        const irTargetPhaseRaw = await reconstructTargetPhase(
          irFreqRaw, irTargetResp.phase, band.target, evalSr,
        );
        // b140.5: extend up to Nyquist with noise-floor tail to neutralise the
        // Rust constant-clamp on linear FFT bins above irFMax.
        const irExt = appendNoiseFloorTail(
          irFreqRaw, irTargetResp.magnitude, irTargetPhaseRaw, sr,
        );
        const irFreq = irExt.freq;
        const irTargetMag = irExt.mag;
        const irTargetPhase = irExt.phase;
        const r = await invoke<ImpulseIpc>(
          "compute_impulse",
          { freq: irFreq, magnitude: irTargetMag, phase: irTargetPhase, sampleRate: sr },
        );
        ir.target = { time: irTime(r), impulse: r.impulse, step: r.step };

        // b140.3.4: corrected IR on the same wide grid.
        if (measurement) {
          const extMeas = await computeExtension(
            measurement.freq, measurement.magnitude,
            measurement.phase ?? null, irFreq, irTargetMag, evalSr,
          );

          // Measurement IR on the SAME extended grid as corrected, so the two
          // Step curves are comparable (both roll off below freq[0]).
          try {
            const mr = await invoke<ImpulseIpc>(
              "compute_impulse",
              {
                freq: irFreq, magnitude: extMeas.mag,
                phase: extMeas.phase ?? new Array<number>(irFreq.length).fill(0),
                sampleRate: sr,
              },
            );
            ir.measurement = { time: irTime(mr), impulse: mr.impulse, step: mr.step };
          } catch (e) {
            console.warn("[evaluateBandFull] extended measurement compute_impulse failed:", e);
          }

          const irCorr = await composeCorrected(
            irFreq, extMeas.mag, extMeas.phase ?? new Array<number>(irFreq.length).fill(0), band, peqSampleRate,
          );
          const irCorrMag = irCorr.mag;
          const irCorrPhase = irCorr.phase!;
          const cr = await invoke<ImpulseIpc>(
            "compute_impulse",
            { freq: irFreq, magnitude: irCorrMag, phase: irCorrPhase, sampleRate: sr },
          );
          ir.corrected = { time: irTime(cr), impulse: cr.impulse, step: cr.step };
        }
      } catch (e) {
        console.warn("[evaluateBandFull] target/corrected IR pipeline failed:", e);
      }
    }
    if (!ir.measurement) await rawMeasurementIr(ir);
  }

  // 8. b140.3.2: extension block for the band view: what the measurement /
  //    corrected look like outside the native range. When the band has
  //    measurement + targetEnabled we evaluate target on a standard wide grid
  //    and extend both measurement and corrected via target shape + boundary
  //    offset (magnitude) and Hilbert reconstruction + boundary offsets
  //    (phase). The extension RULE is one (`computeExtension`), the calls are
  //    not: the IR block above and evaluateSum run it on their own grids.
  let extendedFreq: number[] | null = null;
  let nativeRange: [number, number] | null = null;
  let extendedMeasurementMag: number[] | null = null;
  let extendedMeasurementPhase: number[] | null = null;
  let extendedCorrectedMag: number[] | null = null;
  let extendedCorrectedPhase: number[] | null = null;

  if (measurement && band.targetEnabled) {
    extendedFreq = buildLogGrid(512, F_MIN_WORK, F_MAX_WORK);
    nativeRange = [measurement.freq[0], measurement.freq[measurement.freq.length - 1]];

    // Target on extendedFreq for extension shape — mirrors the level
    // adjustment of the measurement-grid target eval above. refLevel changes
    // nothing here: the boundary offset in computeExtension cancels any
    // constant level of the target.
    const tgtCurveExt = { ...targetCurve, reference_level_db: targetCurve.reference_level_db + refLevel };
    const tgtRespExt = await invoke<TargetResponse>("evaluate_target", {
      target: tgtCurveExt, freq: extendedFreq,
    });
    const tgtMagExt = tgtRespExt.magnitude;

    const measExt = await computeExtension(
      measurement.freq, measurement.magnitude,
      measurement.phase ?? null, extendedFreq, tgtMagExt, evalSr,
    );
    extendedMeasurementMag = measExt.mag;
    extendedMeasurementPhase = measExt.phase;

    if (correctedMag) {
      const corrExt = await computeExtension(
        measurement.freq, correctedMag, correctedPhase ?? null,
        extendedFreq, tgtMagExt, evalSr,
      );
      extendedCorrectedMag = corrExt.mag;
      extendedCorrectedPhase = corrExt.phase;
    }
  }

  return {
    freq,
    measurementMag: measurement ? measurement.magnitude : null,
    measurementPhase: measurement ? measurement.phase ?? null : null,
    targetMag,
    targetPhase,
    peqMag,
    peqPhase,
    combinedTargetMag,
    combinedTargetPhase,
    crossSectionMag,
    crossSectionPhase,
    correctedMag,
    correctedPhase,
    correctedFailed,
    refLevel,
    extendedFreq,
    nativeRange,
    extendedMeasurementMag,
    extendedMeasurementPhase,
    extendedCorrectedMag,
    extendedCorrectedPhase,
    fir,
    ir,
  };
}
