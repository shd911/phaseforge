// b141.104 (audit 2026-10-23, section 4): pure display rules of the plot
// (FrequencyPlot.tsx) — one home each, unit-tested, instead of inline copies
// in the render functions.

import type { PeqBand } from "./types";
import type { FreqSnapshot } from "../stores/bands";
import { alignmentPhaseDeg } from "./types";
import { unwrapDegrees } from "./plot-helpers";
import { bulkDelaySeconds, shortestPhaseDelta } from "./band-evaluator/grid";

// ---------------------------------------------------------------------------
// Polarity
// ---------------------------------------------------------------------------

/** Phase (degrees) of a band as it plays: an inverted band (NOR/INV) is
 *  +180°. The single rule for every phase curve of the band — target,
 *  corrected, FIR, corrected through the FIR, in band view and in Σ —
 *  the same flip the WAV (b141.100), Export and IR/Step apply. Nulls (wrap
 *  gaps) stay null; the caller wraps. The measurement is never flipped. */
export function polarityPhase<T extends number | null>(phase: readonly T[], inverted: boolean): T[] {
  if (!inverted) return phase as T[];
  return phase.map((v) => (v == null ? v : ((v as number) + 180) as T));
}

/** b141.154: a band's phase as it enters a coherent Σ — polarity and the
 *  alignment delay (`alignmentPhaseDeg`, positive = plays later), the same
 *  rotation `coherentSum` applies. Unwrapped; the caller wraps. */
export function phaseEnteringSum(freq: readonly number[], phase: readonly number[], inverted: boolean, delaySec: number): number[] {
  return phase.map((v, k) => v + (inverted ? 180 : 0) + alignmentPhaseDeg(freq[k], delaySec));
}

/** Time-domain counterpart of `polarityPhase`: impulse/step negated. */
export function polarityAmplitude(values: readonly number[], inverted: boolean): number[] {
  return inverted ? values.map((v) => -v) : (values as number[]);
}

// ---------------------------------------------------------------------------
// PEQ handle
// ---------------------------------------------------------------------------

/** Level of a PEQ filter's OWN response at its own frequency, relative to
 *  its 0 dB baseline — where its drag handle sits. RBJ peaking: the full
 *  gain; RBJ shelves: exactly half of it (A = 10^(g/40) at w0, for any Q). */
export function peqHandleDb(pb: Pick<PeqBand, "gain_db" | "filter_type">): number {
  return pb.filter_type === "Peaking" ? pb.gain_db : pb.gain_db / 2;
}

/** Whether a canvas point lies inside the plot area (uPlot's bbox, canvas
 *  pixels). Handles of filters outside the zoomed range are not drawn. */
export function pointInBox(
  x: number, y: number, box: { left: number; top: number; width: number; height: number },
): boolean {
  return isFinite(x) && isFinite(y)
    && x >= box.left && x <= box.left + box.width
    && y >= box.top && y <= box.top + box.height;
}

export const PEQ_DRAG_GAIN_LIMIT_DB = 24;

/** Gain after dragging the handle by `dyDb` (cursor Y now − at mousedown,
 *  in dB on the plot). The handle follows the cursor — a shelf's gain moves
 *  twice as fast because its handle sits at half the gain — and nothing
 *  jumps at the first move, wherever inside the hit radius it was grabbed. */
export function peqGainAfterDrag(
  startGainDb: number, dyDb: number, filterType: PeqBand["filter_type"],
): number {
  const k = filterType === "Peaking" ? 1 : 2;
  const g = startGainDb + k * dyDb;
  return Math.max(-PEQ_DRAG_GAIN_LIMIT_DB, Math.min(PEQ_DRAG_GAIN_LIMIT_DB, g));
}

// ---------------------------------------------------------------------------
// Y fit
// ---------------------------------------------------------------------------

export interface FitSeries {
  values: readonly (number | null)[];
  visible: boolean;
}

function visibleExtent(series: readonly FitSeries[], floor: number): { min: number; max: number } | null {
  let min = Infinity, max = -Infinity;
  for (const s of series) {
    if (!s.visible) continue;
    for (const v of s.values) {
      if (v == null || !isFinite(v) || v <= floor) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  return isFinite(min) ? { min, max } : null;
}

/** SPL / Σ magnitude fit over the VISIBLE curves: 0 dB at 20 % from the top,
 *  bottom at the data minimum (5 dB steps, ≥ 20 dB below 0) — and the top
 *  raised to keep the highest visible point on screen (a +8 dB hump used to
 *  be cut at +5). Hidden curves (Σ: every band's target, default off) no
 *  longer stretch the range to −150 dB. */
export function fitMagRange(series: readonly FitSeries[]): { min: number; max: number } {
  const data = visibleExtent(series, -200);
  const ext = data ?? { min: -100, max: 100 };
  const lowStep = Math.floor(ext.min / 5) * 5;
  const range = Math.max(20, -lowStep);
  const min = -range;
  let max = range * 0.25;
  // b141.104: the old fit ignored the data maximum entirely.
  const peakTop = Math.ceil((ext.max + 1) / 5) * 5;
  if (data && peakTop > max) max = peakTop;
  return { min, max };
}

/** Export tab magnitude fit (Model / FIR): data span + 10 % (≥ 2 dB). */
export function fitExportMagRange(series: readonly FitSeries[]): { min: number; max: number } | null {
  const ext = visibleExtent(series, -190);
  if (!ext) return null;
  const pad = Math.max(2, (ext.max - ext.min) * 0.1);
  return { min: ext.min - pad, max: ext.max + pad };
}

// ---------------------------------------------------------------------------
// Group delay of a coherent sum
// ---------------------------------------------------------------------------

/** Phase slope (deg/Hz) of one wrapped phase curve, robust to a large bulk
 *  delay: the band's own delay (time of flight) is removed before
 *  unwrapping and added back to the slope, so a 3 ms band on a 512-point
 *  log grid no longer aliases above ~10 kHz. */
export function phaseSlopeDegPerHz(
  freq: readonly number[], phase: readonly number[], mag: readonly number[],
): number[] {
  const tau = bulkDelaySeconds(freq, phase, mag);
  const resid = phase.map((p, i) => shortestPhaseDelta((p ?? 0) + 360 * freq[i] * tau));
  const un = unwrapDegrees(resid);
  return centralDiff(freq, un).map((d) => d - 360 * tau);
}

function centralDiff(freq: readonly number[], y: readonly number[]): number[] {
  const n = freq.length;
  const out = new Array<number>(n).fill(0);
  if (n < 2) return out;
  for (let i = 0; i < n; i++) {
    const a = i === 0 ? 0 : i - 1;
    const b = i === n - 1 ? n - 1 : i + 1;
    const df = freq[b] - freq[a];
    out[i] = df > 0 ? (y[b] - y[a]) / df : 0;
  }
  return out;
}

export interface GdPart {
  /** dB on `freq`. */
  mag: readonly number[];
  /** Wrapped phase, degrees, WITHOUT polarity and alignment delay. */
  phase: readonly number[];
  sign: 1 | -1;
  /** Alignment delay, s (positive = later). */
  delay: number;
}

/** Group delay (ms) of Σ_k sign_k·|H_k|·e^{j(φ_k − 360·f·τ_k)} computed
 *  from the derivative of the complex sum, not by differentiating its
 *  wrapped phase: GD = −Im(Σ'·conj Σ) / (2π|Σ|²). Each band's phase slope
 *  is taken with its bulk delay removed and the alignment delay enters
 *  analytically, so nothing aliases however coarse the grid is at HF
 *  (b141.104, audit 4.7: on the 512-point Σ grid 3 ms of alignment delay
 *  read > 10 % wrong above 12.3 kHz). NaN where the sum cancels. */
export function sumGroupDelayMs(freq: readonly number[], parts: readonly (GdPart | null)[]): number[] {
  const n = freq.length;
  const sRe = new Float64Array(n), sIm = new Float64Array(n);
  const dRe = new Float64Array(n), dIm = new Float64Array(n);
  let peak = 0;
  for (const p of parts) {
    if (!p) continue;
    const phSlope = phaseSlopeDegPerHz(freq, p.phase, p.mag);
    const magSlope = centralDiff(freq, p.mag.map((m) => (isFinite(m) ? m : -200)));
    for (let j = 0; j < n; j++) {
      const m = p.mag[j];
      if (!isFinite(m) || m <= -200) continue;
      const a = p.sign * Math.pow(10, m / 20);
      const thDeg = (p.phase[j] ?? 0) + alignmentPhaseDeg(freq[j], p.delay);
      const th = (thDeg - 360 * Math.round(thDeg / 360)) * Math.PI / 180;
      const thSlope = phSlope[j] * Math.PI / 180 - 2 * Math.PI * p.delay; // rad/Hz
      const aSlope = a * (Math.LN10 / 20) * magSlope[j];
      const c = Math.cos(th), s = Math.sin(th);
      sRe[j] += a * c; sIm[j] += a * s;
      dRe[j] += aSlope * c - a * thSlope * s;
      dIm[j] += aSlope * s + a * thSlope * c;
      if (Math.abs(a) > peak) peak = Math.abs(a);
    }
  }
  const floor = (peak * 1e-6) ** 2;
  const out = new Array<number>(n);
  for (let j = 0; j < n; j++) {
    const den = sRe[j] * sRe[j] + sIm[j] * sIm[j];
    if (!(den > floor)) { out[j] = NaN; continue; }
    const dTh = (dIm[j] * sRe[j] - dRe[j] * sIm[j]) / den; // rad/Hz
    out[j] = -dTh / (2 * Math.PI) * 1000;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Σ phase HF reference delay & stopband phase masking (b142)
// ---------------------------------------------------------------------------

/** Shift a wrapped or unwrapped phase array (degrees) by a reference time
 *  `refDelaySec` (+360·f·τ), reduced modulo 360° into (−180, 180] per bin.
 *  Because wrap360(wrap360(θ) + Δ) === wrap360(θ + Δ), this recovers the exact
 *  delay-compensated phase angle on every bin without unwrapping or HF grid
 *  aliasing — even when `refDelaySec` is several milliseconds on a 512-point
 *  log grid. */
export function shiftPhaseByRefDelay(
  freq: readonly number[],
  phase: readonly number[],
  refDelaySec: number,
): number[] {
  if (Math.abs(refDelaySec) < 1e-9) return phase.slice();
  return phase.map((p, j) => shortestPhaseDelta((p ?? 0) + 360 * freq[j] * refDelaySec));
}

/** Hide per-band phase in deep stopband (more than `maxDropDb` below that
 *  band's own peak level) on the Σ chart so a rolled-off woofer/mid at −80 dB
 *  does not draw irrelevant phase wraps across the 2–30 kHz HF region. */
export function maskStopbandPhase(
  mag: readonly number[],
  wrappedPhase: readonly (number | null)[],
  maxDropDb = 45,
): (number | null)[] {
  let peakDb = -Infinity;
  for (const m of mag) {
    if (Number.isFinite(m) && m > peakDb) peakDb = m;
  }
  if (!Number.isFinite(peakDb) || peakDb <= -190) return wrappedPhase.slice();
  const floorDb = peakDb - maxDropDb;
  return wrappedPhase.map((ph, j) => {
    const m = mag[j];
    return ph != null && Number.isFinite(m) && m >= floorDb ? ph : null;
  });
}

function weightedMedian(samples: { val: number; weight: number }[]): number {
  if (samples.length === 0) return 0;
  const sorted = samples.slice().sort((a, b) => a.val - b.val);
  let totalW = 0;
  for (const s of sorted) totalW += s.weight;
  if (!(totalW > 0)) return sorted[sorted.length >> 1].val;
  let acc = 0;
  const half = totalW * 0.5;
  for (const s of sorted) {
    acc += s.weight;
    if (acc >= half) return s.val;
  }
  return sorted[sorted.length - 1].val;
}

/** Automatic HF arrival reference delay (seconds) for the Σ SPL+Phase display.
 *
 *  Causal convolver delays (`alignmentDelay ≥ 0`) anchor t = 0 at the latest
 *  driver (typically the woofer), putting +1..3 ms on the tweeter; unremoved
 *  measurement time-of-flight adds more. Without shifting the display origin
 *  to the HF acoustic arrival, Σ phase wraps every 1/τ Hz (15–50 vertical
 *  sawtooth lines across 2–20 kHz, and null-erased above ~18 kHz).
 *
 *  Uses the Δf-weighted median of the alias-free `sumGroupDelayMs` over the
 *  HF passband (above the highest crossover, up to 18 kHz), which minimizes
 *  total linear-frequency phase drift ∫|GD(f) − τ_ref| df across HF while
 *  rejecting narrow diffraction notches. */
export function sumHfRefDelaySeconds(
  freq: readonly number[],
  parts: readonly (GdPart | null)[],
  highestHpHz = 0,
): number {
  const n = freq.length;
  if (n < 2) return 0;
  const gdMs = sumGroupDelayMs(freq, parts);

  // Coherent sum magnitude (dB) to restrict estimation to active passband bins
  const sumMag = new Float64Array(n);
  let peakDb = -Infinity;
  for (let j = 0; j < n; j++) {
    let re = 0, im = 0;
    for (const p of parts) {
      if (!p) continue;
      const m = p.mag[j];
      if (!Number.isFinite(m) || m <= -200) continue;
      const a = p.sign * Math.pow(10, m / 20);
      const thDeg = (p.phase[j] ?? 0) + alignmentPhaseDeg(freq[j], p.delay);
      const th = (thDeg - 360 * Math.round(thDeg / 360)) * Math.PI / 180;
      re += a * Math.cos(th);
      im += a * Math.sin(th);
    }
    const amp = Math.hypot(re, im);
    const db = amp > 1e-12 ? 20 * Math.log10(amp) : -200;
    sumMag[j] = db;
    if (freq[j] >= 20 && freq[j] <= 20000 && db > peakDb) peakDb = db;
  }
  if (!Number.isFinite(peakDb)) {
    for (let j = 0; j < n; j++) if (sumMag[j] > peakDb) peakDb = sumMag[j];
  }
  if (!Number.isFinite(peakDb) || peakDb <= -180) return 0;

  const activeThreshold = peakDb - 12;
  const dfAt = (j: number) => Math.max(1e-6, j > 0 ? freq[j] - freq[j - 1] : freq[1] - freq[0]);
  const collect = (fLo: number, fHi: number) => {
    const out: { val: number; weight: number }[] = [];
    for (let j = 0; j < n; j++) {
      const f = freq[j];
      const gd = gdMs[j];
      if (f >= fLo && f <= fHi && sumMag[j] >= activeThreshold && Number.isFinite(gd)) {
        out.push({ val: gd, weight: dfAt(j) });
      }
    }
    return out;
  };

  const xoFloor = Math.max(2000, highestHpHz * 1.4);
  // Prefer 4..18 kHz (well clear of midrange crossover GD tails and >18 kHz tweeter breakup)
  let samples = xoFloor <= 16000 ? collect(Math.max(4000, xoFloor), 18000) : [];
  if (samples.length < 8 && xoFloor < 18000) {
    samples = collect(xoFloor, 18000);
  }
  if (samples.length < 6) {
    const allActive = collect(0, Infinity);
    if (allActive.length === 0) return 0;
    const start = Math.floor(allActive.length * 0.65);
    samples = allActive.slice(start);
  }
  const refSec = weightedMedian(samples) / 1000;
  return Math.abs(refSec) < 1e-9 ? 0 : refSec;
}

// ---------------------------------------------------------------------------
// Band SPL+Phase (АЧХ) WYSIWYG snapshot capture (b142)
// ---------------------------------------------------------------------------

const FREQ_SNAP_CATEGORIES = [
  { category: "corrected", key: "Corr" },
  { category: "corrfir", key: "FIR\u00D7Meas" },
  { category: "fir", key: "FIR" },
  { category: "peq", key: "PEQ" },
  { category: "target", key: "Tgt" },
  { category: "measurement", key: "Meas" },
] as const;

export interface FreqSnapLegendItem {
  label: string;
  visible: boolean;
  seriesIdx: number;
  category: string;
}

export type FreqSnapshotItem = FreqSnapshot;

function mergeVisibleSeriesBins(
  n: number,
  entries: readonly FreqSnapLegendItem[],
  chartData: readonly (ArrayLike<number | null | undefined> | undefined)[],
): { values: (number | null)[]; hasData: boolean } {
  if (entries.length === 0) return { values: [], hasData: false };
  const out = new Array<number | null>(n).fill(null);
  let hasData = false;
  for (let j = 0; j < n; j++) {
    for (const e of entries) {
      const v = chartData[e.seriesIdx]?.[j];
      if (v != null && Number.isFinite(v)) {
        out[j] = v;
        hasData = true;
        break;
      }
    }
  }
  return { values: hasData ? out : [], hasData };
}

/** Capture all currently visible band SPL+Phase (`АЧХ`) curves directly from
 *  live `chart.data` (WYSIWYG `dBr` and `°`), supporting all 6 live categories
 *  (`corrected`, `corrfir`, `fir`, `peq`, `target`, `measurement`) and merging
 *  native + `(ext)` segments bin-by-bin. Existing `"snapshot"` entries are not
 *  re-captured. Returns `null` when no live curve is visible or `freq` is empty. */
export function captureFreqSnapshotsFromChart(
  chartData: readonly (ArrayLike<number | null | undefined> | undefined)[],
  legend: readonly FreqSnapLegendItem[],
  existing: readonly FreqSnapshotItem[],
  palette: readonly string[],
): FreqSnapshotItem[] | null {
  const rawFreq = chartData[0];
  if (!rawFreq || rawFreq.length === 0 || palette.length === 0) return null;
  const n = rawFreq.length;
  const freq = new Array<number>(n);
  for (let j = 0; j < n; j++) {
    const f = rawFreq[j];
    if (f == null || !Number.isFinite(f)) return null;
    freq[j] = f;
  }

  const isPhase = (lbl: string) => lbl.endsWith("\u00B0");
  const captured: { key: string; mag: (number | null)[]; phase: (number | null)[] }[] = [];

  for (const { category, key } of FREQ_SNAP_CATEGORIES) {
    const magEntries = legend.filter((e) => e.visible && e.category === category && !isPhase(e.label));
    const phEntries = legend.filter((e) => e.visible && e.category === category && isPhase(e.label));
    const mag = mergeVisibleSeriesBins(n, magEntries, chartData);
    const phase = mergeVisibleSeriesBins(n, phEntries, chartData);
    if (mag.hasData || phase.hasData) {
      captured.push({ key, mag: mag.values, phase: phase.values });
    }
  }

  if (captured.length === 0) return null;

  let maxNum = 0;
  for (const s of existing) {
    const m = s.label.match(/^Snap (\d+)/);
    if (m) maxNum = Math.max(maxNum, Number(m[1]));
  }
  const nextNum = maxNum + 1;
  const color = palette[(nextNum - 1) % palette.length];
  const baseLabel = `Snap ${nextNum}`;
  const needSuffix = captured.length > 1;

  const newSnaps: FreqSnapshotItem[] = [...existing];
  for (const c of captured) {
    newSnaps.push({
      label: needSuffix ? `${baseLabel} ${c.key}` : baseLabel,
      freq: [...freq],
      mag: c.mag,
      phase: c.phase,
      color,
      alreadyNormalized: true,
    });
  }
  return newSnaps;
}
