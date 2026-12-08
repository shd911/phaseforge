// Plot helpers — shared utilities for unified plot
import type { SmoothingMode } from "../stores/bands";
import type { FilterConfig } from "./types";

/**
 * Unwrap a phase array (in degrees) so adjacent samples differ by < 180°.
 * Needed when adding wrapped PEQ/XO phase to unwrapped measurement phase.
 */
export function unwrapDegrees(ph: number[]): number[] {
  if (ph.length === 0) return ph;
  const out = [ph[0]];
  let offset = 0;
  for (let i = 1; i < ph.length; i++) {
    let d = ph[i] - ph[i - 1];
    while (d > 180) { offset -= 360; d -= 360; }
    while (d < -180) { offset += 360; d += 360; }
    out.push(ph[i] + offset);
  }
  return out;
}

// --- Gaussian min-phase helpers ---

/** Check if a filter is Gaussian with min-phase (not linear-phase) */
export function isGaussianMinPhase(f: FilterConfig | null | undefined): boolean {
  return !!f && f.filter_type === "Gaussian" && !f.linear_phase;
}

/** Compute Gaussian LP magnitude in dB for a frequency array.
 *  H_LP(f) = exp(-ln(2) * (f/fc)^(2M)), converted to dB. */
function gaussianLpMagDb(freq: number[], fc: number, m: number): number[] {
  const ln2 = Math.LN2;
  return freq.map(f => {
    if (f <= 0) return 0;
    const ratio = f / fc;
    const lin = Math.exp(-ln2 * Math.pow(ratio, 2 * m));
    return lin > 1e-20 ? 20 * Math.log10(lin) : -400;
  });
}

/** Compute individual Gaussian filter magnitude in dB (HP or LP). */
export function gaussianFilterMagDb(freq: number[], f: FilterConfig, isLowPass: boolean): number[] {
  const fc = f.freq_hz;
  const m = f.shape ?? 1.0;
  return isLowPass ? gaussianLpMagDb(freq, fc, m) : gaussianHpMagDb(freq, fc, m);
}

/** Magnitude (dB) of a single nested crossover section (Linkwitz-Riley or
 *  Gaussian, matching Rust `target::filter_lp_response` / `filter_hp_response`). */
export function nestedSectionMagDb(freq: number[], cfg: FilterConfig, isLowPass: boolean): number[] {
  if (cfg.filter_type === "Gaussian") {
    return gaussianFilterMagDb(freq, cfg, isLowPass);
  }
  const fc = cfg.freq_hz;
  const exp = 2 * Math.max(1, cfg.order);
  return freq.map((f) => {
    if (f <= 0 || fc <= 0) return isLowPass ? 0 : -400;
    const ratio = isLowPass ? f / fc : fc / f;
    const lin = 1 / (1 + Math.pow(ratio, exp));
    return lin > 1e-20 ? 20 * Math.log10(lin) : -400;
  });
}

/** Combined magnitude response (dB, anchored at `referenceLevelDb`) of all
 *  active nested crossover sections on a band's linear-phase HP/LP. Returns
 *  `null` when the band carries no active nested sections. */
export function bandNestedOverlayMagDb(
  freq: number[],
  highPass: FilterConfig | null | undefined,
  lowPass: FilterConfig | null | undefined,
  referenceLevelDb = 0,
): { mag: number[]; summary: string } | null {
  const hpNested = highPass?.linear_phase && highPass.nested?.length ? highPass.nested : [];
  const lpNested = lowPass?.linear_phase && lowPass.nested?.length ? lowPass.nested : [];
  if (hpNested.length === 0 && lpNested.length === 0) return null;
  const out = new Array<number>(freq.length).fill(referenceLevelDb);
  const parts: string[] = [];
  for (const n of hpNested) {
    const m = nestedSectionMagDb(freq, n, false);
    for (let i = 0; i < freq.length; i++) out[i] += m[i];
    parts.push(`HP ${Math.round(n.freq_hz)}`);
  }
  for (const n of lpNested) {
    const m = nestedSectionMagDb(freq, n, true);
    for (let i = 0; i < freq.length; i++) out[i] += m[i];
    parts.push(`LP ${Math.round(n.freq_hz)}`);
  }
  return { mag: out, summary: parts.join(" + ") };
}

/** Butterworth 8th-order HP magnitude (dB) for the b138 subsonic filter.
 *  Mirrors Rust target::apply_filter exactly: ratio=(fc/f)^16, |H|=sqrt(1/(1+ratio)). */
export function subsonicMagDb(freq: number[], cutoffHz: number): number[] {
  return freq.map((f) => {
    if (f <= 0) return -400;
    const ratio = Math.pow(cutoffHz / f, 16);
    const lin = Math.sqrt(1 / (1 + ratio));
    return lin > 1e-20 ? 20 * Math.log10(lin) : -400;
  });
}

/** Compute Gaussian HP magnitude in dB: HP = 1 - LP. */
function gaussianHpMagDb(freq: number[], fc: number, m: number): number[] {
  const ln2 = Math.LN2;
  return freq.map(f => {
    if (f <= 0) return -400;
    const ratio = f / fc;
    const lpLin = Math.exp(-ln2 * Math.pow(ratio, 2 * m));
    const hpLin = 1 - lpLin;
    return hpLin > 1e-20 ? 20 * Math.log10(hpLin) : -400;
  });
}

// --- Color constants ---
export const SUM_TARGET_COLOR = "#FFD700";
export const SUM_TARGET_PHASE_COLOR = "#B8960A";
export const SUM_CORRECTED_COLOR = "#FFFFFF";    // white — VituixCAD convention: sum = white
export const SUM_MEAS_COLOR = "#FFFFFF";          // white
export const FREQ_SNAP_COLORS = ["#A78BFA", "#F472B6", "#22D3EE", "#FBBF24", "#34D399", "#FB923C"];

// --- Curve type colors ---
export const PEQ_COLOR = "#FF9F43";
export const PEQ_HOVER_COLOR = "#FFA726";
export const PEQ_DRAG_COLOR = "#FFC107";
export const PEQ_BASE_COLOR = "#FF9800";
export const FIR_COLOR = "#38BDF8";
export const CORRECTED_COLOR = "#22C55E";
export const MEAS_DEFAULT_COLOR = "#4A9EFF";

// --- Status thresholds use CSS vars, but fallback for canvas ---
/** b141.39: frequency range a log-X chart (SPL, Export, GD) keeps across a
 *  rebuild. Export and GD used to hard-code the working range on every
 *  rebuild, so changing taps, rate, window or any band parameter snapped the
 *  user's zoom back to 20 Hz–30 kHz. A range saved from a linear time chart
 *  (IR/Step, ms, may be ≤ 0) is not a frequency range and is ignored. */
export function keptLogXRange(
  savedMin: number | null, savedMax: number | null, fallbackMin: number, fallbackMax: number,
): { min: number; max: number } {
  if (savedMin != null && savedMax != null && savedMin > 0 && savedMax > savedMin) {
    return { min: savedMin, max: savedMax };
  }
  return { min: fallbackMin, max: fallbackMax };
}

export const STATUS_GOOD = "#22C55E";
export const STATUS_WARN = "#FFD700";
export const STATUS_BAD = "#EF4444";

// --- Default IR/GD colors (single-band mode) ---
export const DEFAULT_IR_COLORS = {
  measIr: "#4A9EFF", measStep: "#4A9EFF80",
  targetIr: "#FFD700", targetStep: "#F59E0B",
  corrIr: "#22C55E", corrStep: "#22C55E80"
};
export const DEFAULT_GD_COLORS = {
  meas: "#F59E0B", target: "#FFD700", corr: "#22C55E"
};
export const DEFAULT_EXPORT_COLORS = {
  model: "#FF9F43", fir: "#38BDF8",
  modelPhase: "#9b8060", firPhase: "#1a6e8a"
};

// --- HSL color utilities ---
function hexToHsl(hex: string): [number, number, number] {
  const r = parseInt(hex.slice(1, 3), 16) / 255;
  const g = parseInt(hex.slice(3, 5), 16) / 255;
  const b = parseInt(hex.slice(5, 7), 16) / 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  let h = 0, s = 0;
  const l = (max + min) / 2;
  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) / 6;
    else if (max === g) h = ((b - r) / d + 2) / 6;
    else h = ((r - g) / d + 4) / 6;
  }
  return [h * 360, s * 100, l * 100];
}

function hslToHex(h: number, s: number, l: number): string {
  h /= 360; s /= 100; l /= 100;
  const hue2rgb = (p: number, q: number, t: number) => {
    if (t < 0) t += 1; if (t > 1) t -= 1;
    if (t < 1/6) return p + (q - p) * 6 * t;
    if (t < 1/2) return q;
    if (t < 2/3) return p + (q - p) * (2/3 - t) * 6;
    return p;
  };
  let r: number, g: number, b: number;
  if (s === 0) { r = g = b = l; } else {
    const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
    const p = 2 * l - q;
    r = hue2rgb(p, q, h + 1/3);
    g = hue2rgb(p, q, h);
    b = hue2rgb(p, q, h - 1/3);
  }
  const toHex = (v: number) => Math.round(v * 255).toString(16).padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

/** Derive measurement (muted), target (pastel), corrected (vivid) from base color */
export function bandColorFamily(baseHex: string) {
  const [h] = hexToHsl(baseHex);
  return {
    meas:           hslToHex(h, 30, 45) + "A0",
    measPhase:      hslToHex(h, 20, 35) + "70",
    target:         hslToHex(h, 25, 78),
    targetPhase:    hslToHex(h, 20, 65),
    corrected:      hslToHex(h, 100, 60),
    correctedPhase: hslToHex(h, 80, 42),
  };
}

// --- Smoothing config ---
export function smoothingConfig(mode: SmoothingMode): { variable: boolean; fixed_fraction: number | null } {
  if (mode === "var") return { variable: true, fixed_fraction: null };
  const fractions: Record<string, number> = { "1/3": 1/3, "1/6": 1/6, "1/12": 1/12, "1/24": 1/24 };
  return { variable: false, fixed_fraction: fractions[mode] ?? 1/6 };
}

// --- Phase wrapping (returns new array, does NOT mutate input) ---
//
// b140.15.11: also inserts `null` on bins where the wrapped value
// crosses the ±180° boundary relative to the previous bin. uPlot would
// otherwise draw a straight line from -178° to +178° through 0°,
// rendering as a single ~180° downward "spike" that visually mimics
// a DSP glitch (user-reported 2026-05-25 — see
// tests/sum_3band_lr4_no_meas.rs for the diagnostic that proved the
// underlying math is wrap-clean). Setting the post-wrap value to null
// breaks the line cleanly; uPlot resumes the trace at the next sample.
// One datapoint per wrap is hidden — acceptable trade-off vs the
// visual artifact.
export function wrapPhase(phase: number[]): (number | null)[] {
  const out: (number | null)[] = new Array(phase.length);
  for (let i = 0; i < phase.length; i++) {
    let w = phase[i] % 360;
    if (w > 180) w -= 360;
    else if (w < -180) w += 360;
    out[i] = w;
  }
  // Mark BOTH bins adjacent to a wrap as null. Single-side null left a
  // visible "stub" of the pre-wrap value at the chart edge; pairing it
  // produces a clean 2-bin gap that visually reads as a wrap, not as
  // missing data. (b140.15.11.1 follow-up to user-reported render
  // artifact at ±180° boundary.)
  const wrapIdx: number[] = [];
  for (let i = 1; i < out.length; i++) {
    const a = out[i - 1];
    const b = out[i];
    if (a !== null && b !== null && Math.abs(b - a) > 180) {
      wrapIdx.push(i);
    }
  }
  for (const i of wrapIdx) {
    out[i] = null;
    if (i - 1 >= 0) out[i - 1] = null;
  }
  return out;
}

// --- Frequency axis labels ---

/** b141.44: frequency always labelled on a log-frequency axis when visible. */
export const PINNED_FREQ_LABEL_HZ = 20_000;
/** Approximate label metrics for the axis font (for overlap checks). */
const LABEL_CHAR_PX = 7;
const LABEL_GAP_PX = 8;

/** "20k", "1.5k", "300", "20" — the one tick format for frequency axes. */
export function fmtFreqTick(v: number): string {
  if (v >= 1000) return `${Number((v / 1000).toFixed(2))}k`;
  return String(Number(v.toFixed(v < 10 ? 1 : 0)));
}

/** b141.45: tick positions on round frequencies only. uPlot's log splits start
 *  from the scale minimum, so after a scroll or zoom they landed on values
 *  like 284.8, 1.085k, 3.255k. Here: m·10ⁿ for m = 1..9 inside [min, max];
 *  when that leaves fewer than three (deep zoom), a round linear step
 *  (19.6k, 19.7k …). */
export function niceFreqSplits(min: number, max: number): number[] {
  if (!(min > 0) || !(max > min)) return [];
  const coarse: number[] = [];
  for (let e = Math.floor(Math.log10(min)); e <= Math.floor(Math.log10(max)); e++) {
    const dec = Math.pow(10, e);
    for (let m = 1; m <= 9; m++) {
      const v = m * dec;
      if (v >= min && v <= max) coarse.push(v);
    }
  }
  if (coarse.length >= 3) return coarse;
  // Deep zoom: a round linear step (…, 100, 200, 500 Hz) with at most 12 ticks.
  const base = Math.pow(10, Math.floor(Math.log10(max - min)));
  for (const step of [base / 10, base / 5, base / 2, base]) {
    const first = Math.ceil(min / step) * step;
    const n = Math.floor((max - first) / step + 1e-9) + 1;
    if (n <= 12) {
      return Array.from({ length: Math.max(0, n) }, (_, k) => Math.round((first + k * step) * 1e6) / 1e6);
    }
  }
  return coarse;
}

/** Which splits get a label. Priority: 20 kHz, then decades (1·10ⁿ), then
 *  2·10ⁿ and 5·10ⁿ, then the rest; a label is kept only if its text does not
 *  touch a kept one. Returns splits with unlabelled entries nulled, the shape
 *  uPlot's axis `filter` expects. */
export function pickFreqLabels(
  splits: number[], posOf: (v: number) => number,
  widthOf: (v: number) => number = (v) => fmtFreqTick(v).length * LABEL_CHAR_PX,
): (number | null)[] {
  const rank = (v: number): number => {
    if (Math.abs(v - PINNED_FREQ_LABEL_HZ) < 1e-6) return 0;
    const dec = Math.pow(10, Math.floor(Math.log10(v) + 1e-9));
    const m = v / dec;
    if (Math.abs(m - Math.round(m)) > 1e-6) return 4;
    const mi = Math.round(m);
    return mi === 1 ? 1 : mi === 2 || mi === 5 ? 2 : 3;
  };
  const order = splits
    .map((v, i) => ({ v, i, r: v > 0 && Number.isFinite(v) ? rank(v) : 99 }))
    .filter((s) => s.r < 99)
    .sort((a, b) => a.r - b.r || a.i - b.i);
  const kept: { px: number; half: number }[] = [];
  const keep = new Set<number>();
  for (const s of order) {
    const px = posOf(s.v);
    if (!Number.isFinite(px)) continue;
    const half = widthOf(s.v) / 2;
    if (kept.every((k) => Math.abs(k.px - px) >= k.half + half + LABEL_GAP_PX)) {
      kept.push({ px, half });
      keep.add(s.i);
    }
  }
  return splits.map((v, i) => (keep.has(i) ? v : null));
}

/** uPlot axis `filter` for log-frequency X axes. */
export function freqAxisFilter(u: { valToPos: (v: number, scale: string) => number }, splits: number[]): (number | null)[] {
  return pickFreqLabels(splits, (v) => u.valToPos(v, "x"));
}

/** Spread into every log-frequency X axis (SPL, Export, GD, baffle step):
 *  round tick positions, 20 kHz pinned, non-overlapping integer-style labels. */
export const freqAxisTicks = {
  splits: (_u: unknown, _axisIdx: number, min: number, max: number) => niceFreqSplits(min, max),
  filter: freqAxisFilter,
  values: (_u: unknown, vals: (number | null)[]) => vals.map((v) => (v == null ? "" : fmtFreqTick(v))),
};

// --- Frequency formatting ---
export function fmtFreq(v: number): string {
  if (v >= 1000) return (v / 1000).toFixed(2) + " kHz";
  return v.toFixed(1) + " Hz";
}

/** Compute group delay from frequency and phase arrays.
 *  τ(f) = -(1/360) · dφ/df  (seconds → milliseconds) */
export function computeGroupDelay(freq: number[], phaseDeg: number[]): { freqOut: number[]; gdMs: number[] } {
  const n = freq.length;
  if (n < 2) return { freqOut: [], gdMs: [] };
  const gd: number[] = new Array(n);
  gd[0] = -(phaseDeg[1] - phaseDeg[0]) / (360 * (freq[1] - freq[0])) * 1000;
  for (let i = 1; i < n - 1; i++) {
    const df = freq[i + 1] - freq[i - 1];
    gd[i] = df > 0 ? -(phaseDeg[i + 1] - phaseDeg[i - 1]) / (360 * df) * 1000 : 0;
  }
  gd[n - 1] = -(phaseDeg[n - 1] - phaseDeg[n - 2]) / (360 * (freq[n - 1] - freq[n - 2])) * 1000;
  return { freqOut: freq, gdMs: gd };
}


/** b141.24 (audit): identity of the data behind a cached IR/Step chart.
 *
 *  Legend visibility, dB/Lin, ZONES and snapshot toggles change nothing about
 *  the impulses, so they are served by replaying the renderer over cached
 *  curves instead of re-running the DSP (~65 IPC calls, 0.3–1.5 s per click).
 *  This key is what makes that safe: it must change whenever the curves would
 *  differ — the tab, the band in view, which bands feed the coherent sum, the
 *  store revision that every band edit bumps, and the export sample rate the
 *  impulses are computed at. A mismatch falls back to a full recompute, so the
 *  worst case is a slow redraw, never a wrong one.
 */
export function irDataCacheKey(opts: {
  mode: string;
  sumMode: boolean;
  bandId: string | null;
  excludedBands: Iterable<string>;
  bandsVersion: number;
  sampleRate: number;
}): string {
  const excluded = [...opts.excludedBands].sort().join(",");
  return [
    opts.mode,
    opts.sumMode ? "sum" : (opts.bandId ?? "none"),
    excluded,
    opts.bandsVersion,
    opts.sampleRate,
  ].join("|");
}

/** b141.150: largest span the vertical zoom-out may reach — dB/% plots and GD (ms). */
export const ZOOM_MAX_SPAN_DB = 500;
export const ZOOM_MAX_SPAN_GD_MS = 20000;

/**
 * Whether a vertical zoom to `span` is allowed. The upper cap only stops
 * zooming OUT: a GD plot opened at ~900 ms (a measurement's LF group delay)
 * was over the old 500 cap, so even «+» was refused.
 */
export function zoomSpanAllowed(span: number, factor: number, maxSpan: number): boolean {
  if (!(span >= 0.01)) return false;
  return factor <= 1 || span <= maxSpan;
}
