export interface MeasurementMetadata {
  timing_reference?: "Acoustic"|"Loopback"|"Conflict"|null;
  rew_delay_ms?: number|null;
  date: string | null;
  mic: string | null;
  notes: string | null;
  smoothing: number | null;
}

export interface Measurement {
  name: string;
  source_path: string | null;
  sample_rate: number | null;
  freq: number[];
  magnitude: number[];
  phase: number[] | null;
  metadata: MeasurementMetadata;
}

export interface SmoothingConfig {
  variable: boolean;
  fixed_fraction: number | null;
}

// --- Target Curve ---

export type FilterType = "Butterworth" | "Bessel" | "LinkwitzRiley" | "Gaussian" | "Custom";

export interface FilterConfig {
  filter_type: FilterType;
  order: number;     // 1..8
  freq_hz: number;
  shape: number | null; // M coefficient (Gaussian only)
  linear_phase: boolean;
  q: number | null;  // Q factor (Custom only, default 0.707)
  /** b138: optional subsonic protection. Honoured only for Gaussian HP
   *  with freq_hz > 40. Null/undefined = inactive. */
  subsonic_protect?: boolean | null;
  /** b141.109: this section is the complement of its mirror (HP = 1 − LP,
   *  LP = 1 − HP); a linked band on a linear-phase pair sums exactly flat.
   *  Rust `target::complement_active` decides when it is honoured. */
  complementary?: boolean | null;
  /** b141.134: sections of the same direction this one also carries in a tree
   *  of nested crossovers (lib/nested-crossovers.ts). Derived in the store, not
   *  edited; absent when empty. Rust honours it on a linear section only. */
  nested?: FilterConfig[];
}

/** b141.10: single source of truth for the alignment-delay phase ramp.
 *  Positive delay = the band plays LATER (HQPlayer per-channel delay
 *  convention): H(f) *= e^{-j2pi f tau} -> phase -360*f*tau degrees.
 *  Was +360*f*tau (advance) before b141.10 — saved projects are migrated
 *  via migrateDelayConvention on load. */
export function alignmentPhaseDeg(freqHz: number, delaySec: number): number {
  return -360 * freqHz * delaySec;
}

/** b141.10: convert pre-b141.10 alignment delays (positive = advance) to
 *  the positive-is-late convention, preserving relative timing and keeping
 *  all values >= 0: new_i = max(old) - old_i. */
export function migrateDelayConvention(delays: number[]): number[] {
  if (delays.length === 0) return [];
  const max = Math.max(...delays);
  return delays.map(d => Math.round((max - d) * 1e9) / 1e9);
}

/** True when the HP carries an active subsonic_protect that must
 *  contribute min-phase even if the Gaussian itself is linear-phase.
 *  b140.15.2: inlined here from the deleted src/lib/band-evaluation.ts
 *  so callers don't traverse a one-function module to reach it. */
export function hasActiveSubsonicProtect(hp: FilterConfig | null | undefined): boolean {
  return !!hp
    && hp.filter_type === "Gaussian"
    && hp.subsonic_protect === true
    && hp.freq_hz > 40;
}

/** Single source of truth for deep-copying a FilterConfig.
 *
 *  Reads each field explicitly to break any SolidJS store-proxy reference
 *  (spreading a proxy carries trap bindings that re-subscribe on read).
 *  structuredClone is NOT used because SolidJS proxies throw
 *  DataCloneError. JSON.parse(JSON.stringify(...)) would work but is
 *  slower per call and discards the type-safety benefit.
 *
 *  Normalises `subsonic_protect` to `null` when absent so downstream
 *  comparators don't need to handle `undefined`.
 *
 *  Adding a new field to `FilterConfig`? See the field-coverage guard
 *  test in `src/lib/__tests__/filter-clone.test.ts` — it fails CI when
 *  the field count drifts, forcing this function to be updated. */
export function cloneFilterConfig(f: FilterConfig): FilterConfig;
export function cloneFilterConfig(f: null | undefined): null;
export function cloneFilterConfig(f: FilterConfig | null | undefined): FilterConfig | null;
export function cloneFilterConfig(f: FilterConfig | null | undefined): FilterConfig | null {
  if (!f) return null;
  return {
    filter_type: f.filter_type,
    order: f.order,
    freq_hz: f.freq_hz,
    shape: f.shape,
    linear_phase: f.linear_phase,
    q: f.q,
    subsonic_protect: f.subsonic_protect ?? null,
    complementary: f.complementary ?? false,
    ...(f.nested?.length ? { nested: f.nested.map((n) => cloneFilterConfig(n)) } : {}),
  };
}

/** b141.71 (audit stage 2): a linked crossover shares every shape field of
 *  the filter on the other side — but not the HP-only `subsonic_protect`,
 *  which stays the target's own. One helper for the three link sites in
 *  stores/bands.ts (each had its own field-by-field copy). */
export function withCrossoverOf(
  base: FilterConfig,
  src: FilterConfig,
  opts?: { targetIsHp?: boolean },
): FilterConfig {
  const cloned = cloneFilterConfig(base);
  const subsonic_protect = opts?.targetIsHp
    ? (src.filter_type !== "Gaussian"
        ? null
        : (base.filter_type !== "Gaussian" && cloned.subsonic_protect == null ? true : cloned.subsonic_protect))
    : cloned.subsonic_protect;
  return {
    ...cloned,
    freq_hz: src.freq_hz,
    filter_type: src.filter_type,
    order: src.order,
    shape: src.shape,
    linear_phase: src.linear_phase,
    q: src.q,
    subsonic_protect,
    // b141.109/110: one side of a link subtracts, never both (2 − HP − LP),
    // and only while the other side is a linear «Произвольный Q» it can be
    // 1 − of — otherwise the «1 − H» side falls back to the plain mirror.
    complementary: !!base.complementary && !src.complementary && src.linear_phase && complementPartnerOk(src),
  };
}

/** Highest «Произвольный Q» whose sections never rise above unity — Rust
 *  `target::COMPLEMENT_CUSTOM_Q_MAX`. */
export const COMPLEMENT_CUSTOM_Q_MAX = 0.708;

/** b141.110: can a linked side be «1 − H» of `partner`? Only of a
 *  «Произвольный Q» (other families sum flat on their own or are offered as
 *  they are), and not above Q 1/√2, where 1 − |H| changes sign. Choosing it
 *  turns linear phase on for the link (the complement is zero-phase). The
 *  physics rule is Rust `target::complement_active`. */
export function complementPartnerOk(partner: FilterConfig | null | undefined): boolean {
  return !!partner && partner.filter_type === "Custom" && (partner.q ?? 0.707) <= COMPLEMENT_CUSTOM_Q_MAX;
}

export function sectionTypeDefaults(type: FilterConfig["filter_type"], hp: boolean,
  previous?: FilterConfig | null) {
  return {
    filter_type: type,
    shape: type === "Gaussian" ? previous?.shape ?? 1 : null,
    q: type === "Custom" ? previous?.q ?? 0.707 : null,
    subsonic_protect: hp && type === "Gaussian" ? true : null,
    complementary: false,
  };
}

/** On explicit re-enable the live linked side outranks stale UI memory.
 * Never copy subtraction, nested sections or the other side's HP protection. */
export function restoredSection(partner: FilterConfig, hp: boolean): FilterConfig {
  return {
    ...sectionTypeDefaults(partner.filter_type, hp, partner),
    freq_hz: partner.freq_hz,
    order: partner.order,
    linear_phase: partner.linear_phase,
  };
}

/** Normalize edits only. Existing saved targets keep their original DSP until edited. */
export function editedSection(config: FilterConfig, partner: FilterConfig | null | undefined): FilterConfig {
  const result = cloneFilterConfig(config);
  result.complementary = !!config.complementary && config.linear_phase
    && complementPartnerOk(config) && complementPartnerOk(partner);
  return result;
}

export interface TargetResponse {
  magnitude: number[];
  phase: number[];
}

export interface ShelfConfig {
  freq_hz: number;
  gain_db: number;
  q: number;
}

export interface TargetCurve {
  reference_level_db: number;
  tilt_db_per_octave: number;
  tilt_ref_freq: number;
  high_pass: FilterConfig | null;
  low_pass: FilterConfig | null;
  low_shelf: ShelfConfig | null;
  high_shelf: ShelfConfig | null;
}

// --- Impulse Response ---

export interface ImpulseResult {
  time: number[];
  impulse: number[];
  step: number[];
}

// --- Baffle Step ---

export interface BaffleConfig {
  baffle_width_m: number;
  baffle_height_m: number;
  driver_offset_x_m: number;
  driver_offset_y_m: number;
}

export interface BaffleStepPreview {
  freq: number[];
  correction_db: number[];
  f3_hz: number;
  edge_frequencies: [number, number, number, number];
}

// --- Merge NF+FF ---

export interface MergeConfig {
  splice_freq: number;
  blend_octaves: number;
  level_offset_db: number | null;
  match_range: [number, number] | null;
  baffle: BaffleConfig | null;
}

export interface MergeResult {
  measurement: Measurement;
  auto_level_offset_db: number;
  delay_diff_seconds: number;
  /** What the merge had to drop (b141.102), ready-to-show Russian text. */
  warnings?: string[];
}

// --- Auto Align: PEQ ---

/** b141.107: "LinkwitzTransform" — sealed-box f0 = freq_hz, Q0 = q, LF lift
 *  = gain_db (fp = f0 / 10^(gain/40), Q 1/√2); a theoretical correction, see
 *  lib/linkwitz.ts. */
export type PeqFilterType = "Peaking" | "LowShelf" | "HighShelf" | "LinkwitzTransform";

export interface PeqBand {
  freq_hz: number;
  gain_db: number;
  q: number;
  enabled: boolean;
  filter_type: PeqFilterType;
}

export interface ExclusionZone {
  startHz: number;
  endHz: number;
}

/** Snapshot of target fields that affect PEQ optimization. Stored on
 *  BandState after Optimize so we can detect when current target diverges
 *  (peqStale). */
export interface PeqOptimizedTarget {
  high_pass: FilterConfig | null;
  low_pass: FilterConfig | null;
  exclusion_zones: ExclusionZone[];
  /** b141.22 (audit): the export sample rate the biquads were fitted at
   *  (b141.5 made the optimizer honour it). Bilinear warping moves a band's
   *  realised response near Nyquist by several dB, so a fit made at 48 kHz is
   *  stale once the export switches to 96 kHz — and `export_sample_rate`
   *  persists, so the mismatch survives a reload. Optional: snapshots written
   *  before b141.22 have no rate and are not treated as stale on that ground. */
  sample_rate?: number;
  /** b141.67 (audit stage 2 B7): tilt and shelves also change the target the
   *  PEQ was fitted against. Optional: older snapshots lack it (not stale). */
  shaping?: {
    tilt_db_per_octave: number;
    tilt_ref_freq: number;
    low_shelf: ShelfConfig | null;
    high_shelf: ShelfConfig | null;
  };
  /** b141.126 (external audit 2026-10-29): the target's «Уровень». Standard
   *  mode fits to a flat line at the target's maximum, which includes it; hybrid
   *  fits to the measurement's own median and ignores it, so a hybrid fit leaves
   *  this out. Optional: older snapshots lack it (not stale). */
  reference_level_db?: number;
  /** b141.103 (audit 3.18): fingerprint of the measurement magnitude the PEQ
   *  was fitted to (`measurementKey`). A new measurement in the band makes
   *  the fit stale. Optional: older snapshots lack it (not stale). */
  measurement_key?: string;
  /** Optional for older files. Never infer a historical setting from today's project. */
  fit?: {
    measurement_name: string | null;
    hybrid: boolean;
    smooth: boolean;
    range: [number, number] | null;
    floor: number;
    boost_floor: number;
    max_filters: number;
    tolerance: number;
    regularization: number;
    taps: number;
  };
}

/** Content fingerprint of a measurement's magnitude (what the optimizer
 *  fits) — stable across project reloads, unlike object identity. */
// Memoised by the data arrays, not the measurement object: a store write of a
// new measurement merges into the old object (same identity), the arrays are
// replaced.
const _measKeys = new WeakMap<object, { freq: object; key: string }>();
export function measurementKey(m: { freq: number[]; magnitude: number[] } | null | undefined): string | null {
  if (!m || !m.magnitude || !m.freq) return null;
  const hit = _measKeys.get(m.magnitude);
  if (hit && hit.freq === m.freq) return hit.key;
  let h = 0x811c9dc5;
  const mix = (v: number) => {
    const q = Math.round(v * 1e4);
    h ^= q & 0xffff; h = Math.imul(h, 0x01000193);
    h ^= (q >>> 16) & 0xffff; h = Math.imul(h, 0x01000193);
  };
  const n = Math.min(m.freq.length, m.magnitude.length);
  for (let i = 0; i < n; i++) { mix(m.freq[i]); mix(m.magnitude[i]); }
  const key = `${n}:${(h >>> 0).toString(16)}`;
  _measKeys.set(m.magnitude, { freq: m.freq, key });
  return key;
}

// Measurement analysis (b135). Mirrors Rust src-tauri/src/analysis/mod.rs.
export type AnalysisSeverity = "Info" | "Warning" | "Error";

export type AnalysisAction =
  | { type: "SetOptLowerBound"; value: number }
  | { type: "SetOptUpperBound"; value: number }
  | { type: "AddExclusionZone"; value: { low_hz: number; high_hz: number } }
  | { type: "ApplySmoothing"; value: string };

export interface AnalysisRecommendation {
  action: AnalysisAction;
  label: string;
}

export interface AnalysisFinding {
  id: string;
  severity: AnalysisSeverity;
  title: string;
  description: string;
  freq_range: [number, number] | null;
  recommendations: AnalysisRecommendation[];
}

export interface AnalysisResult {
  timestamp: string;
  app_version: string;
  findings: AnalysisFinding[];
}

export interface PeqConfig {
  max_bands: number;
  tolerance_db: number;
  peak_bias: number;
  max_boost_db: number;
  max_cut_db: number;
  freq_range: [number, number];
  hybrid?: boolean;
  gain_regularization?: number;
  /** b141.5: sample rate the realized biquads run at (= export sample rate). */
  sample_rate?: number;
  /** b141.92: band centres outside may only cut (null/absent = no limit). */
  boost_range?: [number, number] | null;
  /** b141.94: the optimizer's filters ring to −100 dB within this (ms) — half the export file. */
  max_ring_ms?: number;
}

export interface PeqResult {
  bands: PeqBand[];
  max_error_db: number;
  iterations: number;
}

// --- Auto Align: FIR ---

// b141.6 (audit): "Composite" added — route.ts sends it as the main FIR
// phase_mode; the union was missing it, leaving the routing field untyped.
export type PhaseMode = "MinimumPhase" | "LinearPhase" | "MixedPhase" | "HybridPhase" | "Composite";
export const WINDOW_TYPES = [
  // Basic / classical
  "Rectangular", "Bartlett", "Hann", "Hamming", "Blackman",
  // Blackman-Harris family
  "ExactBlackman", "BlackmanHarris", "Nuttall3", "Nuttall4", "FlatTop",
  // Parametric
  "Kaiser", "DolphChebyshev", "Gaussian", "Tukey",
  // Special
  "Lanczos", "Poisson", "HannPoisson", "Bohman", "Cauchy", "Riesz",
] as const;

export type WindowType = (typeof WINDOW_TYPES)[number];

/** b141.6 (audit): validate a window name from a .pfproj — an unknown value
 *  used to load "successfully", then every FIR generation failed with an
 *  opaque serde error on the Rust WindowType enum. */
/** Working frequency range of the tool (crossovers, PEQ, extension grids,
 *  plot X axis). Raised 20 → 30 kHz on 2026-09-05; DSP grids that depend on
 *  the sample rate additionally cap at Nyquist·0.95 via `fMaxForRate`. */
export const F_MIN_WORK = 20;
export const F_MAX_WORK = 30000;
/** Upper cap of the LEVEL-MATCHING passband (auto reference level, Σ
 *  level match, export error metrics). Stays at 20 kHz on purpose: the
 *  working range may reach 30 kHz, but levels are matched over the audible
 *  band, otherwise a tweeter's HF roll-off drags the reference down. */
export const F_MAX_REF = 20000;
export function fMaxForRate(sampleRate: number): number {
  return Math.min(F_MAX_WORK, sampleRate / 2 * 0.95);
}

/** Export dropdown sets — the only values the FFT backend / UI accept. */
export const STANDARD_SAMPLE_RATES: readonly number[] =
  [44100, 48000, 88200, 96000, 176400, 192000, 352800, 384000];
export const STANDARD_TAPS: readonly number[] =
  [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

export function isWindowType(v: unknown): v is WindowType {
  return typeof v === "string" && (WINDOW_TYPES as readonly string[]).includes(v);
}

export interface FirConfig {
  taps: number;
  sample_rate: number;
  max_boost_db: number;
  noise_floor_db: number;
  window: WindowType;
  phase_mode: PhaseMode;
  iterations: number;          // iterative WLS passes (0=off, 1-10)
  freq_weighting: boolean;     // frequency-dependent WLS weights
  narrowband_limit: boolean;   // narrowband boost limiting
  nb_smoothing_oct: number;    // smoothing width in octaves
  nb_max_excess_db: number;    // max dB above smoothed curve
}

export interface FirResult {
  impulse: number[];
  time_ms: number[];
  taps: number;
  sample_rate: number;
  norm_db: number;
  causality: number;
}

export interface FirModelResult {
  impulse: number[];
  // b141.6: time_ms removed from the Rust payload — derive client-side.
  realized_mag: number[];
  realized_phase: number[];
  taps: number;
  sample_rate: number;
  norm_db: number;
  causality: number;
}

// Colors for multi-measurement overlay
export const MEASUREMENT_COLORS = [
  "#4A9EFF", // bright blue (like REW default)
  "#FF6B6B", // coral red
  "#A855F7", // vivid purple
  "#22C55E", // green
  "#F59E0B", // amber
  "#EC4899", // pink
  "#06B6D4", // cyan
  "#8B5CF6", // violet
];
