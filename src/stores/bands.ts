import { showToast } from "../lib/toast";
import { withoutBand, validateGeometry, type Geometry } from "../lib/geometry";
import { separateHistoryEdits, historyEpoch } from "./history";
import { createStore, reconcile, unwrap } from "solid-js/store";
import { createSignal, batch, untrack, createRoot, createEffect, createComputed, on, type Accessor } from "solid-js";
import type { Measurement, TargetCurve, ShelfConfig, MergeConfig, PeqBand, FirResult, WindowType, ExclusionZone, AnalysisResult, PeqOptimizedTarget, FilterConfig } from "../lib/types";
import { MEASUREMENT_COLORS, complementPartnerOk, editedSection, cloneFilterConfig, withCrossoverOf, F_MIN_WORK, F_MAX_WORK } from "../lib/types";
import { nestedCrossoverSections, type NestedCrossoverMode } from "../lib/nested-crossovers";
import {
  pushHistory,
  registerHistoryHooks,
  historyBandIds,
  type HistoryEntry,
  type LightBand,
} from "./history";
// Re-exported for explicit drag wiring elsewhere.
export { pushHistory, beginInteraction, commitInteraction } from "./history";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type SmoothingMode = "off" | "1/3" | "1/6" | "1/12" | "1/24" | "var";
export const SMOOTHING_MODES: readonly SmoothingMode[] = ["off", "1/3", "1/6", "1/12", "1/24", "var"];
export function isSmoothingMode(v: unknown): v is SmoothingMode {
  return typeof v === "string" && (SMOOTHING_MODES as readonly string[]).includes(v);
}

export interface FloorBounceConfig {
  enabled: boolean;
  speakerHeight: number; // метры
  micHeight: number;     // метры
  distance: number;      // метры
}

export interface MergeSource {
  nfPath: string;
  ffPath: string;
  config: MergeConfig;
}

export interface PerMeasurementSettings {
  smoothing: SmoothingMode;
  delay_seconds: number | null;
  distance_meters: number | null;
  delay_removed: boolean;
  originalPhase: number[] | null; // оригинальная фаза до компенсации задержки
  floorBounce: FloorBounceConfig | null;
  mergeSource: MergeSource | null; // сохранённые параметры merge для интерактивного re-merge
  analysis: AnalysisResult | null;
  analysisDismissed: boolean;
}

export interface BandState {
  bem?: import("../lib/bem").Bem;
  rew?: import("../lib/rew").RewTrace[];
  id: string;
  name: string;
  measurement: Measurement | null;
  measurementFile: string | null; // v2: relative filename in project folder
  settings: PerMeasurementSettings | null;
  target: TargetCurve;
  targetEnabled: boolean;
  inverted: boolean; // инвертирование полярности (фаза +180°)
  linkedToNext: boolean; // связь LP этой полосы ↔ HP следующей
  peqBands: PeqBand[]; // авто-подобранные PEQ полосы
  /** Snapshot of target/exclusion at the time of the last successful
   *  optimization. null = optimize never ran (or PEQ cleared). Used for
   *  peqStale detection when target diverges. */
  peqOptimizedTarget: PeqOptimizedTarget | null;
  exclusionZones: ExclusionZone[]; // частотные зоны исключённые из оптимизации
  firResult: FirResult | null; // результат генерации FIR
  crossNormDb: number; // normalization estimate from cross-section peak (dB)
  color: string; // user-assigned curve color
  phaseTrims?: import("../lib/phase-fit").PhaseTrim[];
  alignmentDelay: number; // seconds, applied by the host
}

export interface AppState {
  room?: import("../lib/fdtd").Room;
  hqp?: import("../lib/hqp").Routing;
  geometry?: Geometry;
  bands: BandState[];
  activeBandId: string; // band id or "__sum__"
  showPhase: boolean;
  showMag: boolean; // отображение АЧХ замера
  showTarget: boolean; // отображение таргет-кривой
  nextBandNum: number;
}

export type PresetName = "flat" | "harman" | "bk" | "x-curve" | "custom";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const SUM_ID = "__sum__";

function defaultTarget(): TargetCurve {
  return {
    reference_level_db: 0,
    tilt_db_per_octave: 0,
    tilt_ref_freq: 1000,
    high_pass: null,
    low_pass: null,
    low_shelf: null,
    high_shelf: null,
  };
}

function defaultSettings(): PerMeasurementSettings {
  return { smoothing: "off", delay_seconds: null, distance_meters: null, delay_removed: false, originalPhase: null, floorBounce: null, mergeSource: null, analysis: null, analysisDismissed: false };
}

/** Compute equal-octave crossover frequencies for n bands spanning fMin–fMax.
 *  Returns n-1 crossover points. E.g. 3 bands → 2 crossovers. */
function equalOctaveCrossovers(n: number, fMin = F_MIN_WORK, fMax = F_MAX_WORK): number[] {
  if (n <= 1) return [];
  const logMin = Math.log2(fMin);
  const logMax = Math.log2(fMax);
  const step = (logMax - logMin) / n;
  const xovers: number[] = [];
  for (let i = 1; i < n; i++) {
    xovers.push(Math.round(Math.pow(2, logMin + step * i)));
  }
  return xovers;
}

const DEFAULT_FILTER = { filter_type: "LinkwitzRiley" as const, order: 4, shape: null, linear_phase: false, q: null };

/** Band positions before an add/remove: id → index, and the band count. */
type PrevLayout = { n: number; idx: Map<string, number> };
function captureLayout(): PrevLayout {
  return { n: state.bands.length, idx: new Map(state.bands.map((b, i) => [b.id, i])) };
}

/** b141.103 (audit 3.16): a band without a measurement whose crossovers are
 *  still the equal-octave split of the previous layout (or that has none) —
 *  safe to re-split. One the user set (LP 3333 Hz) used to be overwritten
 *  by the new default on every add/remove. */
function isOnDefaultSplit(b: BandState, prev: PrevLayout | undefined): boolean {
  const hp = b.target.high_pass, lp = b.target.low_pass;
  if (!hp && !lp) return true;
  // A Custom pair at the default frequency still carries explicit Q/order.
  if (hp?.filter_type === "Custom" || lp?.filter_type === "Custom") return false;
  const i = prev?.idx.get(b.id);
  if (prev === undefined || i === undefined) return true; // a new band
  const x = equalOctaveCrossovers(prev.n);
  const expHp = i > 0 ? x[i - 1] : null;
  const expLp = i < prev.n - 1 ? x[i] : null;
  const near = (f: FilterConfig | null, e: number | null) =>
    e === null ? f === null : (f !== null && Math.abs(f.freq_hz - e) <= 1);
  return near(hp, expHp) && near(lp, expLp);
}

type Xo = FilterConfig | null;

/** b141.103 (audit 3.17): fill the internal edges a reorder (or a kept
 *  user band) left half-open — a band that was first/last sits in the middle
 *  without its HP/LP, and two full-range bands end up side by side. A
 *  half-present edge takes the existing side's filter when it fits between
 *  the two bands' outer crossovers; otherwise the edge goes to their
 *  geometric middle. Mutates `hp`/`lp`; returns the indices it touched. */
function repairEdges(hp: Xo[], lp: Xo[]): Set<number> {
  const touched = new Set<number>();
  for (let i = 0; i < hp.length - 1; i++) {
    const l = lp[i], h = hp[i + 1];
    if (l && h) continue;
    const lo = hp[i]?.freq_hz ?? F_MIN_WORK;
    const hi = lp[i + 1]?.freq_hz ?? F_MAX_WORK;
    const src = l ?? h;
    if (src && src.freq_hz > lo && src.freq_hz < hi) {
      if (!l) { lp[i] = cloneFilterConfig(src); touched.add(i); }
      else { hp[i + 1] = cloneFilterConfig(src); touched.add(i + 1); }
    } else if (lo < hi) {
      const f = Math.round(Math.sqrt(lo * hi));
      if (src?.filter_type === "Custom") {
        // The new neighbour cannot share this explicit crossover. Fill only
        // the missing side and preserve the survivor's frequency, Q and order.
        if (!l && f > lo) { lp[i] = { ...DEFAULT_FILTER, freq_hz: f }; touched.add(i); }
        if (!h && f < hi) { hp[i+1] = { ...DEFAULT_FILTER, freq_hz: f }; touched.add(i+1); }
        continue;
      }
      if (f <= lo || f >= hi) continue;
      const base = src ? cloneFilterConfig(src) : DEFAULT_FILTER;
      lp[i] = { ...base, freq_hz: f };
      hp[i + 1] = { ...base, freq_hz: f };
      touched.add(i); touched.add(i + 1);
    }
  }
  return touched;
}

/** Assign default HP/LP filters based on equal-octave split — only to bands
 *  that have NO measurement and still sit on the default split (b141.103).
 *  An edge next to a band the user configured takes that band's frequency,
 *  so linked neighbours stay on one crossover; an unlinked pair keeps its own
 *  (b141.121). Links are the caller's: this function does not touch them. */
function assignDefaultTargets(bands: BandState[], prev?: PrevLayout) {
  const n = bands.length;
  if (n <= 0) return;
  const xovers = equalOctaveCrossovers(n);
  const pristine = bands.map((b) => !b.measurement && isOnDefaultSplit(b, prev));
  const hp: Xo[] = bands.map((b) => cloneFilterConfig(b.target.high_pass ?? null));
  const lp: Xo[] = bands.map((b) => cloneFilterConfig(b.target.low_pass ?? null));
  const edge = xovers.map((f, e) => {
    if (!bands[e].linkedToNext) return f;
    if (!pristine[e] && lp[e]) return lp[e]!.freq_hz;
    if (!pristine[e + 1] && hp[e + 1]) return hp[e + 1]!.freq_hz;
    return f;
  });
  for (let i = 0; i < n; i++) {
    if (!pristine[i]) continue;
    let hpF = i > 0 ? edge[i - 1] : null;
    let lpF = i < n - 1 ? edge[i] : null;
    if (hpF !== null && lpF !== null && hpF >= lpF) {
      // A neighbour's crossover would invert this band — keep the split.
      hpF = xovers[i - 1];
      lpF = xovers[i];
    }
    // Only the frequency moves: a type/order/phase the band already has stays.
    hp[i] = hpF !== null ? { ...(hp[i] ?? DEFAULT_FILTER), freq_hz: hpF } : null;
    lp[i] = lpF !== null ? { ...(lp[i] ?? DEFAULT_FILTER), freq_hz: lpF } : null;
  }
  const repaired = repairEdges(hp, lp);
  for (let i = 0; i < n; i++) {
    // Never label divergent repaired edges as linked. This also covers a
    // manual half-edge that cannot be mirrored across the next outer filter.
    if (bands[i].linkedToNext && lp[i] && hp[i+1] && lp[i]!.freq_hz !== hp[i+1]!.freq_hz) {
      setState("bands", i, "linkedToNext", false);
      lp[i]!.complementary = hp[i+1]!.complementary = false;
      repaired.add(i); repaired.add(i+1);
    }
    // Last band cannot be linked downstream; clear stale flag if any.
    if (i === n - 1 && bands[i].linkedToNext) {
      setState("bands", i, "linkedToNext", false);
    }
    // Bands with a measurement or crossovers the user set are left alone,
    // except for an edge the layout change left open.
    if (!pristine[i] && !repaired.has(i)) continue;
    // Force fresh store nodes by setting null first (prevents shared-node bug)
    setState("bands", i, "target", "high_pass", null);
    setState("bands", i, "target", "high_pass", hp[i]);
    setState("bands", i, "target", "low_pass", null);
    setState("bands", i, "target", "low_pass", lp[i]);
    setState("bands", i, "targetEnabled", true);
  }
}

export function createBand(num: number): BandState {
  return {
    id: crypto.randomUUID(),
    name: `Band ${num}`,
    measurement: null,
    measurementFile: null,
    settings: null,
    target: defaultTarget(),
    targetEnabled: false,
    inverted: false,
    linkedToNext: false,
    peqBands: [],
    peqOptimizedTarget: null,
    exclusionZones: [],
    firResult: null,
    crossNormDb: 0,
    color: MEASUREMENT_COLORS[(num - 1) % MEASUREMENT_COLORS.length],
    alignmentDelay: 0,
  };
}

// Флаг для предотвращения бесконечного цикла при пропагации linked freq
let _propagating = false;

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

const PRESETS: Record<PresetName, () => TargetCurve> = {
  flat: defaultTarget,
  harman: () => ({
    reference_level_db: 0,
    tilt_db_per_octave: -0.4,
    tilt_ref_freq: 1000,
    high_pass: null,
    low_pass: null,
    low_shelf: null,
    high_shelf: null,
  }),
  bk: () => ({
    reference_level_db: 0,
    tilt_db_per_octave: -1.0,
    tilt_ref_freq: 1000,
    high_pass: null,
    low_pass: null,
    low_shelf: null,
    high_shelf: null,
  }),
  "x-curve": () => ({
    reference_level_db: 0,
    tilt_db_per_octave: 0,
    tilt_ref_freq: 1000,
    high_pass: null,
    low_pass: null,
    low_shelf: null,
    high_shelf: null,
  }),
  custom: defaultTarget,
};

/** b141.105 (audit 2026-10-23 §5.6): the preset a target matches, for the
 *  «Пресет» select — compared on the curve's shape (tilt and shelves), not on
 *  level or crossover filters. «custom» when nothing matches. */
export function presetOfTarget(t: TargetCurve | null | undefined): PresetName {
  if (!t) return "flat";
  for (const name of ["flat", "harman", "bk"] as const) {
    const p = PRESETS[name]();
    if (p.tilt_db_per_octave === t.tilt_db_per_octave
      && (p.tilt_db_per_octave === 0 || p.tilt_ref_freq === t.tilt_ref_freq)
      && JSON.stringify(p.low_shelf) === JSON.stringify(t.low_shelf ?? null)
      && JSON.stringify(p.high_shelf) === JSON.stringify(t.high_shelf ?? null)) return name;
  }
  return "custom";
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

const firstBand = createBand(1);
firstBand.targetEnabled = true; // show target by default

const [state, setState] = createStore<AppState>({
  bands: [firstBand],
  activeBandId: SUM_ID,
  showPhase: true,
  showMag: true,
  showTarget: true,
  nextBandNum: 2,
});

// ---------------------------------------------------------------------------
// Derived
// ---------------------------------------------------------------------------

function bandIndex(id: string): number {
  return state.bands.findIndex((b) => b.id === id);
}

export function resetAppState(newState: AppState) {
  // Deep clone filter configs to prevent shared references in SolidJS store
  for (const b of newState.bands) {
    if (b.target.high_pass) b.target.high_pass = cloneFilterConfig(b.target.high_pass);
    if (b.target.low_pass) b.target.low_pass = cloneFilterConfig(b.target.low_pass);
  }
  setState(reconcile(newState));
  clearAllFreqSnapshots();
  // b141.103 (audit 3.11): IR/GD/Export snapshots belong to the old project's
  // bands too. (3.20) So do parked heavy parts — history is cleared after.
  clearAllPlotSnapshots();
  parkedHeavy.clear();
}

export function activeBand(): BandState | null {
  if (state.activeBandId === SUM_ID) return null;
  return state.bands.find((b) => b.id === state.activeBandId) ?? null;
}

export function isSum(): boolean {
  return state.activeBandId === SUM_ID;
}

// ---------------------------------------------------------------------------
// Band management
// ---------------------------------------------------------------------------

export const geometryStamp = () => historyEpoch()+":"+dirtyGeneration();
export function applyRoom(room:import("../lib/fdtd").Room|undefined,stamp:string) {
  if(stamp!==geometryStamp()||!separateHistoryEdits())return false;
  pushHistory("FDTD");
  batch(()=>{
    setState("room",undefined);
    if(room)setState("room",structuredClone(unwrap(room)));
    markSettingsDirty();
  });
  return true;
}
export function applyRouting(plan:import("../lib/hqp").Routing|undefined,stamp:string){
  if(stamp!==geometryStamp()||!separateHistoryEdits())return false;
  pushHistory("HQPlayer");
  batch(()=>{
    setState("hqp",undefined);
    if(plan)setState("hqp",structuredClone(unwrap(plan)));
    markSettingsDirty();
  });
  return true;
}
export function applyGeometry(geometry:Geometry|null, stamp:string) {
  if (stamp!==geometryStamp() || !separateHistoryEdits()) return false;
  if (geometry) validateGeometry(geometry, state.bands.map(b=>b.id));
  pushHistory("Geometry");
  batch(()=>{
    setState("geometry",undefined);
    if (geometry) setState("geometry",structuredClone(unwrap(geometry)));
    markSettingsDirty();
  });
  return true;
}

// BEM is an immutable simulated response. Keep it separate from measured
// inputs, analysis settings, target snapshots, and the host delay.
export function applyBem(id:string,model:import("../lib/bem").Bem|null,stamp:string) {
  const i=bandIndex(id);
  if (i<0 || stamp!==geometryStamp() || !separateHistoryEdits()) return false;
  pushHistory("BEM");
  batch(()=>{
    setState("bands",i,"bem",undefined);
    if (model) setState("bands",i,"bem",unwrap(model));
    markSettingsDirty();
  });
  return true;
}

export function addBand() {
  pushHistory("Add band");
  const prev = captureLayout();
  const num = state.nextBandNum;
  const band = createBand(num);
  // b141.128 (external audit 2026-10-29): a band renamed to «Band 3» and the
  // third band added after it shared the name.
  band.name = uniqueBandName(band.name, state.bands, band.id);
  batch(() => {
    // b141.121 (external audit 2026-10-29): only the new pair gets a link. Every
    // pair used to be relinked here, so a pair the user had unlinked was
    // linked again and its neighbour's crossover rewritten.
    if (state.bands.length > 0) {
      clearComplement(state.bands.length - 1);
      setState("bands", state.bands.length - 1, "linkedToNext", true);
    }
    if(state.hqp)setState("hqp",undefined);
    setState("bands", (prev) => [...prev, band]);
    setState("nextBandNum", num + 1);
    setState("activeBandId", band.id);
  });
  assignDefaultTargets(state.bands as BandState[], prev);
  markDirty();
}

// b141.66 (audit stage 2 B2): history entries are "light" — they carry no
// measurement/settings (MBs per band). Undo of a deletion therefore had no
// source for them and brought the band back empty. The heavy parts of a
// removed band are parked here by id and picked up by _applyBandsLight.
// Measurements are immutable (the eval cache keys them by identity), so
// holding the reference is enough.
const parkedHeavy = new Map<string, Pick<BandState,
  "measurement" | "measurementFile" | "settings" | "rew" | "firResult" | "crossNormDb">>();

function parkHeavy(b: BandState) {
  parkedHeavy.set(b.id, {
    measurement: b.measurement, measurementFile: b.measurementFile, rew:b.rew,
    settings: b.settings ? JSON.parse(JSON.stringify(b.settings)) : null,
    firResult: b.firResult, crossNormDb: b.crossNormDb,
  });
}

/** b141.103 (audit 3.20): drop parked parts no history entry can bring back
 *  (the map only grew — every removed band's measurement stayed in memory). */
function pruneParked() {
  if (parkedHeavy.size === 0) return;
  const live = historyBandIds();
  for (const id of [...parkedHeavy.keys()]) {
    if (!live.has(id) && bandIndex(id) < 0) parkedHeavy.delete(id);
  }
}

/** Test hook: how many removed bands are parked. */
export function _parkedCount(): number { return parkedHeavy.size; }

// A trim belongs to an ordered pair. Removing a driver or breaking an
// adjacency must also remove the other half of the correction. The caller
// has already captured one undo entry for the whole layout change.
function pruneDisconnectedTrims() {
  const bands=state.bands;
  for(let i=0;i<bands.length;i++){
    const ts=bands[i].phaseTrims;
    if(!ts?.length)continue;
    const keep=ts.filter(t=>
      (i>0 && t.edge===JSON.stringify([bands[i-1].id,bands[i].id])) ||
      (i+1<bands.length && t.edge===JSON.stringify([bands[i].id,bands[i+1].id])));
    if(keep.length!==ts.length)setState("bands",i,"phaseTrims",keep);
  }
}

/** Only the two ordered edges incident to a removed band can be joined.
 * Keep the upper driver's HP to avoid extending it down into the missing band. */
export function removalPlan(id: string) {
  const i = bandIndex(id);
  const [left, middle, right] = [state.bands[i-1], state.bands[i], state.bands[i+1]];
  if (!left?.linkedToNext || !middle?.linkedToNext || !right) return null;
  const lp = left.target.low_pass, hp = right.target.high_pass;
  const lo = left.target.high_pass?.freq_hz ?? 0;
  const hi = right.target.low_pass?.freq_hz ?? Infinity;
  const hz = hp?.freq_hz ?? lp?.freq_hz ??
    Math.round(Math.sqrt((lo || F_MIN_WORK) * Math.min(hi, F_MAX_WORK)));
  const source = hp ?? lp ?? { ...DEFAULT_FILTER, freq_hz: hz };
  const valid = hz > lo && hz < hi && hz >= F_MIN_WORK && hz <= F_MAX_WORK;
  const next = { ...cloneFilterConfig(source), complementary: false };
  delete next.nested;
  const before = 'LP ' + (lp?.freq_hz ?? '—') + ' / HP ' + (hp?.freq_hz ?? '—');
  const note = valid
    ? before + ' → LP = HP ' + hz + ' Hz · ' + next.filter_type + ' × ' + next.order +
      (hp ? ' (по ФВЧ верхней полосы / upper HP)' : lp ? ' (по ФНЧ / lower LP)' : ' (середина / midpoint)') +
      (next.linear_phase ? ' · linear' : ' · minimum') + ' · 1 − H off'
    : before + ' · Нет места для связанного раздела. Сначала разорвите связь / Unlink first.';
  return {valid, note, lp: withCrossoverOf(lp ?? { ...DEFAULT_FILTER, freq_hz: hz }, next),
    hp: hp ? next : { ...next, subsonic_protect: next.filter_type === "Gaussian" ? true : null }};
}

export function removalMessage(id: string, name: string) {
  const plan = removalPlan(id);
  return 'Удалить полосу «' + name + '»? / Delete band?' + (plan ? '\n' + plan.note : '');
}

export function complementIssues() {
  const issues: {band_id:string; side:"lp"|"hp"; freq_hz:number; reason:string}[] = [];
  state.bands.forEach((b,i) => {
    for (const side of ["lp","hp"] as const) {
      const left = side === "lp" ? i : i-1;
      const section = side === "lp" ? b.target.low_pass : b.target.high_pass;
      if (!section?.complementary) continue;
      const mirror = side === "lp" ? state.bands[left+1]?.target.high_pass : state.bands[left]?.target.low_pass;
      const reason = !state.bands[left]?.linkedToNext || !mirror ? "Нет связанной пары / missing link"
        : mirror.complementary ? "Двойное вычитание / double subtraction"
        : !section.linear_phase || !mirror.linear_phase ? "Нужна линейная фаза / linear phase required"
        : !complementPartnerOk(section) || !complementPartnerOk(mirror) ? "Custom Q ≤ 0.708"
        : section.freq_hz !== mirror.freq_hz || section.order !== mirror.order ||
          (section.q ?? .707) !== (mirror.q ?? .707) ? "Разные параметры / frequency, order or Q mismatch" : "";
      if (reason) issues.push({band_id:b.id, side, freq_hz:section.freq_hz, reason});
    }
  });
  return issues;
}

export function repairMessage() {
  return complementIssues().map(x => state.bands[bandIndex(x.band_id)].name + ' ' +
    x.side.toUpperCase() + ' ' + x.freq_hz + ' Hz · ' + x.reason).join('\n') +
    '\nОтключить только перечисленные 1 − H? Сумма может измениться. Файл останется без изменений до сохранения.' +
    '\nDisable only these 1 − H flags? The sum may change. File unchanged until saved.';
}

export function repairComplements(stamp: string) {
  const issues = complementIssues();
  if (!issues.length || stamp !== geometryStamp() || !separateHistoryEdits()) return false;
  pushHistory("Repair 1 − H");
  batch(() => {
    for (const x of issues)
      setState("bands", bandIndex(x.band_id), "target", x.side === "lp" ? "low_pass" : "high_pass", "complementary", false);
    markDirty();
  });
  return true;
}

export function removeBand(id: string) {
  if (state.bands.length <= 1) return; // нельзя удалить последнюю полосу
  const idx = bandIndex(id);
  if (idx < 0) return;
  const plan = removalPlan(id);
  if (plan && !plan.valid) return rejectEdit(plan.note);
  pushHistory("Remove band");
  parkHeavy(state.bands[idx]);
  const prev = captureLayout();
  batch(() => {
    // Both old ordered pairs disappear, even if the new pair stays linked.
    clearComplement(idx - 1);
    clearComplement(idx);
    // b140.8.2: linkedToNext describes positional coupling — the two pairs
    // around the deleted band become one. b141.121: it stays linked only if
    // both were, so a pair the user unlinked does not come back linked. The
    // deleted band's own flag is false when it was last, which clears prev's.
    if (idx > 0 && state.bands[idx - 1].linkedToNext && !state.bands[idx].linkedToNext) {
      setState("bands", idx - 1, "linkedToNext", false);
    }
    if(state.hqp)setState("hqp",undefined);
    if(state.room?.links?.length)setState("room","links",state.room.links.filter(x=>x.band_id!==id));
    setState("bands", (prev) => prev.filter((b) => b.id !== id));
    if (state.geometry) {
      const remaining=withoutBand(unwrap(state.geometry),id);
      setState("geometry",undefined);
      if(remaining)setState("geometry",remaining);
    }
    if (plan) {
      setState("bands", idx-1, "target", "low_pass", null);
      setState("bands", idx-1, "target", "low_pass", plan.lp);
      setState("bands", idx, "target", "high_pass", null);
      setState("bands", idx, "target", "high_pass", plan.hp);
    }
    pruneDisconnectedTrims();
    // Если удалили активную полосу — переключаемся на первую
    if (state.activeBandId === id) {
      setState("activeBandId", state.bands[0]?.id ?? SUM_ID);
    }
  });
  // Очищаем снэпшоты удалённой полосы
  setFreqSnapshots(id, []);
  deletePlotSnapshotsForBand(id);
  // Never re-split unrelated edges or re-enable intentionally absent sections
  // when joining neighbours. Preserve the existing end-removal policy.
  if (idx === 0 || idx === prev.n-1) assignDefaultTargets(state.bands as BandState[], prev);
  pruneParked();
  markDirty();
}

export function setActiveBand(id: string) {
  setState("activeBandId", id);
}

export function setActiveBandSum() {
  setState("activeBandId", SUM_ID);
}

/** b141.66 (audit stage 2 B4): band names are unique — the Σ table, legend
 *  visibility and IR exclusions look bands up by name, so a duplicate made
 *  the second band's DELAY field edit the first band. A taken name gets
 *  " (2)", " (3)", … */
export function uniqueBandName(name: string, others: readonly { id: string; name: string }[], selfId: string): string {
  const taken = new Set(others.filter((b) => b.id !== selfId).map((b) => b.name));
  if (!taken.has(name)) return name;
  for (let k = 2; ; k++) {
    const c = `${name} (${k})`;
    if (!taken.has(c)) return c;
  }
}

export function renameBand(id: string, name: string) {
  const idx = bandIndex(id);
  if (idx < 0) return;
  const unique = uniqueBandName(name, state.bands, id);
  if (unique === state.bands[idx].name) return;
  pushHistory("Rename band");
  setState("bands", idx, "name", unique);
  markDirty();
}

/** Переместить полосу из позиции fromIdx в toIdx. Перестраивает фильтры и linked-связи. */
export function moveBand(fromIdx: number, toIdx: number) {
  if (fromIdx === toIdx) return;
  if (fromIdx < 0 || fromIdx >= state.bands.length) return;
  if (toIdx < 0 || toIdx >= state.bands.length) return;
  pushHistory("Move band");

  const bands = [...state.bands].map(b => ({
    ...b,
    target: {
      ...b.target,
      high_pass: b.target.high_pass ? cloneFilterConfig(b.target.high_pass) : null,
      low_pass: b.target.low_pass ? cloneFilterConfig(b.target.low_pass) : null,
    },
  }));
  const [moved] = bands.splice(fromIdx, 1);
  bands.splice(toIdx, 0, moved);

  const n = bands.length;
  for (let i = 0; i < n; i++) {
    // Clear orphan flags on the clones before repairEdges can copy them.
    const old = bandIndex(bands[i].id);
    const {high_pass: hp, low_pass: lp} = bands[i].target;
    if (hp?.complementary && (!i || state.bands[old-1]?.id !== bands[i-1].id ||
        !state.bands[old-1]?.linkedToNext)) hp.complementary = false;
    if (lp?.complementary && (i === n-1 || state.bands[old+1]?.id !== bands[i+1].id ||
        !state.bands[old]?.linkedToNext)) lp.complementary = false;
    // First band (bass): remove HP, keep LP
    if (i === 0 && hp && hp.filter_type !== "Custom") {
      bands[i].target = { ...bands[i].target, high_pass: null };
    }
    // Last band (tweeter): remove LP, keep HP
    if (i === n - 1 && lp && lp.filter_type !== "Custom") {
      bands[i].target = { ...bands[i].target, low_pass: null };
    }
  }

  // b141.103 (audit 3.17): rebuild the internal edges the move broke.
  {
    const hp = bands.map((b) => b.target.high_pass);
    const lp = bands.map((b) => b.target.low_pass);
    for (const i of repairEdges(hp, lp)) {
      bands[i].target = { ...bands[i].target, high_pass: hp[i], low_pass: lp[i] };
    }
  }

  for (let i = 0; i < n; i++) {
    // A near match is not a link. Preserve deliberate unlinking of surviving pairs.
    bands[i].linkedToNext = false;
    if (i < n - 1) {
      const lp = bands[i].target.low_pass;
      const hp = bands[i + 1].target.high_pass;
      const old = bandIndex(bands[i].id);
      if (lp && hp && lp.freq_hz === hp.freq_hz &&
          (state.bands[old+1]?.id !== bands[i+1].id || state.bands[old].linkedToNext)) {
        bands[i].linkedToNext = true;
      }
    }
  }

  batch(()=>{
    setState("bands", bands);
    pruneDisconnectedTrims();
    markDirty();
  });
}

// ---------------------------------------------------------------------------
// Глобальные toggle-и отображения
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Per-band: measurement
// ---------------------------------------------------------------------------

// Never silently attach changed data to the old physical positions.
function unlinkRoomInputs(id:string,invalid:(key:string)=>boolean) {
  const links=state.room?.links;
  if(!links?.some(x=>x.band_id===id))return;
  setState("room","links",links.map(l=>{
    if(l.band_id!==id)return l;
    const clean=(k?:string)=>k&&!invalid(k)?k:undefined;
    const a=clean(l.a);
    return {...l,a,b:a?clean(l.b):undefined,repeat:a?clean(l.repeat):undefined};
  }));
}
export function setBandMeasurement(bandId: string, m: Measurement) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  batch(() => {
    unlinkRoomInputs(bandId,k=>k==="file");
    // File/merge input becomes the primary. Saved REW sources remain available.
    const traces=state.bands[idx].rew;
    if(traces?.length)setState("bands",idx,"rew",unwrap(traces).map(t=>t.role==="primary"?{...t,role:"stored" as const}:t));
    setState("bands", idx, "measurement", null);
    setState("bands", idx, "measurement", m);
    // b141.103 (audit 3.18): the project file belonged to the previous
    // measurement — cleared until the new one is copied in (a failed copy
    // used to leave the band pointing at the old file; on save the pending
    // copy now retries from source_path).
    setState("bands", idx, "measurementFile", null);
    setState("bands", idx, "settings", defaultSettings());
  });
  markDirty();
}

/** Заменить measurement без сброса settings (для re-merge и подобных обновлений) */
export function replaceBandMeasurement(bandId: string, m: Measurement) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  unlinkRoomInputs(bandId,k=>k==="file");
  setState("bands", idx, "measurement", m);
  markDirty();
}

/** Replace the whole selection after validation. Keep REW phases relative
 * to the imported t=0, independently of the driver's host delay. */
export function setBandRew(id:string,traces:import("../lib/rew").RewTrace[],replace:boolean){
  const i=bandIndex(id);
  if(i<0)return;
  const base=traces.find(t=>t.role==="primary");
  batch(()=>{
    const prior=unwrap(state.bands[i].rew??[]);
    unlinkRoomInputs(id,k=>k==="file"?!!base:!traces.some(t=>t.uuid===k&&prior.some(
      old=>old.uuid===k&&old.measurement===unwrap(t.measurement))));
    setState("bands",i,"rew",traces.length?traces:undefined);
    if(replace&&base){
      setState("bands",i,"measurement",null);
      setState("bands",i,"measurement",{...base.measurement});
      setState("bands",i,"measurementFile",null);
      setState("bands",i,"settings",null);
      setState("bands",i,"settings",defaultSettings());
      setState("bands",i,"firResult",null);
      setNeedAutoFit(true);
    }
    markDirty();
  });
}

export function clearBandMeasurement(bandId: string) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  batch(() => {
    unlinkRoomInputs(bandId,()=>true);
    setState("bands", idx, "rew", undefined);
    setState("bands", idx, "measurement", null);
    setState("bands", idx, "measurementFile", null);
    setState("bands", idx, "settings", null);
  });
  markDirty();
}

export function setBandMeasurementFile(bandId: string, filename: string | null) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  setState("bands", idx, "measurementFile", filename);
  markDirty();
}

export function setBandSmoothing(bandId: string, mode: SmoothingMode) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings) return;
  if (state.bands[idx].settings!.smoothing === mode) return;
  // b141.103 (audit 3.9): smoothing is in the history entry — record it.
  pushHistory("Smoothing");
  setState("bands", idx, "settings", "smoothing", mode);
  markDirty();
}

export function setBandDelayInfo(bandId: string, delay: number, distance: number) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings) return;
  setState("bands", idx, "settings", "delay_seconds", delay);
  setState("bands", idx, "settings", "distance_meters", distance);
  markDirty();
}

// Применить компенсацию задержки (сохраняя оригинал для возможности отмены)
export function markBandDelayRemoved(bandId: string, newPhase: number[]) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings || !state.bands[idx].measurement) return;
  // Сохраняем оригинальную фазу перед заменой
  const origPhase = state.bands[idx].measurement!.phase;
  batch(() => {
    if (origPhase && !state.bands[idx].settings!.originalPhase) {
      setState("bands", idx, "settings", "originalPhase", [...origPhase]);
    }
    setState("bands", idx, "measurement", "phase", newPhase);
    setState("bands", idx, "settings", "delay_removed", true);
  });
  markDirty();
}

// Восстановить оригинальную фазу (отключить компенсацию)
export function restoreBandDelay(bandId: string) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings || !state.bands[idx].measurement) return;
  const orig = state.bands[idx].settings!.originalPhase;
  if (orig) {
    setState("bands", idx, "measurement", "phase", [...orig]);
  }
  setState("bands", idx, "settings", "delay_removed", false);
  markDirty();
}


// ---------------------------------------------------------------------------
// Per-band: target / filters
// ---------------------------------------------------------------------------

export function toggleBandTarget(bandId: string) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Toggle target");
  setState("bands", idx, "targetEnabled", !state.bands[idx].targetEnabled);
  markDirty();
}


// Инвертирование полярности полосы (фаза +180°)
export function toggleBandInverted(bandId: string) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Invert polarity");
  setState("bands", idx, "inverted", !state.bands[idx].inverted);
  markDirty();
}

// Связь LP текущей полосы ↔ HP следующей
/** Shared preflight for field edits, plot drags, link buttons and both transports.
 * left is the LP index (-1 for the very first HP). Never mutate on rejection. */
export function crossoverConflict(left: number, hz: number, lp: boolean, hp: boolean) {
  if (lp && !(hz > (state.bands[left]?.target.high_pass?.freq_hz ?? 0)))
    return "ФНЧ должен быть выше ФВЧ / LP must exceed HP";
  if (hp && !(hz < (state.bands[left+1]?.target.low_pass?.freq_hz ?? Infinity)))
    return "ФВЧ должен быть ниже ФНЧ / HP must be below LP";
  return "";
}

export function linkConflict(left: number) {
  const lp = state.bands[left]?.target.low_pass;
  return lp && state.bands[left+1]?.target.high_pass
    ? crossoverConflict(left, lp.freq_hz, true, true) : "";
}

function rejectEdit(message: string) {
  showToast(message, "warn");
  return false;
}

function clearComplement(left: number) {
  if (state.bands[left]?.target.low_pass?.complementary)
    setState("bands", left, "target", "low_pass", "complementary", false);
  if (state.bands[left + 1]?.target.high_pass?.complementary)
    setState("bands", left + 1, "target", "high_pass", "complementary", false);
}

export function toggleBandLinked(bandId: string, editFollows = false) {
  const idx = bandIndex(bandId);
  if (idx < 0 || idx >= state.bands.length - 1) return; // нельзя link последнюю полосу
  const newVal = !state.bands[idx].linkedToNext;
  const problem = newVal && !editFollows && linkConflict(idx);
  if (problem) return rejectEdit(problem);
  pushHistory("Toggle link");
  setState("bands", idx, "linkedToNext", newVal);
  // При включении связи — синхронизируем LP → HP следующей (freq + type + order + linear_phase)
  if (!newVal) clearComplement(idx);
  if (newVal && !editFollows) {
    const lp = state.bands[idx].target.low_pass;
    const nextIdx = idx + 1;
    if (lp && state.bands[nextIdx].target.high_pass) {
      const nextHp = cloneFilterConfig(state.bands[nextIdx].target.high_pass!);
      const lpPlain = cloneFilterConfig(lp);
      setState("bands", nextIdx, "target", "high_pass", null);
      setState("bands", nextIdx, "target", "high_pass", withCrossoverOf(nextHp, lpPlain, { targetIsHp: true }));
    }
  }
  markDirty();
}

// Проверяет, связана ли полоса с предыдущей (т.е. предыдущая имеет linkedToNext=true)
export function isBandLinkedFromPrev(bandId: string): boolean {
  const idx = bandIndex(bandId);
  if (idx <= 0) return false;
  return state.bands[idx - 1].linkedToNext;
}

export function setBandPreset(bandId: string, preset: PresetName) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Apply preset");
  // b141.121 (external audit 2026-10-29): a preset is a tilt and shelves
  // (`detectPreset` compares only those). Replacing the whole target wiped the
  // band's crossovers and level.
  const { tilt_db_per_octave, tilt_ref_freq, low_shelf, high_shelf } = PRESETS[preset]();
  setState("bands", idx, "target", { tilt_db_per_octave, tilt_ref_freq, low_shelf, high_shelf });
  markDirty();
}

export function setBandReferenceLevel(bandId: string, db: number) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Reference level");
  setState("bands", idx, "target", "reference_level_db", db);
  markDirty();
}

export function setBandTilt(bandId: string, dbPerOctave: number) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Target tilt");
  setState("bands", idx, "target", "tilt_db_per_octave", dbPerOctave);
  markDirty();
}

export function setBandLowShelf(bandId: string, shelf: ShelfConfig | null) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Target low shelf");
  const next = shelf ? { freq_hz: shelf.freq_hz, gain_db: shelf.gain_db, q: shelf.q } : null;
  batch(() => {
    if (next && state.bands[idx].target.low_shelf != null) {
      setState("bands", idx, "target", "low_shelf", null);
    }
    setState("bands", idx, "target", "low_shelf", next);
    if (next && !state.bands[idx].targetEnabled) {
      setState("bands", idx, "targetEnabled", true);
    }
  });
  markDirty();
}

export function setBandHighShelf(bandId: string, shelf: ShelfConfig | null) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Target high shelf");
  const next = shelf ? { freq_hz: shelf.freq_hz, gain_db: shelf.gain_db, q: shelf.q } : null;
  batch(() => {
    if (next && state.bands[idx].target.high_shelf != null) {
      setState("bands", idx, "target", "high_shelf", null);
    }
    setState("bands", idx, "target", "high_shelf", next);
    if (next && !state.bands[idx].targetEnabled) {
      setState("bands", idx, "targetEnabled", true);
    }
  });
  markDirty();
}

export function setBandHighPass(bandId: string, config: import("../lib/types").FilterConfig | null) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  const linked = !!state.bands[idx - 1]?.linkedToNext;
  const problem = config && crossoverConflict(idx - 1, config.freq_hz, linked, true);
  if (problem) return rejectEdit(problem);
  pushHistory("Edit crossover");
  // Deep clone to prevent shared reference with LP in SolidJS store
  if (config) config = editedSection(config, state.bands[idx - 1]?.linkedToNext ? state.bands[idx - 1]?.target.low_pass : null);
  else clearComplement(idx - 1);
  batch(() => {
    // Force SolidJS to create a fresh store node by setting to null first.
    // Without this, SolidJS uses mergeStoreNode (in-place update) which
    // preserves shared internal nodes — if HP and LP ever point to the same
    // underlying object, changing one changes both (SolidJS store bug).
    // Setting null → object forces setProperty (fresh node) path.
    if (config && state.bands[idx].target.high_pass != null) {
      setState("bands", idx, "target", "high_pass", null);
    }
    setState("bands", idx, "target", "high_pass", config);
    // Автовключение таргета при включении фильтра
    if (config && !state.bands[idx].targetEnabled) {
      setState("bands", idx, "targetEnabled", true);
    }
    // Пропагация linked: HP → LP предыдущей полосы (freq + type + order + linear_phase)
    if (!_propagating && config && idx > 0 && state.bands[idx - 1].linkedToNext) {
      const prevLp = state.bands[idx - 1].target.low_pass;
      if (prevLp) {
        _propagating = true;
        try {
          const plain = cloneFilterConfig(prevLp);
          setState("bands", idx - 1, "target", "low_pass", null);
          setState("bands", idx - 1, "target", "low_pass", withCrossoverOf(plain, config));
        } finally { _propagating = false; }
      }
    }
  });
  markDirty();
}

export function setBandLowPass(bandId: string, config: import("../lib/types").FilterConfig | null) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  const linked = !!state.bands[idx]?.linkedToNext;
  const problem = config && crossoverConflict(idx, config.freq_hz, true, linked);
  if (problem) return rejectEdit(problem);
  pushHistory("Edit crossover");
  // Deep clone to prevent shared reference with HP in SolidJS store
  if (config) config = editedSection(config, state.bands[idx]?.linkedToNext ? state.bands[idx + 1]?.target.high_pass : null);
  else clearComplement(idx);
  batch(() => {
    // Force fresh store node — see comment in setBandHighPass
    if (config && state.bands[idx].target.low_pass != null) {
      setState("bands", idx, "target", "low_pass", null);
    }
    setState("bands", idx, "target", "low_pass", config);
    if (config && !state.bands[idx].targetEnabled) {
      setState("bands", idx, "targetEnabled", true);
    }
    // Пропагация linked: LP → HP следующей полосы (freq + type + order + linear_phase)
    if (!_propagating && config && state.bands[idx].linkedToNext && idx < state.bands.length - 1) {
      const nextHp = state.bands[idx + 1].target.high_pass;
      if (nextHp) {
        _propagating = true;
        try {
          const plain = cloneFilterConfig(nextHp);
          const synced = withCrossoverOf(plain, config, { targetIsHp: true });
          setState("bands", idx + 1, "target", "high_pass", null);
          setState("bands", idx + 1, "target", "high_pass", synced);
        } finally { _propagating = false; }
      }
    }
  });
  markDirty();
}



// ---------------------------------------------------------------------------
// Per-band: merge source (для интерактивного re-merge)
// ---------------------------------------------------------------------------

export function setBandMergeSource(bandId: string, source: MergeSource) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings) return;
  setState("bands", idx, "settings", "mergeSource", source);
  markDirty();
}

export function updateBandSpliceFreq(bandId: string, freq: number) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings?.mergeSource) return;
  setState("bands", idx, "settings", "mergeSource", "config", "splice_freq", freq);
  markDirty();
}

// ---------------------------------------------------------------------------
// Per-band: floor bounce
// ---------------------------------------------------------------------------


export function toggleBandFloorBounce(bandId: string) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings) return;
  const fb = state.bands[idx].settings!.floorBounce;
  if (fb) {
    setState("bands", idx, "settings", "floorBounce", "enabled", !fb.enabled);
  } else {
    // Включаем с дефолтными значениями; distance берём из distance_meters (вычисленной при отмотке фазы)
    const measDist = state.bands[idx].settings!.distance_meters;
    setState("bands", idx, "settings", "floorBounce", {
      enabled: true,
      speakerHeight: 1.0,
      micHeight: 0.6,
      distance: measDist != null && measDist > 0 ? Math.round(measDist * 100) / 100 : 2.0,
    });
  }
  markDirty();
}

export function updateBandFloorBounceField(
  bandId: string,
  field: "speakerHeight" | "micHeight" | "distance",
  value: number,
) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings?.floorBounce) return;
  setState("bands", idx, "settings", "floorBounce", field, value);
  markDirty();
}

// ---------------------------------------------------------------------------
// Per-band: PEQ auto-align
// ---------------------------------------------------------------------------

export function setBandPeqBands(bandId: string, bands: PeqBand[]) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  setState("bands", idx, "peqBands", bands);
  markDirty();
}

export function removePeqBand(bandId: string, peqIdx: number) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Remove PEQ");
  setState("bands", idx, "peqBands", (prev) => prev.filter((_, i) => i !== peqIdx));
  markDirty();
}

export function clearBandPeqBands(bandId: string) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Clear PEQ");
  batch(() => {
    setState("bands", idx, "peqBands", []);
    setState("bands", idx, "peqOptimizedTarget", null);
  });
  markDirty();
}

export function setBandPeqOptimizedTarget(bandId: string, snapshot: PeqOptimizedTarget | null) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  // Solid merges object writes. A new fit must drop obsolete optional keys.
  batch(() => {
    setState("bands", idx, "peqOptimizedTarget", null);
    if (snapshot) setState("bands", idx, "peqOptimizedTarget", snapshot);
  });
  markDirty();
}

export function addPeqBand(bandId: string, band: PeqBand) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Add PEQ");
  // Добавляем в начало — новый фильтр всегда первая строка таблицы
  setState("bands", idx, "peqBands", (prev) => [band, ...prev]);
  markDirty();
}

export function updatePeqBand(bandId: string, peqIdx: number, patch: Partial<PeqBand>) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  const peq = state.bands[idx].peqBands[peqIdx];
  if (!peq) return;
  pushHistory("PEQ adjust");
  const updated = { ...peq, ...patch };
  setState("bands", idx, "peqBands", peqIdx, updated);
  markDirty();
}

/** Sort PEQ band into its correct position by frequency. Returns new index. */
export function commitPeqBand(bandId: string, peqIdx: number): number {
  const idx = bandIndex(bandId);
  if (idx < 0) return peqIdx;
  // Sort PEQ bands by frequency, return new index of the moved band
  const bands = [...state.bands[idx].peqBands];
  const movedBand = bands[peqIdx];
  bands.sort((a, b) => a.freq_hz - b.freq_hz);
  const newIdx = bands.indexOf(movedBand);
  setState("bands", idx, "peqBands", bands);
  markDirty();
  return newIdx;
}

// ---------------------------------------------------------------------------
// Per-band: Exclusion Zones
// ---------------------------------------------------------------------------

export function addExclusionZone(bandId: string, zone: ExclusionZone) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Exclusion zone");
  setState("bands", idx, "exclusionZones", (prev) => [...prev, zone]);
  markDirty();
}

export function removeExclusionZone(bandId: string, zoneIdx: number) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Exclusion zone");
  setState("bands", idx, "exclusionZones", (prev) => prev.filter((_, i) => i !== zoneIdx));
  markDirty();
}

export function updateExclusionZone(bandId: string, zoneIdx: number, patch: Partial<ExclusionZone>) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Exclusion zone");
  setState("bands", idx, "exclusionZones", zoneIdx, (prev) => ({ ...prev, ...patch }));
  markDirty();
}

// ---------------------------------------------------------------------------
// Per-band: FIR result
// ---------------------------------------------------------------------------

export function setBandFirResult(bandId: string, result: FirResult | null) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  setState("bands", idx, "firResult", result);
  markDirty();
}

export function setBandCrossNormDb(bandId: string, val: number) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  // Guard: don't trigger store update if value unchanged (prevents render loop)
  if (Math.abs(state.bands[idx].crossNormDb - val) < 0.001) return;
  setState("bands", idx, "crossNormDb", val);
}

export function setBandColor(bandId: string, color: string) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  setState("bands", idx, "color", color);
  markDirty();
}

export function setBandAnalysis(bandId: string, analysis: AnalysisResult | null) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings) return;
  setState("bands", idx, "settings", "analysis", analysis);
  setState("bands", idx, "settings", "analysisDismissed", false);
  markDirty();
}

export function setBandAnalysisDismissed(bandId: string, dismissed: boolean) {
  const idx = bandIndex(bandId);
  if (idx < 0 || !state.bands[idx].settings) return;
  setState("bands", idx, "settings", "analysisDismissed", dismissed);
  markDirty();
}

export function setPhaseTrims(id: string, trims: import("../lib/phase-fit").PhaseTrim[]) {
  const i = bandIndex(id);
  if (i < 0) return;
  pushHistory("Phase trim");
  setState("bands", i, "phaseTrims", trims.map(t => ({...t})));
  markDirty();
}

/** Host delay, positive is late. */
export function setAlignmentDelay(bandId: string, seconds: number) {
  const idx = bandIndex(bandId);
  if (idx < 0) return;
  pushHistory("Alignment delay");
  batch(() => {
    setState("bands", idx, "alignmentDelay", seconds);
    markDirty();
  });
}

// ---------------------------------------------------------------------------
// Active plot tab
// ---------------------------------------------------------------------------

export type PlotTab = "freq" | "ir" | "gd" | "export";
export const [plotTab, setPlotTab] = createSignal<PlotTab>("freq");

/** Auto-FIT request after a measurement import (lived in App.tsx until
 *  2026-09-05 — components importing from the root component was an
 *  App ↔ FrequencyPlot/ControlPanel cycle). */
export const [needAutoFit, setNeedAutoFit] = createSignal(false);

// One-shot cleanup of the deleted SUM-mode toggle's localStorage key
// (the toggle itself was removed in b140.15). Best-effort — silent
// failure is fine if storage is unavailable.
try { localStorage.removeItem("phaseforge.sumMode"); } catch (_) { /* ignore */ }

// ---------------------------------------------------------------------------
// Selected PEQ band index (for highlighting on graphs)
// ---------------------------------------------------------------------------

export const [selectedPeqIdx, setSelectedPeqIdx] = createSignal<number | null>(null);
// b141.105 (audit 2026-10-23 §5.5): the selection is an index into the ACTIVE
// band's PEQ list — kept across a band switch it pointed at another band's
// filter, and the wheel then changed that filter's Q. Any change of the
// active band (tab, delete, project load, undo) clears it.
createRoot(() => createEffect(on(() => state.activeBandId, () => setSelectedPeqIdx(null), { defer: true })));
export const [peqDragging, setPeqDragging] = createSignal(false);

// ---------------------------------------------------------------------------
// Export FIR config signals (used by ExportTab + ExportPlot)
// ---------------------------------------------------------------------------

/** b141.103 (audit 2026-10-23 3.2): a project-wide setting saved in the
 *  .pfproj. Its setter marks the project dirty when the value actually
 *  changes — SR/taps/window/FIR/optimizer edits used to be lost on close
 *  without the «unsaved changes» prompt. Not part of undo history (3.1). */
export function settingSignal<T>(initial: T): [Accessor<T>, (v: T) => void] {
  const [get, set] = createSignal<T>(initial);
  const setter = (v: T) => {
    if (Object.is(untrack(get), v)) return;
    set(() => v);
    markSettingsDirty();
  };
  return [get, setter];
}

export const [exportSampleRate, setExportSampleRate] = settingSignal(48000);
export const [exportTaps, setExportTaps] = settingSignal(65536);
export const [exportWindow, setExportWindow] = settingSignal<WindowType>("Blackman");
export const [exportHybridPhase, setExportHybridPhase] = settingSignal(false);
/** b141.134: nested crossovers, off by default (lib/nested-crossovers.ts). */
export const [nestedCrossovers, setNestedCrossovers] = settingSignal(false);
/** b142.1: binary tree topology for nested crossovers (default "center"). */
export const [nestedCrossoversMode, setNestedCrossoversMode] = settingSignal<NestedCrossoverMode>("center");

// FIR optimization settings
export const [firIterations, setFirIterations] = settingSignal(3);
export const [firFreqWeighting, setFirFreqWeighting] = settingSignal(true);
export const [firNarrowbandLimit, setFirNarrowbandLimit] = settingSignal(true);
export const [firNbSmoothingOct, setFirNbSmoothingOct] = settingSignal(0.333);
export const [firNbMaxExcess, setFirNbMaxExcess] = settingSignal(6.0);
export const [firMaxBoost, setFirMaxBoost] = settingSignal(24.0);
export const [firNoiseFloor, setFirNoiseFloor] = settingSignal(-150.0);
/** b141.153: transient peak at the listener, dB SPL — the level the section
 *  pre-ring audibility is judged at («5 полос» DG-016: 105 design, 98 working). */
export const [preRingPeakSpl, setPreRingPeakSpl] = settingSignal(105);

// ---------------------------------------------------------------------------
// Snapshot overlays: frozen curves for visual A/B comparison.
// Per-band Maps — each band has its own set of snapshots.
// Stored at module level so they survive component unmount/remount.
// ---------------------------------------------------------------------------

// b141.5 (audit): the ExportSnapshot subsystem was write-only — superseded
// by PlotSnapshot with tab:"export". Removed.

// --- FrequencyPlot snapshots (per-band, corrected curve) ---
export interface FreqSnapshot {
  label: string;
  freq: number[];
  mag: (number | null)[];
  phase: (number | null)[];
  color: string;
  /** True when `mag` was captured from already-normalized `dBr` chart data
   *  so re-renders do not subtract `zoomCenter` a second time. */
  alreadyNormalized?: boolean;
}

const [_freqSnapMap, _setFreqSnapMap] = createSignal<Map<string, FreqSnapshot[]>>(new Map());

export function freqSnapshots(bandId: string): FreqSnapshot[] {
  return _freqSnapMap().get(bandId) ?? [];
}

export function setFreqSnapshots(bandId: string, snaps: FreqSnapshot[]) {
  const m = new Map(_freqSnapMap());
  if (snaps.length === 0) m.delete(bandId);
  else m.set(bandId, snaps);
  _setFreqSnapMap(m);
}

export function clearAllFreqSnapshots() {
  _setFreqSnapMap(new Map());
}

export function clearAllPlotSnapshots() {
  _setPlotSnapMap(new Map());
}

// Generic plot snapshots for IR/Step, GD, Export tabs
export interface PlotSnapshot {
  label: string;
  color: string;
  tab: "ir" | "gd" | "export";
  // Time-domain data (IR/Step)
  timeMs?: number[];
  impulse?: number[];
  step?: number[];
  // Frequency-domain data (GD, Export)
  freq?: number[];
  gdMs?: number[];
  exportMag?: number[];
  exportPhase?: number[];
}

const [_plotSnapMap, _setPlotSnapMap] = createSignal<Map<string, PlotSnapshot[]>>(new Map());

export function plotSnapshots(bandId: string, tab: string): PlotSnapshot[] {
  return (_plotSnapMap().get(bandId) ?? []).filter(s => s.tab === tab);
}

export function addPlotSnapshot(bandId: string, snap: PlotSnapshot) {
  const m = new Map(_plotSnapMap());
  const existing = m.get(bandId) ?? [];
  m.set(bandId, [...existing, snap]);
  _setPlotSnapMap(m);
}

export function clearPlotSnapshots(bandId: string, tab: string) {
  const m = new Map(_plotSnapMap());
  const existing = m.get(bandId) ?? [];
  const filtered = existing.filter(s => s.tab !== tab);
  if (filtered.length === 0) m.delete(bandId);
  else m.set(bandId, filtered);
  _setPlotSnapMap(m);
}

function deletePlotSnapshotsForBand(bandId: string) {
  if (!_plotSnapMap().has(bandId)) return;
  const m = new Map(_plotSnapMap());
  m.delete(bandId);
  _setPlotSnapMap(m);
}

// ---------------------------------------------------------------------------
// Dirty state: true when project has unsaved changes
// ---------------------------------------------------------------------------

export const [isDirty, setIsDirty] = createSignal(false);
export const [bandsVersion, setBandsVersion] = createSignal(0);
/** b141.103 (audit 3.13): bumped on EVERY change that makes the project
 *  dirty. A save clears the flag only if no change landed while it was
 *  writing (an edit during the await used to be marked as saved). */
let _dirtyGen = 0;
export function dirtyGeneration(): number { return _dirtyGen; }
/** A project-wide setting changed: dirty, but no band content to rebuild. */
export function markSettingsDirty() {
  _dirtyGen++;
  if (!untrack(isDirty)) setIsDirty(true);
}
export function markDirty() {
  markSettingsDirty();
  setBandsVersion(v => v + 1);
}

// Every band's `nested` lists follow the crossovers and the flag. A computed:
// it runs before any effect, so nothing evaluates a band with stale lists. It
// reads `nested` too, so an undo that restores older lists gets them re-derived.
// b141.136: changed lists are band content, and the plot redraws on
// `bandsVersion` only — the flag's own setter does not move it.
createRoot(() => createComputed(() => {
  const wanted = nestedCrossoverSections(state.bands, nestedCrossovers(), nestedCrossoversMode());
  let changed = false;
  wanted.forEach((w, i) => {
    for (const [key, list] of [["high_pass", w.hp], ["low_pass", w.lp]] as const) {
      const section = state.bands[i].target[key];
      if (!section || JSON.stringify(section.nested ?? []) === JSON.stringify(list)) continue;
      setState("bands", i, "target", key, { nested: list.length ? list : undefined });
      changed = true;
    }
  });
  if (changed) setBandsVersion((v) => v + 1);
}));

// ---------------------------------------------------------------------------
// History snapshot helpers (b132): band content only (b141.103, audit 3.1 —
// global export/FIR/optimizer settings are not undone).
// ---------------------------------------------------------------------------

export function _captureBandsLight(label: string): HistoryEntry {
  const lightBands: LightBand[] = state.bands.map((b) => ({
    id: b.id,
    name: b.name,
    peqBands: JSON.parse(JSON.stringify(b.peqBands)),
    target: JSON.parse(JSON.stringify(b.target)),
    targetEnabled: b.targetEnabled,
    inverted: b.inverted,
    linkedToNext: b.linkedToNext,
    alignmentDelay: b.alignmentDelay,
    phaseTrims: b.phaseTrims?.map(t => ({...t})),
    color: b.color,
    exclusionZones: JSON.parse(JSON.stringify(b.exclusionZones)),
    peqOptimizedTarget: b.peqOptimizedTarget
      ? JSON.parse(JSON.stringify(b.peqOptimizedTarget))
      : null,
    bem:b.bem?unwrap(b.bem):undefined,
    ...(label==="REW measurements"?{source:{
      measurement:b.measurement?{...unwrap(b.measurement)}:null,
      measurementFile:b.measurementFile,rew:b.rew?unwrap(b.rew):undefined,
      settings:b.settings?structuredClone(unwrap(b.settings)):null,
    }}:{}),
    smoothing: b.settings?.smoothing ?? null,
  }));
  return {
    bands: lightBands,
    room: state.room?structuredClone(unwrap(state.room)):undefined,
    hqp: state.hqp?structuredClone(unwrap(state.hqp)):undefined,
    geometry: state.geometry?structuredClone(unwrap(state.geometry)):undefined,
    activeBandId: state.activeBandId,
    nextBandNum: state.nextBandNum,
    label,
    ts: Date.now(),
  };
}

export function _applyBandsLight(entry: HistoryEntry): void {
  batch(() => {
    const currentById = new Map(state.bands.map((b) => [b.id, b]));
    // b141.103 (audit 3.6): a band this entry does not hold (undo of «Add
    // band») keeps its heavy parts parked — redo used to bring it back
    // without its measurement.
    const keep = new Set(entry.bands.map((lb) => lb.id));
    for (const b of state.bands) if (!keep.has(b.id)) parkHeavy(b);
    const newBands: BandState[] = entry.bands.map((lb) => {
      const prev = currentById.get(lb.id) ?? parkedHeavy.get(lb.id);
      const cur = lb.source?{...prev,...lb.source,firResult:null}:prev;
      const target = JSON.parse(JSON.stringify(lb.target)) as TargetCurve;
      const peqBands = JSON.parse(JSON.stringify(lb.peqBands));
      const exclusionZones = JSON.parse(JSON.stringify(lb.exclusionZones));
      const peqOptimizedTarget = lb.peqOptimizedTarget
        ? JSON.parse(JSON.stringify(lb.peqOptimizedTarget))
        : null;
      return {
        id: lb.id,
        name: lb.name,
        measurement: cur?.measurement ?? null,
        measurementFile: cur?.measurementFile ?? null,
        rew: cur?.rew,
        bem: lb.bem,
        settings: cur?.settings ?? null,
        target,
        targetEnabled: lb.targetEnabled,
        inverted: lb.inverted,
        linkedToNext: lb.linkedToNext,
        peqBands,
        peqOptimizedTarget,
        exclusionZones,
        firResult: cur?.firResult ?? null,
        crossNormDb: cur?.crossNormDb ?? 0,
        color: lb.color,
        alignmentDelay: lb.alignmentDelay,
        phaseTrims: lb.phaseTrims?.map(t => ({...t})),
      };
    });
    // Reconcile must not mutate the arrays retained by undo/redo.
    if(entry.label==="BEM"){
      for(let i=0;i<state.bands.length;i++)setState("bands",i,"bem",undefined);
    }
    if(entry.label==="REW measurements"){
      for(let i=0;i<state.bands.length;i++){
        setState("bands",i,"measurement",null);
        setState("bands",i,"settings",null);
        setState("bands",i,"rew",undefined);
      }
    }
    // Build a plain AppState literal (no spread of store proxy).
    setState(reconcile({
      bands: newBands,
      activeBandId: entry.activeBandId,
      showPhase: state.showPhase,
      showMag: state.showMag,
      showTarget: state.showTarget,
      nextBandNum: entry.nextBandNum,
      room: entry.room?structuredClone(entry.room):undefined,
      hqp: entry.hqp?structuredClone(entry.hqp):undefined,
      geometry: entry.geometry?structuredClone(entry.geometry):undefined,
    }));
    entry.bands.forEach((lb, i) => {
      if (lb.smoothing && isSmoothingMode(lb.smoothing) && state.bands[i].settings
        && state.bands[i].settings!.smoothing !== lb.smoothing) {
        setState("bands", i, "settings", "smoothing", lb.smoothing);
      }
    });
    // b141.128 (external audit 2026-10-29): the restored list may differ, and an
    // index kept across it moved the highlight and the wheel to another filter.
    setSelectedPeqIdx(null);
    markDirty();
  });
  pruneParked();
}

registerHistoryHooks(_captureBandsLight, _applyBandsLight);

// ---------------------------------------------------------------------------
// Export metrics (set by UnifiedPlot export tab, read by ControlPanel)
// ---------------------------------------------------------------------------

export interface ExportMetrics {
  taps: number; sampleRate: number; window: string; phaseLabel: string;
  peqCount: number; normDb: number; causality: number;
  preRingMs: number; maxMagErr: number; gdRippleMs: number;
  /** b141.37: pre-ring threshold (dB re peak), raised above a loud floor. */
  preRingThresholdDb: number;
  /** Floor raised the threshold — preRingMs is a lower bound. */
  preRingLimited: boolean;
  /** Loudest pre-peak level outside the ring zone; null = no room to measure. */
  floorDb: number | null;
  ringZoneMs: number; ringZoneHz: number | null; ringZoneLinear: boolean;
  /** Passband the magnitude error and GD ripple are taken over. */
  passbandLoHz: number; passbandHiHz: number;
  /** b141.40: zero-phase ultrasonic low-pass corner in the FIR, null if none. */
  ultrasonicLpHz: number | null;
}
export const [exportMetrics, setExportMetrics] = createSignal<ExportMetrics | null>(null);

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

export { state as appState, SUM_ID };
