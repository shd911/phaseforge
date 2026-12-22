import {hasDriverData,modernGeometry} from "./geometry";
import { invoke } from "@tauri-apps/api/core";
import { save, open } from "@tauri-apps/plugin-dialog";
import { createSignal, batch } from "solid-js";
import {
  appState,
  resetAppState,
  createBand,
  setActiveBandSum,
  exportSampleRate,
  setExportSampleRate,
  exportTaps,
  setExportTaps,
  exportWindow,
  setExportWindow,
  exportHybridPhase,
  setExportHybridPhase,
  nestedCrossovers,
  setNestedCrossovers,
  nestedCrossoversMode,
  setNestedCrossoversMode,
  isDirty,
  setIsDirty,
  dirtyGeneration,
  setBandMeasurementFile,
  firIterations, setFirIterations,
  firFreqWeighting, setFirFreqWeighting,
  firNarrowbandLimit, setFirNarrowbandLimit,
  firNbSmoothingOct, setFirNbSmoothingOct,
  firNbMaxExcess, setFirNbMaxExcess,
  firMaxBoost, setFirMaxBoost,
  firNoiseFloor, setFirNoiseFloor,
  preRingPeakSpl, setPreRingPeakSpl,
  uniqueBandName,
} from "../stores/bands";
import { MEASUREMENT_COLORS, cloneFilterConfig, migrateDelayConvention } from "../lib/types";
import { isNestedCrossoverMode, type NestedCrossoverMode } from "./nested-crossovers";
import type { FilterConfig } from "../lib/types";
import { tolerance, setTolerance, maxBands, setMaxBands, gainRegularization, setGainRegularization, peqFloor, setPeqFloor, peqSmoothFit, setPeqSmoothFit, peqBoostFloor, setPeqBoostFloor, peqRangeMode, setPeqRangeMode, peqDirectLow, setPeqDirectLow, peqDirectHigh, setPeqDirectHigh } from "../stores/peq-optimize";
import type { AppState, BandState, PerMeasurementSettings, FloorBounceConfig, MergeSource } from "../stores/bands";
import type { Measurement, MergeResult } from "../lib/types";
import { isWindowType, STANDARD_SAMPLE_RATES, STANDARD_TAPS, F_MIN_WORK, F_MAX_WORK } from "../lib/types";
import { isSmoothingMode } from "../stores/bands";
import {clearSeries} from "./measurement-series";
import { clearHistory } from "../stores/history";
import { startSetup,openMatrixWizard,setPlayback } from "../stores/studio";
import {validDraft,type SetupDraft} from "./setup-draft";
import { folders,addPlanFiles } from "./project-folders";
import { showToast } from "./toast";
import { L } from "./i18n";
import { openMeasurementAnalysis } from "../components/MeasurementAnalysisDialog";

// ---------------------------------------------------------------------------
// Signals: project path, project directory, project name
// ---------------------------------------------------------------------------

export const [currentProjectPath, setCurrentProjectPath] = createSignal<string | null>(null);
export const [projectDir, setProjectDir] = createSignal<string | null>(null);
export const [projectName, setProjectName] = createSignal<string | null>(null);

// ---------------------------------------------------------------------------
// Promise-based project name prompt (rendered by ProjectNameDialog)
// ---------------------------------------------------------------------------

export interface ProjectPromptResult {
  guide?: boolean;
  planFiles?: string[];
  outputsNote?: import("./hqp-import").OutputPlan;
  direct?:boolean;
  sampleRate?:number;
  labels?: string[];
  hqp?: import("./hqp").Routing;
  name: string;
  bandCount: number;
}

let _promptResolve: ((val: ProjectPromptResult | null) => void) | null = null;
export const [promptVisible, setPromptVisible] = createSignal(false);
/** "new" = New Project (name + band count), "saveAs" = Save As (name only) */
export const [promptMode, setPromptMode] = createSignal<"new" | "saveAs">("new");

export function showProjectNamePrompt(): Promise<ProjectPromptResult | null> {
  setPromptMode("new");
  setPromptVisible(true);
  return new Promise((resolve) => { _promptResolve = resolve; });
}

/** Show prompt for Save As — only asks for project name, no band count. */
export function showSaveAsPrompt(): Promise<string | null> {
  setPromptMode("saveAs");
  setPromptVisible(true);
  return new Promise((resolve) => {
    _promptResolve = (val) => resolve(val?.name ?? null);
  });
}

export function resolvePrompt(value: ProjectPromptResult | null) {
  setPromptVisible(false);
  _promptResolve?.(value);
  _promptResolve = null;
}

// ---------------------------------------------------------------------------
// Promise-based unsaved-changes dialog (Save / Don't Save / Cancel)
// ---------------------------------------------------------------------------

export type UnsavedDialogResult = "save" | "discard" | "cancel";

let _unsavedResolve: ((val: UnsavedDialogResult) => void) | null = null;
export const [unsavedDialogVisible, setUnsavedDialogVisible] = createSignal(false);

export function showUnsavedChangesDialog(): Promise<UnsavedDialogResult> {
  // Re-entrancy: if a previous dialog is still pending, cancel it so its
  // awaiter unblocks and the slot is free for this new request.
  if (_unsavedResolve) {
    const prev = _unsavedResolve;
    _unsavedResolve = null;
    prev("cancel");
  }
  setUnsavedDialogVisible(true);
  return new Promise((resolve) => { _unsavedResolve = resolve; });
}

export function resolveUnsavedDialog(value: UnsavedDialogResult) {
  setUnsavedDialogVisible(false);
  _unsavedResolve?.(value);
  _unsavedResolve = null;
}

// ---------------------------------------------------------------------------
// Utility: filename helpers
// ---------------------------------------------------------------------------

/** YYMMDD date string */
export function yymmdd(): string {
  const d = new Date();
  const yy = String(d.getFullYear() % 100).padStart(2, "0");
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  return `${yy}${mm}${dd}`;
}

const WIN_RESERVED = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i;

/** Remove filesystem-unsafe characters, strip leading/trailing dots & bidi controls, keep Unicode letters */
export function sanitize(name: string): string {
  let s = name
    .replace(/[<>:"/\\|?*\x00-\x1f\x7f\u200e\u200f\u202a-\u202e\u2066-\u2069]/g, "")
    .replace(/\s+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^[.\-]+|[.\-]+$/g, "")
    .slice(0, 120)
    .replace(/[.\-]+$/g, "");
  if (!s || WIN_RESERVED.test(s)) s = s ? `_${s}` : "untitled";
  return s;
}

/** Last component of a path — `/` or `\\` (b141.103, audit 3.14: Windows). */
export function pathBaseName(p: string): string {
  const i = Math.max(p.lastIndexOf("/"), p.lastIndexOf("\\"));
  return i >= 0 ? p.slice(i + 1) : p;
}

/** Extract project dir and name from a .pfproj path. b141.103 (audit 3.14):
 *  `C:\\…\\Proj.pfproj` split on «/» only gave projectDir = "" — measurements
 *  were not re-imported and the bands opened empty. */
export function deriveProjectInfo(pfprojPath: string): { dir: string; name: string } {
  const i = Math.max(pfprojPath.lastIndexOf("/"), pfprojPath.lastIndexOf("\\"));
  const filename = (i >= 0 ? pfprojPath.slice(i + 1) : pfprojPath) || "project.pfproj";
  const dir = i >= 0 ? pfprojPath.slice(0, i) : "";
  const name = filename.replace(/\.pfproj$/, "");
  return { dir, name };
}

/** Extract a safe filename from a path, stripping directories and rejecting traversal. */
function sanitizeFileName(raw: string): string {
  const name = raw.split("/").pop()?.split("\\").pop() ?? "";
  if (!name || name.includes("..")) return "measurement.txt";
  return name;
}

/** Check that a path does not contain traversal components. */
function isSafePath(p: string): boolean {
  return !p.split("/").includes("..") && !p.split("\\").includes("..");
}

// ---------------------------------------------------------------------------
// Build project data: AppState (camelCase) → ProjectFile (snake_case)
// ---------------------------------------------------------------------------

export interface ProjectFile {
  setup_draft?: SetupDraft;
  room?: import("./fdtd").Room;
  hqp?: import("./hqp").Routing;
  geometry?: import("./geometry").Geometry;
  version: number;
  /** b141.10: present (true) in projects saved with the positive-is-late
   *  alignment-delay convention. Absent => legacy advance convention,
   *  migrated on load via migrateDelayConvention. */
  delay_positive_is_late?: boolean;
  app_name: string;
  project_name?: string | null;
  bands: ProjectBand[];
  active_band_id: string;
  show_phase: boolean;
  show_mag: boolean;
  show_target: boolean;
  next_band_num: number;
  export_sample_rate: number;
  export_taps: number;
  export_window: string;
  active_tab: string;
  export_hybrid_phase?: boolean;
  nested_crossovers?: boolean;
  nested_crossovers_mode?: NestedCrossoverMode;
  peq_tolerance?: number;
  peq_max_bands?: number;
  peq_gain_regularization?: number;
  peq_floor?: number;
  peq_smooth_fit?: boolean;
  peq_boost_floor?: number;
  peq_range_mode?: string;
  peq_direct_low?: number;
  peq_direct_high?: number;
  fir_iterations?: number;
  fir_freq_weighting?: boolean;
  fir_narrowband_limit?: boolean;
  fir_nb_smoothing_oct?: number;
  fir_nb_max_excess_db?: number;
  fir_max_boost_db?: number;
  fir_noise_floor_db?: number;
  prering_peak_spl_db?: number;
  snapshot_id?: string | null;
  snapshot_description?: string | null;
  snapshot_app_version?: string | null;
  snapshot_ts?: string | null;
}

interface ProjectBand {
  bem?: import("./bem").Bem;
  rew?: import("./rew").RewTrace[];
  id: string;
  name: string;
  measurement: any | null;
  measurement_file?: string | null;
  settings: ProjectSettings | null;
  target: any; // TargetCurve already snake_case
  target_enabled: boolean;
  inverted: boolean;
  linked_to_next: boolean;
  peq_bands: any[]; // PeqBand already snake_case
  exclusion_zones?: any[]; // ExclusionZone { startHz, endHz }
  color?: string;
  alignment_delay?: number;
  phase_trims?: import("./phase-fit").PhaseTrim[];
  peq_optimized_target?: import("./types").PeqOptimizedTarget | null;
}

interface ProjectSettings {
  smoothing: string;
  delay_seconds: number | null;
  distance_meters: number | null;
  delay_removed: boolean;
  original_phase: number[] | null;
  floor_bounce: ProjectFloorBounce | null;
  merge_source: ProjectMergeSource | null;
  analysis?: import("./types").AnalysisResult | null;
  analysis_dismissed?: boolean;
}

interface ProjectFloorBounce {
  enabled: boolean;
  speaker_height: number;
  mic_height: number;
  distance: number;
}

interface ProjectMergeSource {
  nf_path: string;
  ff_path: string;
  config: any; // MergeConfig already snake_case
}

function mapSettingsToProject(s: PerMeasurementSettings): ProjectSettings {
  let fb: ProjectFloorBounce | null = null;
  if (s.floorBounce) {
    fb = {
      enabled: s.floorBounce.enabled,
      speaker_height: s.floorBounce.speakerHeight,
      mic_height: s.floorBounce.micHeight,
      distance: s.floorBounce.distance,
    };
  }
  let ms: ProjectMergeSource | null = null;
  if (s.mergeSource) {
    ms = {
      nf_path: s.mergeSource.nfPath,
      ff_path: s.mergeSource.ffPath,
      config: s.mergeSource.config,
    };
  }
  return {
    smoothing: s.smoothing,
    delay_seconds: s.delay_seconds,
    distance_meters: s.distance_meters,
    delay_removed: s.delay_removed,
    original_phase: s.originalPhase,
    floor_bounce: fb,
    merge_source: ms,
    analysis: s.analysis ?? undefined,
    analysis_dismissed: s.analysisDismissed,
  };
}

function mapBandToProject(b: BandState): ProjectBand {
  const isV2 = projectDir() !== null;
  const fromRew=b.rew?.some(t=>t.role==="primary");
  if (isV2 && b.measurement && !b.measurementFile&&!fromRew) {
    console.warn(`[Save] Band "${b.name}": measurement present but no measurementFile — embedding data as fallback`);
  }
  return {
    id: b.id,
    name: b.name,
    // v2: only omit embedded data if measurementFile is set (fallback: embed data without leaking local source_path)
    ...(b.bem?{bem:b.bem}:{}),
    ...(b.rew?.length?{rew:b.rew}:{}),
    measurement: (fromRew&&!b.settings?.delay_removed)||(isV2 && b.measurementFile)
      ? null
      : (b.measurement ? { ...b.measurement, source_path: null } : null),
    measurement_file: isV2 ? b.measurementFile : null,
    settings: b.settings ? mapSettingsToProject(b.settings) : null,
    target: b.target, // already snake_case
    target_enabled: b.targetEnabled,
    inverted: b.inverted,
    linked_to_next: b.linkedToNext,
    peq_bands: b.peqBands, // PeqBand fields already snake_case
    exclusion_zones: b.exclusionZones.length > 0 ? b.exclusionZones : undefined,
    color: b.color,
    alignment_delay: b.alignmentDelay ?? 0,
    ...(b.phaseTrims?.length ? {phase_trims:b.phaseTrims.map(t=>({...t}))} : {}),
    peq_optimized_target: b.peqOptimizedTarget,
  };
}

export function buildProjectData(): ProjectFile {
  const isV2 = projectDir() !== null;
  return {
    ...(appState.geometry?{geometry:appState.geometry}:{}),
    ...(appState.hqp?{hqp:appState.hqp}:{}),
    ...(appState.room?{room:appState.room}:{}),
    version: hasDriverData(appState.geometry)?11:modernGeometry(appState.geometry)?10:appState.room?.links?.length?9:appState.room?8:appState.hqp?7:appState.geometry?.photo || appState.bands.some(b=>b.bem) ? 6 : appState.geometry ? 5 : appState.bands.some(b=>b.rew?.length) ? 4 : appState.bands.some(b=>b.phaseTrims?.length) ? 3 : isV2 ? 2 : 1,
    delay_positive_is_late: true,
    app_name: "PhaseForge",
    project_name: isV2 ? projectName() : null,
    bands: appState.bands.map(mapBandToProject),
    active_band_id: appState.activeBandId,
    show_phase: appState.showPhase,
    show_mag: appState.showMag,
    show_target: appState.showTarget,
    next_band_num: appState.nextBandNum,
    export_sample_rate: exportSampleRate(),
    export_taps: exportTaps(),
    export_window: exportWindow(),
    active_tab: "measurements",
    export_hybrid_phase: exportHybridPhase(),
    nested_crossovers: nestedCrossovers(),
    nested_crossovers_mode: nestedCrossoversMode(),
    peq_tolerance: tolerance(),
    peq_max_bands: maxBands(),
    peq_gain_regularization: gainRegularization(),
    peq_floor: peqFloor(),
    peq_smooth_fit: peqSmoothFit(),
    peq_boost_floor: peqBoostFloor(),
    peq_range_mode: peqRangeMode(),
    peq_direct_low: peqDirectLow(),
    peq_direct_high: peqDirectHigh(),
    fir_iterations: firIterations(),
    fir_freq_weighting: firFreqWeighting(),
    fir_narrowband_limit: firNarrowbandLimit(),
    fir_nb_smoothing_oct: firNbSmoothingOct(),
    fir_nb_max_excess_db: firNbMaxExcess(),
    fir_max_boost_db: firMaxBoost(),
    fir_noise_floor_db: firNoiseFloor(),
    prering_peak_spl_db: preRingPeakSpl(),
  };
}

// ---------------------------------------------------------------------------
// Restore state: ProjectFile (snake_case) → AppState (camelCase)
// ---------------------------------------------------------------------------

function mapSettingsFromProject(s: ProjectSettings): PerMeasurementSettings {
  let fb: FloorBounceConfig | null = null;
  if (s.floor_bounce) {
    fb = {
      enabled: s.floor_bounce.enabled,
      speakerHeight: s.floor_bounce.speaker_height,
      micHeight: s.floor_bounce.mic_height,
      distance: s.floor_bounce.distance,
    };
  }
  let ms: MergeSource | null = null;
  if (s.merge_source) {
    ms = {
      nfPath: s.merge_source.nf_path,
      ffPath: s.merge_source.ff_path,
      config: s.merge_source.config,
    };
  }
  return {
    smoothing: isSmoothingMode(s.smoothing) ? s.smoothing : "off",
    delay_seconds: s.delay_seconds,
    distance_meters: s.distance_meters,
    delay_removed: s.delay_removed,
    originalPhase: s.original_phase,
    floorBounce: fb,
    mergeSource: ms,
    analysis: s.analysis ?? null,
    analysisDismissed: s.analysis_dismissed ?? false,
  };
}

// b140.11: site-local `cloneFilter` removed — replaced by direct calls to
// `cloneFilterConfig` (single source of truth in src/lib/types.ts).

const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$/;

function mapBandFromProject(b: ProjectBand, idx: number): BandState {
  return {
    id: b.id,
    name: b.name,
    rew:b.rew,
    bem:b.bem,
    measurement: b.measurement ? { ...b.measurement, source_path: null } :
      (b.rew?.some(t=>t.role==="primary")?{...b.rew.find(t=>t.role==="primary")!.measurement,source_path:null}:null),
    measurementFile: b.measurement_file ?? null,
    settings: b.settings ? mapSettingsFromProject(b.settings) : null,
    target: {
      ...b.target,
      high_pass: cloneFilterConfig(b.target.high_pass),
      low_pass: cloneFilterConfig(b.target.low_pass),
    },
    targetEnabled: b.target_enabled,
    inverted: b.inverted,
    linkedToNext: b.linked_to_next,
    peqBands: b.peq_bands,
    exclusionZones: b.exclusion_zones ?? [],
    firResult: null, // FIR not saved — recomputed
    crossNormDb: 0,
    color: b.color && HEX_COLOR_RE.test(b.color) ? b.color : MEASUREMENT_COLORS[idx % MEASUREMENT_COLORS.length],
    alignmentDelay: b.alignment_delay ?? 0,
    phaseTrims:b.phase_trims?.map(t=>({...t})),
    peqOptimizedTarget: b.peq_optimized_target ?? null,
  };
}

/** Restore state from a loaded project. For v2, re-import measurements from files. */
export async function restoreState(project: ProjectFile, projDir: string | null) {
  // b141.63: tagged → lands in the log file, so later errors map to a project.
  console.log(`[project] open ${projDir ?? "(no folder)"} · ${project.bands.length} bands · ` +
    `${project.export_sample_rate ?? "?"} Hz / ${project.export_taps ?? "?"} taps`);
  const bands = project.bands.map((b, i) => mapBandFromProject(b, i));
  // b141.66: older projects may carry duplicate band names (see uniqueBandName).
  for (const b of bands) b.name = uniqueBandName(b.name, bands, b.id);
  // b141.10: legacy projects stored alignment delays under the inverted
  // (positive = advance) convention — convert preserving relative timing.
  if (!project.delay_positive_is_late) {
    const legacy = bands.map(b => b.alignmentDelay ?? 0);
    const migrated = migrateDelayConvention(legacy);
    bands.forEach((b, i) => { b.alignmentDelay = migrated[i]; });
    // b141.18 (audit): between b141.10 and b141.17 the marker was lost on save
    // (no field for it in the Rust ProjectFile), so files written by those
    // builds already hold the new convention but carry no flag — and the
    // migration is an involution, so they flipped on every open. Nothing in the
    // file distinguishes them from a genuine legacy project, so say out loud
    // that the delays were converted instead of changing them silently.
    // Compared with the old values: equal delays all become 0 (b141.130).
    if (migrated.some((d, i) => d !== legacy[i])) {
      showToast(
        L("Задержки полос пересчитаны под конвенцию «плюс = позже» — проверьте значения на вкладке Сумма.",
          "Band delays converted to the “plus = later” convention — check them on the Sum tab."),
        "info",
      );
    }
  }
  const missingMeasurements: string[] = [];

  // v2: re-import measurements from files in project folder
  if (project.version >= 2 && projDir) {
    for (const band of bands) {
      // Reject paths with traversal components
      if (band.measurementFile?.includes("..")) {
        console.warn(`Skipping unsafe measurement path: ${band.measurementFile}`);
        band.measurementFile = null;
      }
      if (band.measurementFile) {
        // If this band has merge_source, re-merge NF+FF from stored config
        // instead of importing the single file (which may be only one of the sources)
        const ms = band.settings?.mergeSource;
        if (ms) {
          // Resolve NF/FF paths strictly inside projDir (reject UNC / external absolute paths)
          const normSlashes = (s: string) => s.replace(/\\/g, "/").replace(/\/+$/, "");
          const projPrefix = `${normSlashes(projDir)}/`;
          const isInsideProj = (p: string) => {
            if (p.startsWith("\\\\")) return false;
            const np = normSlashes(p);
            if (np.startsWith("/") || /^[a-zA-Z]:\//.test(np)) {
              return np.toLowerCase().startsWith(projPrefix.toLowerCase());
            }
            return true;
          };
          const resolveFile = async (p: string) => {
            if (isInsideProj(p) && (p.startsWith("/") || /^[a-zA-Z]:[\\/]/.test(p))) {
              const absExists = await invoke<boolean>("check_path_exists", { path: p }).catch(() => false);
              if (absExists) return p;
            }
            const base = sanitizeFileName(p);
            const candidates = isInsideProj(p) && !(p.startsWith("/") || /^[a-zA-Z]:[\\/]/.test(p))
              ? [`${projDir}/${p}`, `${projDir}/inbox/${base}`, `${projDir}/${base}`]
              : [`${projDir}/inbox/${base}`, `${projDir}/${base}`];
            for (const candidate of candidates) {
              const exists = await invoke<boolean>("check_path_exists", { path: candidate }).catch(() => false);
              if (exists) return candidate;
            }
            return `${projDir}/inbox/${base}`;
          };
          try {
            // Validate paths before resolving
            if (!isSafePath(ms.nfPath)) throw new Error(`path traversal detected in nfPath: ${ms.nfPath}`);
            if (!isSafePath(ms.ffPath)) throw new Error(`path traversal detected in ffPath: ${ms.ffPath}`);

            const nfPath = await resolveFile(ms.nfPath);
            const ffPath = await resolveFile(ms.ffPath);
            const result = await invoke<MergeResult>("merge_measurements", {
              nfPath, ffPath, config: ms.config,
            });
            band.measurement = result.measurement;
            // Update merge source with resolved paths
            ms.nfPath = nfPath;
            ms.ffPath = ffPath;
          } catch (e) {
            console.warn(`[Restore] Re-merge failed for band "${band.name}":`, e);
            console.warn(`[Restore] mergeSource:`, JSON.stringify(ms));
            // Fallback: try importing the single measurement file
            try {
              const filePath = `${projDir}/${band.measurementFile}`;
              band.measurement = await invoke<Measurement>("import_measurement", { path: filePath });
            } catch (e2) {
              console.warn(`[Restore] Fallback import also failed:`, e2);
              missingMeasurements.push(band.name);
            }
          }
        } else {
        // Non-merged band: import single measurement file
        let filePath = `${projDir}/${band.measurementFile}`;
        const exists = await invoke<boolean>("check_path_exists", { path: filePath }).catch(() => false);
        if (!exists) {
          // Old project without inbox/: file might be in root
          const baseName = pathBaseName(band.measurementFile);
          const rootPath = `${projDir}/${baseName}`;
          const rootExists = await invoke<boolean>("check_path_exists", { path: rootPath }).catch(() => false);
          if (rootExists) {
            filePath = rootPath;
          }
          // Also try inbox/ in case measurementFile stored without prefix
          if (!rootExists) {
            const inboxPath = `${projDir}/inbox/${baseName}`;
            const inboxExists = await invoke<boolean>("check_path_exists", { path: inboxPath }).catch(() => false);
            if (inboxExists) filePath = inboxPath;
          }
        }
        try {
          const m = await invoke<Measurement>("import_measurement", { path: filePath });
          band.measurement = m;
        } catch (e) {
          console.warn(`Failed to re-import measurement ${band.measurementFile}:`, e);
          missingMeasurements.push(band.name);
        }
        } // end else (non-merged)
        // Re-apply delay compensation for both merged and non-merged bands
        if (band.measurement && band.settings?.delay_removed && band.measurement.phase) {
          try {
            const m = band.measurement;
            if (!m.phase || m.phase.length === 0) {
              console.warn('[IO] skipping delay restore: phase is null or empty');
            } else {
              band.settings.originalPhase = [...m.phase];
              if (band.settings.delay_seconds != null) {
                // Restore saved delay (manual or auto-detected)
                const newPhase = await invoke<number[]>("apply_manual_delay", {
                  freq: m.freq, phase: m.phase, delaySeconds: band.settings.delay_seconds,
                });
                band.measurement.phase = newPhase;
                // distance_meters already loaded from project, don't overwrite
              } else {
                // Fallback: auto-detect (for old projects without saved delay)
                const [newPhase, delay, distance] = await invoke<[number[], number, number]>(
                  "remove_measurement_delay",
                  { freq: m.freq, magnitude: m.magnitude, phase: m.phase, sampleRate: m.sample_rate }
                );
                band.measurement.phase = newPhase;
                band.settings.delay_seconds = delay;
                band.settings.distance_meters = distance;
              }
            }
          } catch (_) {
            band.settings.delay_removed = false;
          }
        }
      }
    }
  }

  const newState: AppState = {
    bands,
    activeBandId: project.active_band_id,
    room:project.room,
    hqp:project.hqp,
    geometry: project.geometry,
    showPhase: true,   // always visible (b82.06)
    showMag: true,     // always visible (b82.06)
    showTarget: true,  // always visible (b82.06)
    nextBandNum: project.next_band_num,
  };

  // Batch all state + signal updates to prevent effects from running
  // with partially restored state (e.g. new bands + old export settings)
  batch(() => {
    resetAppState(newState);
    // b141.6 (audit): defaults for hand-edited / ancient projects — undefined
    // here used to propagate into FirConfig (serde reject) and WAV filenames.
    // 2026-09-05 audit: values outside the dropdown sets left the select
    // blank and (for taps) hit the Rust FFT with a non-power-of-two.
    setExportSampleRate(STANDARD_SAMPLE_RATES.includes(project.export_sample_rate as number) ? project.export_sample_rate : 48000);
    setExportTaps(STANDARD_TAPS.includes(project.export_taps as number) ? project.export_taps : 65536);
    setExportWindow(isWindowType(project.export_window) ? project.export_window : "Blackman");
    setExportHybridPhase(project.export_hybrid_phase ?? false);
    setNestedCrossovers(project.nested_crossovers ?? false);
    setNestedCrossoversMode(isNestedCrossoverMode(project.nested_crossovers_mode) ? project.nested_crossovers_mode : "center");
    setTolerance(project.peq_tolerance ?? 1.0);
    setMaxBands(project.peq_max_bands ?? 20);
    setGainRegularization(project.peq_gain_regularization ?? 0.0);
    setPeqFloor(project.peq_floor ?? 60);
    setPeqSmoothFit(project.peq_smooth_fit ?? true);
    setPeqBoostFloor(project.peq_boost_floor ?? 30);
    setPeqRangeMode(project.peq_range_mode === "direct" ? "direct" : "auto");
    setPeqDirectLow(project.peq_direct_low ?? 20);
    setPeqDirectHigh(project.peq_direct_high ?? F_MAX_WORK);
    // FIR optimization settings
    setFirIterations(project.fir_iterations ?? 3);
    setFirFreqWeighting(project.fir_freq_weighting ?? true);
    setFirNarrowbandLimit(project.fir_narrowband_limit ?? true);
    setFirNbSmoothingOct(project.fir_nb_smoothing_oct ?? 0.333);
    setFirNbMaxExcess(project.fir_nb_max_excess_db ?? 6.0);
    setFirMaxBoost(project.fir_max_boost_db ?? 24.0);
    setFirNoiseFloor(project.fir_noise_floor_db ?? -150.0);
    setPreRingPeakSpl(project.prering_peak_spl_db ?? 105);
    setIsDirty(false);
  });
  if (missingMeasurements.length > 0) {
    const list = missingMeasurements.map((n) => L(`«${n}»`, `“${n}”`)).join(", ");
    showToast(
      L(`Не найдены измерения: ${list}. Полосы загружены без измерений, переимпортируйте файлы вручную.`,
        `Measurements not found: ${list}. Bands loaded without them — re-import the files manually.`),
      "warn",
      10000,
    );
  }
  // Show the analysis dialog at most once per load — first band with
  // findings that hasn't been dismissed.
  for (const b of bands) {
    const a = b.settings?.analysis;
    if (a && !b.settings?.analysisDismissed && a.findings.length > 0 && b.measurement) {
      openMeasurementAnalysis({
        bandId: b.id,
        bandName: b.name,
        fileName: b.measurement.name ?? b.name,
        result: a,
      });
      break;
    }
  }
}

// ---------------------------------------------------------------------------
// Confirm unsaved changes
// ---------------------------------------------------------------------------

export async function confirmIfDirty(): Promise<boolean> {
  if (!isDirty()) return true;
  const result = await showUnsavedChangesDialog();
  if (result === "cancel") return false;
  if (result === "discard") return true;
  try {
    await saveProject();
  } catch (e) {
    console.error("Save before proceeding failed:", e);
    return false;
  }
  return !isDirty();
}

// ---------------------------------------------------------------------------
// Migrate v1 project to v2 folder structure
// ---------------------------------------------------------------------------

async function migrateToV2(pfprojPath: string): Promise<void> {
  const info = deriveProjectInfo(pfprojPath);
  const dir = info.dir;
  // Create standard sub-directories alongside the .pfproj file
  for (const {dir:sub} of folders) {
    await invoke("ensure_dir", { path: `${dir}/${sub}` }).catch(e => console.debug("ensure_dir:", e));
  }
  setProjectDir(dir);
  setProjectName(info.name);
}

// ---------------------------------------------------------------------------
// Copy pending measurements (bands with measurement data but no measurementFile)
// ---------------------------------------------------------------------------

async function copyPendingMeasurements(): Promise<void> {
  const dir = projectDir();
  if (!dir) return;

  // Ensure inbox/ exists (backward compat with old projects)
  await invoke("ensure_dir", { path: `${dir}/inbox` }).catch(e => console.debug("ensure_dir:", e));

  for (const band of appState.bands) {
    if (band.measurement && !band.measurementFile&&!band.rew?.some(t=>t.role==="primary")) {
      const sourcePath = band.measurement.source_path;
      if (!sourcePath) {
        console.warn(`[Save] Band "${band.name}": measurement has no source_path — data will be embedded in project`);
        continue;
      }
      try {
        setBandMeasurementFile(band.id, await copyIntoInbox(dir, sourcePath));
      } catch (e) {
        console.warn(`Failed to copy measurement for ${band.name}:`, e);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

const projectFilters = () => [{ name: L("Проект PhaseForge", "PhaseForge Project"), extensions: ["pfproj"] }];

/** b141.120 (external audit 2026-10-29): `parent/name/` for a new project, or
 *  null after telling the user why not. An existing folder is never reused:
 *  New Project and Save As silently wrote over the `.pfproj` already in it. */
async function createFreshProjectFolder(parentPath: string, name: string): Promise<string | null> {
  try {
    return await invoke<string>("create_project_folder", { parentDir: parentPath, projectName: name });
  } catch (e) {
    console.error("Cannot create project folder:", e);
    const exists = await invoke<boolean>("check_path_exists", { path: `${parentPath}/${name}` }).catch(() => false);
    showToast(exists
      ? L(`Папка «${name}» здесь уже есть, в ней может лежать другой проект. Выберите другое имя или место.`,
        `Folder “${name}” already exists here and may hold another project. Choose another name or place.`)
      : L(`Не удалось создать папку проекта «${name}»: ${e}`, `Could not create project folder “${name}”: ${e}`), "warn", 12000);
    return null;
  }
}

/** Create a new project with folder.
 *  1. Modal dialog for project name
 *  2. Folder picker for parent location
 *  3. Create subfolder → save .pfproj inside */
export async function newProject(): Promise<void> {
  if (!(await confirmIfDirty())) return;

  // 1. Ask project name + band count via HTML modal dialog
  const result = await showProjectNamePrompt();
  if (!result) return; // cancelled
  const parentDir = await chooseProjectParent(result.name);
  if(parentDir)await createNewProjectAt(result,parentDir);
}

export async function chooseProjectParent(trimmedName:string) {
  const parentDir = await open({
    title: L(`Выберите папку для проекта «${trimmedName}»`, `Select location for "${trimmedName}"`),
    directory: true,
    multiple: false,
  });
  return Array.isArray(parentDir)?parentDir[0]:parentDir;
}

export async function prepareWizard(result:ProjectPromptResult,parentPath:string,initial:SetupDraft){
  if(writingProject||wizardSession())return;
  writingProject=true;
  try{return await createNewProjectAt(result,parentPath,initial)}
  finally{writingProject=false}
}

export async function createNewProjectAt(result:ProjectPromptResult,parentPath:string,initial?:SetupDraft){
  const {name:trimmedName,bandCount}=result;
  // Reserve the entire tree before discarding the current in-memory project.
  const folderPath = await createFreshProjectFolder(parentPath, trimmedName);
  if (!folderPath) return;

  // 4. Reset state — create N bands with default crossover filters
  //    Split the working range into equal logarithmic intervals
  const F_MIN = F_MIN_WORK;
  const F_MAX = F_MAX_WORK;
  const logMin = Math.log10(F_MIN);
  const logMax = Math.log10(F_MAX);
  // crossover frequencies: bandCount-1 points dividing the range
  const crossoverFreqs: number[] = [];
  for (let i = 1; i < bandCount; i++) {
    const logF = logMin + (logMax - logMin) * (i / bandCount);
    crossoverFreqs.push(Math.round(Math.pow(10, logF)));
  }

  const defaultFilter = (freq: number): FilterConfig => ({
    filter_type: "LinkwitzRiley",
    order: 4,
    freq_hz: freq,
    shape: null,
    linear_phase: true,
    q: null,
  });

  const bands: BandState[] = [];
  for (let i = 1; i <= bandCount; i++) {
    const b = createBand(i);
    if(result.labels?.[i-1])b.name=result.labels[i-1];
    // HP: все кроме первой полосы
    if (i > 1) {
      b.target.high_pass = defaultFilter(crossoverFreqs[i - 2]);
    }
    // LP: все кроме последней полосы
    if (i < bandCount) {
      b.target.low_pass = defaultFilter(crossoverFreqs[i - 1]);
    }
    b.targetEnabled = true;
    // Все полосы кроме последней — linked к следующей
    if (i < bandCount) b.linkedToNext = true;
    bands.push(b);
  }

  const newState: AppState = {
    bands,
    hqp:result.hqp?{...result.hqp,rows:result.hqp.rows.map((r,i)=>({...r,id:bands[i].id}))}:undefined,
    activeBandId: "__sum__",  // открываем SUM view
    showPhase: true,
    showMag: true,
    showTarget: true,
    nextBandNum: bandCount + 1,
  };
  resetAppState(newState);
  setExportSampleRate(result.sampleRate&&STANDARD_SAMPLE_RATES.includes(result.sampleRate)?result.sampleRate:48000);
  setExportTaps(65536);
  setExportWindow("Blackman");
  // b141.103 (audit 3.7): Standard/Hybrid is a project setting too — a new
  // project used to inherit Hybrid from the previous one.
  setExportHybridPhase(false);
  setNestedCrossovers(false);
  setNestedCrossoversMode("center");
  // Reset FIR optimization signals to defaults
  setFirIterations(3);
  setFirFreqWeighting(true);
  setFirNarrowbandLimit(true);
  setFirNbSmoothingOct(0.333);
  setFirNbMaxExcess(6.0);
  setFirMaxBoost(24.0);
  setFirNoiseFloor(-150.0);
  setPreRingPeakSpl(105);
  // Reset PEQ optimization signals to defaults
  setTolerance(1.0);
  setMaxBands(20);
  setGainRegularization(0.0);
  setPeqFloor(60);
  setPeqSmoothFit(true);
  setPeqBoostFloor(30);
  setPeqRangeMode("auto");
  setPeqDirectLow(20);
  setPeqDirectHigh(F_MAX_WORK);

  // 5. Set project signals — .pfproj goes INSIDE the subfolder
  const folderName = pathBaseName(folderPath) || trimmedName;
  setProjectDir(folderPath);
  setProjectName(folderName);
  const pfprojPath = `${folderPath}/${folderName}.pfproj`;
  setCurrentProjectPath(pfprojPath);
  setIsDirty(false);
  clearSeries();clearHistory();

  // 6. Auto-save initial empty project
  try {
    const project = buildProjectData();
    if(initial){
      const routing={...initial.routing,rows:initial.routing.rows.map((r,i)=>({...r,id:bands[i].id}))};
      project.setup_draft={...initial,routing};
    }
    await invoke("save_project", { path: pfprojPath, project });
    await invoke("add_recent_project", { path: pfprojPath }).catch(() => {});
    if(result.outputsNote){
      const plan={outputs:result.outputsNote.outputs,rows:result.outputsNote.rows.map((row,i)=>({...row,id:bands[i].id}))};
      try{await invoke("save_output_plan",{projectPath:pfprojPath,plan})}
      catch(e){showToast(L("Проект создан, но черновик выходов не сохранён.","Project created, but the output draft could not be saved.")+" "+String(e),"warn",0)}
    }
    if(result.planFiles?.length)await addPlanFiles(pfprojPath,result.planFiles);
    if(currentProjectPath()===pfprojPath){
      if(project.setup_draft){
        startWizardSession(pfprojPath,project.setup_draft);
        return true;
      }
      setPlayback(result.direct?"direct":"hqp");
      if(result.guide)startSetup(2);
      if(result.hqp)openMatrixWizard(true);
    }
  } catch (e) {
    // b141.103 (audit 3.22): said only in the console — the user believed
    // the project existed on disk. Report it and keep it unsaved.
    reportProjectError("сохранить", e);
    setIsDirty(true);
    return false;
  }
}

// While the wizard is open the .pfproj is already valid. Only the explicitly
// confirmed routing can become project.hqp. Draft writes are serialised.
interface WizardSession {path:string;initial:SetupDraft;last:SetupDraft;generation:number}
export const [wizardSession,setWizardSession]=createSignal<WizardSession>();
export const [wizardStatus,setWizardStatus]=createSignal<"saved"|"saving"|"error">("saved");
let writeQueue=Promise.resolve();
let draftTimer:ReturnType<typeof setTimeout>|undefined;
let writingProject=false;
export const projectPreparing=()=>writingProject;
function startWizardSession(path:string,initial:SetupDraft){
  clearTimeout(draftTimer);
  setWizardSession({path,initial,last:initial,generation:dirtyGeneration()});
  setWizardStatus("saved");
}
function checkWizard(session:WizardSession){
  if(session!==wizardSession()||session.path!==currentProjectPath()||session.generation!==dirtyGeneration()
    ||!validDraft(session.last,appState.bands.map(b=>b.id))){
    throw Error(L("Проверьте поля мастера и текущий проект.","Check the wizard fields and current project."));
  }
}
export function queueWizardSave(draft:SetupDraft){
  const session=wizardSession();
  // Native JSON serialization may reorder keys. Reopening a draft must be read-only.
  if(!session)return;
  const previous=session.last;
  if(previous.routing===draft.routing&&previous.method===draft.method&&previous.guide===draft.guide
    &&previous.rate===draft.rate&&previous.rateSource===draft.rateSource
    &&previous.imported===draft.imported&&previous.noteOnly===draft.noteOnly)return;
  session.last=draft;
  setWizardStatus("saving");
  clearTimeout(draftTimer);
  draftTimer=setTimeout(()=>void flushWizard(),300);
}
export async function flushWizard(){
  clearTimeout(draftTimer);
  const session=wizardSession();
  if(!session)return true;
  if(wizardStatus()==="saved")return true;
  writeQueue=writeQueue.then(async()=>{
    if(session!==wizardSession())return;
    const draft=session.last;
    try{
      checkWizard(session);
      await invoke("save_project",{path:session.path,project:{...buildProjectData(),setup_draft:draft}});
      if(session===wizardSession()&&session.last===draft)setWizardStatus("saved");
    }catch(e){
      if(session===wizardSession()){
        setWizardStatus("error");reportProjectError("сохранить",e);
      }
    }
  });
  await writeQueue;
  return session===wizardSession()&&wizardStatus()==="saved";
}
export async function finishWizard(result?:ProjectPromptResult){
  const session=wizardSession();
  if(!session||writingProject)return;
  writingProject=true;
  try{
    if(!await flushWizard())return;
    checkWizard(session);
    if(!result){
      setWizardSession(undefined);
      resolvePrompt(null);
      batch(()=>{setProjectName(null);setProjectDir(null);setCurrentProjectPath(null)});
      return;
    }
    const project=buildProjectData();
    project.export_sample_rate=result.sampleRate??48000;
    project.bands.forEach((b,i)=>{b.name=result.labels![i]});
    if(result.hqp){
      project.hqp=result.hqp;
      project.version=7;
    }
    if(result.outputsNote){
      // Never discard the saved draft when the passive map could not be written.
      const existing=await invoke<import("./hqp-import").OutputPlan|null>("load_output_plan",{projectPath:session.path});
      if(!existing)await invoke("save_output_plan",{projectPath:session.path,plan:result.outputsNote});
      else if(JSON.stringify(existing)!==JSON.stringify(result.outputsNote))
        throw Error(L("В plan/outputs.json есть другая карта. Сохраните её отдельно для продолжения.","A different plan/outputs.json exists. Move it aside before continuing."));
    }
    await invoke("save_project",{path:session.path,project});
    setWizardSession(undefined);
    await restoreState(project,projectDir());
    clearSeries();clearHistory();
    resolvePrompt(null);
    setPlayback(result.direct?"direct":"hqp");
    if(result.guide)startSetup(2);
    if(result.hqp)openMatrixWizard(true);
  }catch(e){reportProjectError("сохранить",e)}
  finally{writingProject=false}
}

/** 2026-09-05 audit: Rust load/save errors (corrupt JSON, newer version,
 *  write-guard rejections, ragged measurements) used to die as unhandled
 *  promise rejections — the user clicked Open and nothing happened. */
export function reportProjectError(what: "открыть" | "сохранить", e: unknown): void {
  const raw = String(e);
  let why = raw;
  if (/newer than supported/i.test(raw)) why = L("проект создан в более новой версии PhaseForge — обновите программу", "the project was made by a newer PhaseForge — update the app");
  else if (/Parse error/i.test(raw)) why = L("файл проекта повреждён или имеет неверный формат", "the project file is damaged or has a wrong format");
  else if (/Read error/i.test(raw)) why = L("файл не найден или недоступен для чтения", "the file is missing or cannot be read");
  else if (/Write error/i.test(raw)) why = L("не удалось записать файл (нет прав или места на диске)", "could not write the file (no permission or disk space)");
  else if (/hidden files|traversal|not allowed/i.test(raw)) why = L("путь недопустим для записи", "the path is not allowed for writing");
  else if (/export_taps|export_sample_rate|measurement|fir_max_boost_db|fir_noise_floor_db|PEQ #|filter order|crossover freq|target level|low_shelf|high_shelf|filter Q|Gaussian shape|alignment_delay/i.test(raw)) why = L("в проекте недопустимые данные: ", "the project holds invalid data: ") + raw;
  console.error(`Project ${what} failed:`, e);
  showToast(L(`Не удалось ${what} проект: ${why}`, `Could not ${what === "открыть" ? "open" : "save"} the project: ${why}`), "warn", 12000);
}

/** Save to current path, or show Save As dialog if no path yet. */
export async function saveProject(): Promise<void> {
  try {
    await saveProjectInner();
  } catch (e) {
    reportProjectError("сохранить", e);
  }
}

export async function saveProjectInner(): Promise<void> {
  const existing = currentProjectPath();
  if (existing) {
    // Migrate v1 → v2: create project folder structure if missing
    if (!projectDir()) {
      await migrateToV2(existing);
    }
    // Copy any pending measurements before saving
    await copyPendingMeasurements();
    await doSave(existing);
    return;
  }
  await saveProjectAsInner();
}

/** Save As: ask name → pick parent folder → create project folder tree → copy files → save. */
export async function saveProjectAs(): Promise<void> {
  try {
    await saveProjectAsInner();
  } catch (e) {
    reportProjectError("сохранить", e);
  }
}

export async function saveProjectAsInner(): Promise<void> {
  // 1. Ask for new project name
  const newName = await showSaveAsPrompt();
  if (!newName) return; // cancelled

  // 2. Pick parent folder
  const parentDir = await open({
    title: L(`Выберите папку для проекта «${newName}»`, `Select location for "${newName}"`),
    directory: true,
    multiple: false,
  });
  if (!parentDir) return; // cancelled
  const parentPath = Array.isArray(parentDir) ? parentDir[0] : parentDir;

  // 3. Create a new project with the standard data folders.
  const newDir = await createFreshProjectFolder(parentPath, newName);
  if (!newDir) return;

  // 4. Copy files from old project folder (if exists)
  const oldDir = projectDir();
  if (oldDir && oldDir !== newDir) {
    for (const {dir:sub} of folders) {
      try {
        await invoke<number>("copy_dir_contents", {
          sourceDir: `${oldDir}/${sub}`,
          destDir: `${newDir}/${sub}`,
        });
      } catch (e) {
        throw new Error(L("Не удалось перенести папку ","Could not copy folder ")+sub+"/ · "+String(e));
      }
    }
  } else if (!oldDir) {
    console.warn("[SaveAs] No previous projectDir — skipping file copy");
  }

  // 5. Update project signals
  // b141.103 (audit 3.21): a failed write used to leave projectDir/name on
  // the new folder while the path stayed on the old project — the next
  // Save wrote the old .pfproj with paths into the new folder. Roll back.
  const prevName = projectName();
  const pendingIds = appState.bands.filter((b) => b.measurement && !b.measurementFile).map((b) => b.id);
  const folderName = pathBaseName(newDir) || newName;
  setProjectDir(newDir);
  setProjectName(folderName);

  try {
    // 6. Copy any pending measurements (bands with data but no measurementFile)
    await copyPendingMeasurements();

    // 7. Save .pfproj inside the new folder
    const pfprojPath = `${newDir}/${folderName}.pfproj`;
    await doSave(pfprojPath);
  } catch (e) {
    setProjectDir(oldDir);
    setProjectName(prevName);
    // Files copied by step 6 live in the new folder only.
    for (const id of pendingIds) setBandMeasurementFile(id, null);
    throw e;
  }
}

async function doSave(path: string): Promise<void> {
  // b141.103 (audit 3.13): the file holds the state read HERE. An edit that
  // lands during the write is not in it — keep the project dirty then.
  const gen = dirtyGeneration();
  const project = buildProjectData();
  await invoke("save_project", { path, project });
  setCurrentProjectPath(path);
  if (dirtyGeneration() === gen) setIsDirty(false);
  // Add to recent projects
  await invoke("add_recent_project", { path }).catch(() => {});
}

/** Show Open dialog, load project. */
export async function loadProject(): Promise<void> {
  if (!(await confirmIfDirty())) return;

  const path = await open({
    title: L("Открыть проект", "Open Project"),
    filters: projectFilters(),
    multiple: false,
    directory: false,
  });
  if (!path) return; // cancelled

  try {
    await doLoad(path as string);
  } catch (e) {
    reportProjectError("открыть", e);
  }
}

/** Load a project from a known path (used by Recent Projects menu). */
export async function loadProjectFromPath(path: string): Promise<void> {
  if (!(await confirmIfDirty())) return;
  try {
    await doLoad(path);
  } catch (e) {
    reportProjectError("открыть", e);
  }
}

async function doLoad(path: string): Promise<void> {
  const project = await invoke<ProjectFile>("load_project", { path });

  // Determine project dir and name
  const info = deriveProjectInfo(path);

  if (project.version >= 2) {
    // v2: project folder mode
    setProjectDir(info.dir);
    setProjectName(project.project_name ?? info.name);
  } else {
    // v1: legacy embedded mode
    setProjectDir(null);
    setProjectName(null);
  }

  await restoreState(project, project.version >= 2 ? info.dir : null);
  setCurrentProjectPath(path);
  clearSeries();clearHistory();
  // Add to recent projects
  await invoke("add_recent_project", { path }).catch(() => {});
  if(currentProjectPath()===path&&project.setup_draft&&!project.hqp&&project.version===2
    &&project.bands.every(b=>!b.measurement&&!b.measurement_file)
    &&validDraft(project.setup_draft,appState.bands.map(b=>b.id))){
    setPromptMode("new");
    startWizardSession(path,project.setup_draft);
    setPromptVisible(true);
  }
}

// ---------------------------------------------------------------------------
// Copy measurement file to project folder (used by import handlers)
// ---------------------------------------------------------------------------

/** Copy a measurement file into the project folder and return the new filename.
 *  Returns null if no project folder is set. */
export async function copyMeasurementToProject(
  sourcePath: string,
  _bandName: string,
): Promise<string | null> {
  const dir = projectDir();
  if (!dir) return null;

  // Ensure inbox/ exists (backward compat)
  await invoke("ensure_dir", { path: `${dir}/inbox` }).catch(e => console.debug("ensure_dir:", e));

  return copyIntoInbox(dir, sourcePath);
}

/** b141.103 (audit 3.12): copy into `inbox/` under a free name — a file of
 *  the same name from another folder gets `_2`, … instead of overwriting the
 *  other band's measurement; the same source again reuses its file.
 *  Returns the project-relative path. */
async function copyIntoInbox(dir: string, sourcePath: string): Promise<string> {
  const name = await invoke<string>("copy_into_project_unique", {
    sourcePath, destDir: `${dir}/inbox`,
  });
  return `inbox/${sanitizeFileName(name)}`;
}

/** Copy NF/FF merge source files to project folder. Returns new filenames. */
export async function copyMergeFilesToProject(
  nfPath: string,
  ffPath: string,
  _bandName: string,
): Promise<{ nfFile: string; ffFile: string } | null> {
  const dir = projectDir();
  if (!dir) return null;

  // Ensure inbox/ exists (backward compat)
  await invoke("ensure_dir", { path: `${dir}/inbox` }).catch(e => console.debug("ensure_dir:", e));

  const nfFile = await copyIntoInbox(dir, nfPath);
  const ffFile = await copyIntoInbox(dir, ffPath);
  return { nfFile, ffFile };
}
