import { batch } from "solid-js";
import * as B from "../stores/bands";
import * as H from "../stores/history";
import * as P from "../stores/peq-optimize";
import * as U from "../stores/studio";
import { complementPartnerOk, sectionTypeDefaults } from "../lib/types";
import type { FilterConfig, PeqBand, ExclusionZone } from "../lib/types";
import { band, bands, selected, settings } from "./model";
import { edgeKey } from "../lib/phase-preview";
import { requireThat as guard, type Args } from "./schema";

function group(label: string, f: () => void) {
  H.historyGroup("MCP · " + label, () => batch(f));
}
function hz(v: number) {
  guard(
    v >= 20 && v <= Math.min(30000, B.exportSampleRate() * 0.475),
    "Outside Studio frequency range at current sample rate",
  );
}
function editBands(edits: Args[]) {
  selected(edits.map((e) => e.band_id));
  for (const e of edits) {
    guard(Object.keys(e).length > 1, "Empty band edit");
    if (e.preset) guard(!["tilt_db_oct","low_shelf","high_shelf"].some(k=>k in e), "Choose preset or manual tilt and shelves");
    if (e.smoothing) guard(band(e.band_id).settings, "Band needs a measurement");
    if (e.low_shelf) hz(e.low_shelf.freq_hz);
    if (e.high_shelf) hz(e.high_shelf.freq_hz);
  }
  group("Bands", () => {
    for (const e of edits) {
      const b = band(e.band_id),
        id = b.id;
      if (e.preset) B.setBandPreset(id, e.preset);
      if (e.name) B.renameBand(id, e.name.trim());
      if (e.level_db !== undefined) B.setBandReferenceLevel(id, e.level_db);
      if (e.delay_ms !== undefined) B.setAlignmentDelay(id, e.delay_ms / 1000);
      if (e.inverted !== undefined && b.inverted !== e.inverted) B.toggleBandInverted(id);
      if (e.tilt_db_oct !== undefined) B.setBandTilt(id, e.tilt_db_oct);
      if (e.smoothing) B.setBandSmoothing(id, e.smoothing);
      if ("low_shelf" in e) B.setBandLowShelf(id, e.low_shelf);
      if ("high_shelf" in e) B.setBandHighShelf(id, e.high_shelf);
      if (e.target_enabled !== undefined && b.targetEnabled !== e.target_enabled) B.toggleBandTarget(id);
    }
  });
}
function crossover(a: Args) {
  const b = band(a.band_id),
    i = bands().indexOf(b),
    hp = a.side === "hp";
  const left = bands()[hp ? i - 1 : i],
    right = bands()[hp ? i : i + 1];
  const current = hp ? b.target.high_pass : b.target.low_pass;
  const adjacent = !!(left && right),
    link = a.linked ?? (adjacent && left.linkedToNext);
  guard(adjacent || a.linked === undefined, "No adjacent driver on that side");
  const edits = Object.keys(a).filter(k => !["revision","band_id","side","linked"].includes(k)
    && !(k === "remove" && a.remove === false));
  guard(edits.length || a.linked !== undefined, "Specify a crossover parameter");
  // A pure link operation has the same direction as the UI switch, regardless
  // of which endpoint the client addressed. Never rewrite HP back into LP.
  if (a.linked !== undefined && !edits.length) {
    if (a.linked && left.target.low_pass && right.target.high_pass)
      guard(left.target.low_pass.freq_hz < (right.target.low_pass?.freq_hz ?? Infinity),
        "Linked HP must be below LP");
    if (!!left.linkedToNext !== a.linked)
      group("Crossover link", () => B.toggleBandLinked(left.id));
    return;
  }
  if (a.remove)
    guard(
      Object.keys(a).every((k) => ["revision", "side", "band_id", "remove", "linked"].includes(k)) &&
        !a.linked,
      "Removal cannot include filter edits",
    );
  const partner = hp ? left?.target.low_pass : right?.target.high_pass;
  const mirror = a.complementary === true ? partner : null;
  if (a.complementary === true) {
    guard(link && mirror && complementPartnerOk(mirror), "1 − H needs a linked Custom Q partner ≤ 0.708");
    guard((a.filter_type ?? "Custom") === "Custom" && a.linear_phase !== false &&
      (a.q ?? mirror.q ?? 0.707) === (mirror.q ?? 0.707) &&
      (a.order ?? mirror.order) === mirror.order && (a.freq_hz ?? mirror.freq_hz) === mirror.freq_hz,
      "1 − H must match partner frequency, order and Q and use linear phase");
  }
  const freq = a.freq_hz ?? mirror?.freq_hz ?? current?.freq_hz;
  const type = a.filter_type ?? mirror?.filter_type ?? current?.filter_type ?? "Butterworth";
  const defaults = sectionTypeDefaults(type, hp, current);
  const config: FilterConfig | null = a.remove
    ? null
    : {
        filter_type: type,
        order: a.order ?? mirror?.order ?? current?.order ?? 2,
        freq_hz: freq,
        shape: type === "Gaussian" ? (a.shape ?? defaults.shape) : null,
        q: type === "Custom" ? (a.q ?? (mirror ? mirror.q : current?.q) ?? 0.707) : null,
        linear_phase: mirror ? true : a.linear_phase ?? current?.linear_phase ?? false,
        subsonic_protect:
          hp && type === "Gaussian" ? (a.subsonic_protect ??
            (current?.filter_type === type ? current?.subsonic_protect : defaults.subsonic_protect)) : null,
        complementary: a.complementary ?? (a.filter_type === undefined && !!current?.complementary),
      };
  if (config) {
    hz(freq);
    guard(a.shape === undefined || type === "Gaussian", "Shape M applies to Gaussian");
    guard(a.q === undefined || type === "Custom", "Q applies to Custom");
    guard(
      !a.subsonic_protect || (hp && type === "Gaussian" && freq > 40),
      "Protection needs Gaussian HP above 40 Hz",
    );
    if (!hp || link) guard((left.target.high_pass?.freq_hz ?? 0) < freq, "LP must exceed HP");
    if (hp || link) guard((right.target.low_pass?.freq_hz ?? Infinity) > freq, "HP must be below LP");
    if (link)
      guard(
        hp ? left.target.low_pass : right.target.high_pass,
        "Create the opposite section first with linked=false",
      );
  }
  group("Crossover", () => {
    if (adjacent && !!left.linkedToNext !== !!link) B.toggleBandLinked(left.id, true);
    (hp ? B.setBandHighPass : B.setBandLowPass)(b.id, config);
  });
}
const setters: Record<string, (v: any) => void> = {
  sample_rate: B.setExportSampleRate,
  taps: B.setExportTaps,
  window: B.setExportWindow,
  hybrid: B.setExportHybridPhase,
  nested: B.setNestedCrossovers,
  nested_mode: B.setNestedCrossoversMode,
  iterations: B.setFirIterations,
  freq_weighting: B.setFirFreqWeighting,
  max_boost_db: B.setFirMaxBoost,
  noise_floor_db: B.setFirNoiseFloor,
  peak_spl: B.setPreRingPeakSpl,
  narrowband_limit: B.setFirNarrowbandLimit,
  nb_smoothing_oct: B.setFirNbSmoothingOct,
  nb_max_excess_db: B.setFirNbMaxExcess,
  max_filters: P.setMaxBands,
  tolerance_db: P.setTolerance,
  peq_floor_db: P.setPeqFloor,
  peq_smooth: P.setPeqSmoothFit,
  peq_boost_floor_db: P.setPeqBoostFloor,
  gain_regularization: P.setGainRegularization,
  range_mode: P.setPeqRangeMode,
  low_hz: P.setPeqDirectLow,
  high_hz: P.setPeqDirectHigh,
};
export function edit(name: string, a: Args) {
  switch (name) {
    case "studio_view": {
      const target = a.band_id ? band(a.band_id) : null;
      guard(!a.section || target, "Section requires a band");
      guard(a.tab !== "export" || target, "Export tab needs a band");
      if (a.lower_band_id) {
        const i = bands().indexOf(band(a.lower_band_id));
        guard(
          !target && bands()[i + 1] && !a.matrix && (!a.tab || a.tab === "freq"),
          "Use an adjacent pair on the sum frequency tab",
        );
      }
      batch(() => {
        target ? B.setActiveBand(target.id) : B.setActiveBandSum();
        B.setPlotTab(a.tab ?? "freq");
        U.setMatrix(!!a.matrix);
        U.setEdge(a.lower_band_id ?? null);
        if (a.section) U.selectSection(a.section);
      });
      return;
    }
    case "band_add":
      guard(bands().length < 32, "Band limit");
      group("Add band", () => {
        B.addBand();
        if (a.name) B.renameBand(B.activeBand()!.id, a.name.trim());
      });
      return;
    case "band_remove":
      guard(bands().length > 1, "Cannot remove the only band");
      B.removeBand(band(a.band_id).id);
      return;
    case "band_move":
      guard(a.index < bands().length, "Index out of bounds");
      B.moveBand(bands().indexOf(band(a.band_id)), a.index);
      return;
    case "bands_edit":
      editBands(a.edits);
      return;
    case "crossover_edit":
      crossover(a);
      return;
    case "peq_set": {
      const b = band(a.band_id);
      for (const p of a.filters as PeqBand[]) {
        hz(p.freq_hz);
        guard(
          B.exportHybridPhase() ||
            p.filter_type === "LinkwitzTransform" ||
            (p.gain_db >= -18 && p.gain_db <= 6),
          "Standard PEQ gain range is -18 to +6 dB",
        );
      }
      group("PEQ", () => {
        B.setBandPeqBands(b.id, a.filters);
        B.setBandPeqOptimizedTarget(b.id, null);
        B.setSelectedPeqIdx(null);
      });
      return;
    }
    case "peq_exclusions": {
      const b = band(a.band_id);
      for (const z of a.zones as ExclusionZone[])
        guard(z.startHz >= 20 && z.startHz < z.endHz && z.endHz <= 30000, "Invalid exclusion interval");
      group("Exclusions", () => {
        for (let i = b.exclusionZones.length - 1; i >= 0; i--) B.removeExclusionZone(b.id, i);
        for (const z of a.zones) B.addExclusionZone(b.id, z);
      });
      return;
    }
    case "phase_remove": {
      const b = band(a.lower_band_id),
        c = bands()[bands().indexOf(b) + 1];
      guard(c, "No adjacent driver");
      const key = edgeKey(b, c);
      guard(
        [b, c].some((v) => v.phaseTrims?.some((t) => t.edge === key)),
        "No correction on this crossover",
      );
      group("Phase", () => {
        for (const v of [b, c])
          if (v.phaseTrims)
            B.setPhaseTrims(
              v.id,
              v.phaseTrims.filter((t) => t.edge !== key),
            );
      });
      return;
    }
    case "history_step":
      if (a.direction === "undo") {
        guard(H.canUndo(), "Nothing to undo");
        H.undo();
      } else {
        guard(H.canRedo(), "Nothing to redo");
        H.redo();
      }
      return;
    case "settings_edit": {
      const s = { ...settings(), ...a };
      guard(s.low_hz < s.high_hz, "Invalid fit range");
      const keys = Object.keys(a).filter((k) => k !== "revision");
      guard(keys.length && keys.every((k) => Object.hasOwn(setters, k)), "Missing setting");
      batch(() => keys.forEach((k) => setters[k](a[k])));
      return;
    }
    default:
      throw Error("Unknown edit");
  }
}
