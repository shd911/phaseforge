import {revokeWrites} from "./clients";
import {setupStatus} from "../lib/setup";
import {bemInfo} from "../lib/bem";
import {geometryReport,geometryPublic} from "../lib/geometry";
import {summary,timingWarnings,bandTiming} from "../lib/rew";
import * as B from "../stores/bands";
import * as P from "../stores/peq-optimize";
import * as H from "../stores/history";
import { currentProjectPath, projectName, pathBaseName, wizardSession, wizardStatus } from "../lib/project-io";
import { editStamp } from "../lib/phase-preview";
import { requireThat as guard } from "./schema";
import { createSignal } from "solid-js";

type Access = "off" | "read" | "edit";
const disabledKey = "studio.mcp.disabled";
function initialAccess(): Access {
  try {
    return localStorage.getItem(disabledKey) === "1" ? "off" : "read";
  } catch {
    return "read";
  }
}
export const [access, changeAccess] = createSignal<Access>(initialAccess());
export function setAccess(value: Access) {
  // Only an explicit opt-out persists. Edit is always local to this launch.
  try {
    localStorage.setItem(disabledKey, value === "off" ? "1" : "0");
  } catch {
    /* session only */
  }
  if(value!=="edit")revokeWrites();
  changeAccess(value);
}
export const [busy, setBusy] = createSignal("");
const session = Array.from(crypto.getRandomValues(new Uint32Array(3)), (n) => n.toString(36)).join("-");
// Save As changes the destination without necessarily changing the DSP.
let lastPath = currentProjectPath(),
  destination = 0;
export function revision() {
  const path = currentProjectPath();
  if (lastPath !== path) {
    destination++;
    lastPath = path;
  }
  return session + "-" + destination + "-" + editStamp();
}
export const title = () =>
  projectName() ?? (currentProjectPath() ? pathBaseName(currentProjectPath()!) : null);
export const bands = () => B.appState.bands as B.BandState[];
export function band(id: string) {
  const b = bands().find((x) => x.id === id);
  guard(b, "Band not found. Refresh project_get.");
  return b;
}
export function selected(ids?: string[]) {
  if (!ids) return bands();
  guard(new Set(ids).size === ids.length, "Duplicate band");
  ids.forEach(band);
  return bands().filter((b) => ids.includes(b.id));
}
export function settings() {
  return {
    sample_rate: B.exportSampleRate(),
    taps: B.exportTaps(),
    window: B.exportWindow(),
    hybrid: B.exportHybridPhase(),
    nested: B.nestedCrossovers(),
    nested_mode: B.nestedCrossoversMode(),
    iterations: B.firIterations(),
    freq_weighting: B.firFreqWeighting(),
    max_boost_db: B.firMaxBoost(),
    noise_floor_db: B.firNoiseFloor(),
    peak_spl: B.preRingPeakSpl(),
    narrowband_limit: B.firNarrowbandLimit(),
    nb_smoothing_oct: B.firNbSmoothingOct(),
    nb_max_excess_db: B.firNbMaxExcess(),
    max_filters: P.maxBands(),
    tolerance_db: P.tolerance(),
    peq_floor_db: P.peqFloor(),
    peq_smooth: P.peqSmoothFit(),
    peq_boost_floor_db: P.peqBoostFloor(),
    gain_regularization: P.gainRegularization(),
    range_mode: P.peqRangeMode(),
    low_hz: P.peqDirectLow(),
    high_hz: P.peqDirectHigh(),
  };
}
function setupDraft(){
  const session=wizardSession();
  if(!session||session.path!==currentProjectPath())return null;
  const {method,imported,noteOnly,rate,rateSource,routing}=session.last;
  return {save_status:wizardStatus(),method,imported,note_only:noteOnly,sample_rate:rate,
    rate_source:rateSource??null,outputs:routing.outputs||null,
    rows:routing.rows.map(({id,label,left,right})=>({id,label,left,right}))};
}
export function project() {
  return {
    name: title(),
    dirty: B.isDirty(),
    active_band_id: B.activeBand()?.id ?? null,
    tab: B.plotTab(),
    can_undo: H.canUndo(),
    can_redo: H.canRedo(),
    settings: settings(),
    setup:setupStatus(B.appState),
    setup_draft:setupDraft(),
    room:B.appState.room??null,
    hqp:B.appState.hqp??null,
    geometry:geometryPublic(B.appState.geometry),
    speaker_photos:[B.appState.geometry,B.appState.geometry?.other].flatMap(g=>g?[{
      side:g.side??"R",reference:!!g.reference_jpeg,calibrated:!!g.photo,corners:g.photo?.corners??null
    }]:[]),
    has_photo:!!(B.appState.geometry?.reference_jpeg||B.appState.geometry?.other?.reference_jpeg||B.appState.geometry?.photo||B.appState.geometry?.other?.photo),
    attachments_v6:!!B.appState.geometry?.photo||!!B.appState.geometry?.other?.photo||bands().some(b=>!!b.bem),
    geometry_report:B.appState.geometry?geometryReport(B.appState.geometry):null,
    rew_format_v4: bands().some(b=>b.rew?.length),
    timing_warnings:timingWarnings(bands()),
    phase_format_v3: bands().some((b) => !!b.phaseTrims?.length),
    bands: bands().map((b, index) => {
      const m = b.measurement;
      const changes = P.peqChanges(b);
      return {
        id: b.id,
        name: b.name,
        index,
        delay_ms: b.alignmentDelay * 1000,
        inverted: b.inverted,
        linked_to_next: b.linkedToNext,
        target_enabled: b.targetEnabled,
        target: b.target,
        peq: b.peqBands,
        peq_stale: changes.length > 0,
        peq_severity: changes[0]?.level ?? null,
        peq_changes: changes,
        exclusions: b.exclusionZones,
        phase_trims: b.phaseTrims ?? [],
        bem:b.bem?bemInfo(b.bem):null,
        rew:b.rew?.map(summary)??[],
        measurement: m
          ? {
              name: pathBaseName(m.name),
              timing_reference: bandTiming(b),
              rew_header_delay_ms: m.metadata?.rew_delay_ms??null,
              source_smoothing_octaves: m.metadata?.smoothing??null,
              points: m.freq.length,
              hz: [m.freq[0], m.freq.at(-1)],
              sample_rate: m.sample_rate,
              has_phase: !!m.phase?.length,
              delay_removed: !!b.settings?.delay_removed,
              flight_time_ms: b.settings?.delay_seconds == null ? null : b.settings.delay_seconds * 1000,
              smoothing: b.settings?.smoothing,
            }
          : null,
      };
    }),
  };
}
