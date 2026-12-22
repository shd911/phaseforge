import { invoke } from "@tauri-apps/api/core";
import { exportSampleRate, type BandState } from "../stores/bands";
import { computeConvolverSummary, firExportRequest, wavImpulse } from "../lib/fir-export";
import { evaluateBandFull, evaluateSum } from "../lib/band-evaluator";
import { buildLogGrid } from "../lib/band-evaluator/grid";
import { computeGroupDelay, unwrapDegrees } from "../lib/plot-helpers";
import { analyzePreRing, ringZone } from "../lib/export-metrics";
import { peqRingCost, highQIndices } from "../lib/peq-quality";
import { peqWarning } from "../stores/peq-optimize";
import {bemInfo} from "../lib/bem";
import { band, selected } from "./model";
import { requireThat as guard, type Args } from "./schema";

const page = (a: Args, n: number, base = 0) => {
  const offset = Math.max(0, base + (a.offset ?? 0)),
    end = Math.min(n, offset + (a.limit ?? 256));
  guard(offset < n, "Offset outside available data");
  return { offset, end, total: n, next_offset: end < n ? end : null };
};
async function response(a: Args) {
  const bs = selected(a.band_ids),
    curve = a.curve ?? "corrected",
    sr = exportSampleRate();
  const lo = a.start_hz ?? 20,
    hi = a.end_hz ?? Math.min(20000, sr * 0.475);
  guard(
    !a.frequencies_hz || ![a.start_hz, a.end_hz, a.points].some((x) => x !== undefined),
    "Choose explicit Hz or a log grid",
  );
  const freq: number[] = a.frequencies_hz ?? buildLogGrid(a.points ?? 128, lo, hi);
  guard(
    freq.every((v, i) => v < sr / 2 && (!i || v > freq[i - 1])),
    "Frequencies must increase below Nyquist",
  );
  let mag: number[] | null,
    phase: number[] | null,
    coherent: boolean | null = null;
  let designDelay = false;
  if (bs.length > 1) {
    guard(["corrected", "target"].includes(curve), "Choose one band for this curve");
    const r = await evaluateSum(bs, { freq, sampleRate: sr });
    designDelay = r.targetDelayed;
    mag = curve === "corrected" ? r.sumCorrectedMag : r.sumTargetMag;
    phase = curve === "corrected" ? r.sumCorrectedPhase : r.sumTargetPhase;
    coherent = curve === "corrected" ? r.correctedCoherent : null;
  } else {
    const b = bs[0];
    const r = await evaluateBandFull({
      ...(curve === "fir" ? firExportRequest(b, { omitImpulse: true }) : { band: b }),
      freq,
      sampleRate: sr,
    });
    const pairs: Record<string, Array<number[] | null>> = {
      corrected: [r.correctedMag, r.correctedPhase],
      target: [r.targetMag, r.targetPhase],
      measurement: [r.measurementMag, r.measurementPhase],
      peq: [r.peqMag, r.peqPhase],
      crossover: [r.crossSectionMag, r.crossSectionPhase],
      combined: [r.combinedTargetMag, r.combinedTargetPhase],
      fir: [r.fir?.realizedMag ?? null, r.fir?.realizedPhase ?? null],
    };
    [mag, phase] = pairs[curve];
  }
  guard(mag && mag.length === freq.length, "Curve unavailable for this selection");
  return {
    curve,
    band_ids: bs.map((b) => b.id),
    frequencies_hz: freq,
    magnitude_db: mag,
    phase_deg: phase,
    coherent,
    reference: (curve === "target" ? "Ideal target without PEQ or phase trims. " :
      curve === "corrected" ? "Measurement with PEQ and enabled crossover including phase trims. " :
      curve === "combined" ? "Target with PEQ and phase trims. " : "") +
      (bs.length > 1
        ? curve === "target"
          ? "Coherent ideal sum with polarity, design delay " + (designDelay ? "applied" : "excluded")
          : "Studio normalized sum with host delay and polarity"
        : curve === "fir"
          ? "Normalized FIR before polarity, file latency removed"
          : "Studio band model before host delay and polarity"),
    ...(a.group_delay && phase
      ? {
          group_delay_ms: computeGroupDelay(freq, unwrapDegrees(phase)).gdMs,
          gd_note: "Finite difference on requested grid. Use dense frequencies around the crossover.",
        }
      : {}),
  };
}
async function impulse(a: Args) {
  const bs = selected(a.band_ids),
    sampleRate = exportSampleRate();
  const result =
    bs.length === 1
      ? await evaluateBandFull({ band: bs[0], includeIr: true, sampleRate })
      : await evaluateSum(bs, { includeIr: true, sampleRate });
  const curve: "corrected" | "target" | "measurement" = a.curve ?? "corrected";
  const ir = result.ir?.[curve];
  guard(ir?.impulse.length, "No impulse for that curve");
  const peak = ir.impulse.reduce((i, v, j) => (Math.abs(v) > Math.abs(ir.impulse[i]) ? j : i), 0);
  const p = page(a, ir.impulse.length, a.relative_to_peak ? peak : 0);
  return {
    ...p,
    curve,
    peak_index: peak,
    time_ms: ir.time.slice(p.offset, p.end).map((v) => 1000 * v),
    impulse: ir.impulse.slice(p.offset, p.end),
    step: ir.step.slice(p.offset, p.end),
    next_offset_reference: "absolute",
  };
}
async function firResult(b: BandState) {
  guard(b.targetEnabled, "Target disabled");
  const r = await evaluateBandFull(firExportRequest(b));
  guard(r.fir?.impulse.length, "FIR unavailable");
  return r.fir;
}
async function ringing(b: BandState) {
  const sr = exportSampleRate(),
    m = b.measurement;
  const sections = await Promise.all(
    [b.target.high_pass, b.target.low_pass].map((config, i) =>
      config ? invoke("compute_section_ring", { config, isLowPass: i === 1, sampleRate: sr }) : null,
    ),
  );
  const decay =
    m?.phase?.length && b.peqBands.length
      ? await invoke("compute_peq_net_decay", {
          freq: m.freq,
          magnitude: m.magnitude,
          phase: m.phase,
          peqBands: b.peqBands,
          sampleRate: sr,
        })
      : null;
  const zone = ringZone(b);
  return {
    hp: sections[0],
    lp: sections[1],
    high_q_indices: [...highQIndices(b.peqBands)],
    peq: b.peqBands.map((p) => (p.enabled ? peqRingCost(p, sr) : null)),
    net_decay: decay,
    zone,
    wav: b.targetEnabled ? analyzePreRing((await firResult(b)).impulse, sr, zone.ms) : null,
  };
}
export async function analyze(name: string, a: Args) {
  switch (name) {
    case "response":
      return response(a);
    case "impulse":
      return impulse(a);
    case "ring_report":
      return ringing(band(a.band_id));
    case "export_review":
      return computeConvolverSummary(selected(a.band_ids), { staleOf: peqWarning });
    case "fir_read": {
      const b = band(a.band_id),
        f = await firResult(b),
        p = page(a, f.impulse.length),
        zone = ringZone(b);
      return {
        ...p,
        sample_rate: f.sampleRate,
        delay_samples: f.wavDelaySamples,
        norm_db: f.normDb,
        route: f.route,
        peak_boost_db: f.peakBoostDb,
        zone,
        pre: analyzePreRing(f.impulse, f.sampleRate, zone.ms),
        warnings: f.warnings,
        inverted: b.inverted,
        samples: wavImpulse(f.impulse.slice(p.offset, p.end), b.inverted),
      };
    }
    case "bem_read": {
      const m=band(a.band_id).bem;
      guard(m,"No BEM model for this band");
      const i=m.angles_deg.indexOf(a.angle_deg),n=m.frequencies_hz.length;
      guard(i>=0,"Use an available angle from project_get");
      const p=page(a,n),start=i*n+p.offset,end=i*n+p.end;
      return {...p,...bemInfo(m),angle_deg:a.angle_deg,frequencies_hz:m.frequencies_hz.slice(p.offset,p.end),
        magnitude_db:m.db.slice(start,end),phase_deg:m.phase_deg.slice(start,end),simulated:true};
    }
    case "measurement_read":
    case "measurement_analyze": {
      const b = band(a.band_id),
        trace = a.rew_uuid ? b.rew?.find(t=>t.uuid===a.rew_uuid) : undefined,
        m = a.rew_uuid ? trace?.measurement : b.measurement;
      guard(m, "No measurement");
      if (name === "measurement_analyze")
        return { analysis: await invoke("analyze_measurement", { measurement: m }) };
      const p = page(a, m.freq.length),
        phase = !trace && a.original_phase && b.settings?.delay_removed ? b.settings.originalPhase : m.phase;
      return {
        ...p,
        frequencies_hz: m.freq.slice(p.offset, p.end),
        magnitude_db: m.magnitude.slice(p.offset, p.end),
        phase_deg: phase?.slice(p.offset, p.end) ?? null,
        rew_uuid:trace?.uuid,
        delay_removed: !trace && !a.original_phase && !!b.settings?.delay_removed,
      };
    }
    default:
      throw Error("Unsupported analysis");
  }
}
