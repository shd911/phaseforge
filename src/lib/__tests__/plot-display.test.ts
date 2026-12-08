// b141.104 (audit 2026-10-23, section 4): display rules of the plot.
import { describe, it, expect } from "vitest";
import {
  polarityPhase, polarityAmplitude, peqHandleDb, peqGainAfterDrag, pointInBox,
  fitMagRange, fitExportMagRange, sumGroupDelayMs, phaseSlopeDegPerHz, phaseEnteringSum,
  sumHfRefDelaySeconds, shiftPhaseByRefDelay, maskStopbandPhase,
  captureFreqSnapshotsFromChart, type FreqSnapLegendItem,
} from "../plot-display";
import { exportPhaseLabel } from "../export-metrics";
import { buildLogGrid } from "../band-evaluator/grid";
import { coherentSum } from "../band-evaluator/sum";
import {
  computeGroupDelay, unwrapDegrees, nestedSectionMagDb, bandNestedOverlayMagDb, subsonicMagDb,
} from "../plot-helpers";
import type { FilterConfig } from "../types";

const wrap = (d: number) => d - 360 * Math.round(d / 360);

describe("polarity (4.1/4.2)", () => {
  it("flips phase by 180° only when inverted, keeps wrap gaps", () => {
    expect(polarityPhase([10, null, -170], true)).toEqual([190, null, 10]);
    const ph = [1, 2];
    expect(polarityPhase(ph, false)).toBe(ph);
  });
  it("negates impulse/step only when inverted", () => {
    expect(polarityAmplitude([1, -2], true)).toEqual([-1, 2]);
    expect(polarityAmplitude([1, -2], false)).toEqual([1, -2]);
  });
});

describe("PEQ handle (4.6)", () => {
  it("sits at the filter's own level: full gain for peaking, half for shelves", () => {
    expect(peqHandleDb({ gain_db: 6, filter_type: "Peaking" })).toBe(6);
    expect(peqHandleDb({ gain_db: 6, filter_type: "LowShelf" })).toBe(3);
    expect(peqHandleDb({ gain_db: -8, filter_type: "HighShelf" })).toBe(-4);
  });
  it("drag moves the gain by the cursor travel — no jump, shelf keeps its gain", () => {
    // Grabbed 2 dB off the handle, not moved yet: gain unchanged.
    expect(peqGainAfterDrag(6, 0, "Peaking")).toBe(6);
    expect(peqGainAfterDrag(6, 1.5, "Peaking")).toBe(7.5);
    // Shelf handle at g/2: moving it by +1 dB means +2 dB of gain.
    expect(peqGainAfterDrag(6, 1, "LowShelf")).toBe(8);
    expect(peqGainAfterDrag(20, 10, "HighShelf")).toBe(24);
  });
  it("a filter outside the zoomed range has no handle (b141.137)", () => {
    // wall 10x4 zoomed to 60 Hz: 42.7 Hz landed left of the plot, over the dB labels.
    const box = { left: 175, top: 170, width: 1720, height: 830 };
    expect(pointInBox(75, 303, box)).toBe(false);
    expect(pointInBox(-40, 300, box)).toBe(false);
    expect(pointInBox(736, 1100, box)).toBe(false);
    expect(pointInBox(736, 260, box)).toBe(true);
    expect(pointInBox(175, 170, box)).toBe(true);
    expect(pointInBox(NaN, 260, box)).toBe(false);
  });
});

describe("Y fit (4.12/4.18)", () => {
  it("ignores hidden curves", () => {
    const r = fitMagRange([
      { values: [0, -3, -18], visible: true },
      { values: [-150, -140], visible: false },
    ]);
    expect(r.min).toBe(-20);
  });
  it("keeps the highest visible point on screen", () => {
    const r = fitMagRange([{ values: [-18, 0, 8], visible: true }]);
    expect(r.min).toBe(-20);
    expect(r.max).toBeGreaterThanOrEqual(9);
  });
  it("keeps the old shape when nothing pokes above it", () => {
    expect(fitMagRange([{ values: [-40, 0], visible: true }])).toEqual({ min: -40, max: 10 });
  });
  it("export fit: visible data span + 10 %", () => {
    const r = fitExportMagRange([
      { values: [-30, 0], visible: true },
      { values: [-180], visible: false },
    ])!;
    expect(r.min).toBeCloseTo(-33);
    expect(r.max).toBeCloseTo(3);
    expect(fitExportMagRange([{ values: [1], visible: false }])).toBeNull();
  });
});

describe("export phase label (4.23)", () => {
  const f = (lin: boolean): FilterConfig =>
    ({ filter_type: "LinkwitzRiley", order: 4, freq_hz: 1000, shape: null, linear_phase: lin, q: null } as FilterConfig);
  it("names mixed phase", () => {
    expect(exportPhaseLabel(f(false), f(true), false)).toBe("Mixed-Phase");
    expect(exportPhaseLabel(f(true), f(false), true)).toBe("Mixed-Phase + Subsonic");
  });
  it("keeps the pure cases", () => {
    expect(exportPhaseLabel(f(true), f(true), false)).toBe("Linear-Phase");
    expect(exportPhaseLabel(f(false), null, false)).toBe("Min-Phase");
    expect(exportPhaseLabel(null, null, false)).toBe("Linear-Phase");
    expect(exportPhaseLabel(f(false), f(false), true)).toBe("Min-Phase + Subsonic");
  });
});

describe("Σ group delay (4.7)", () => {
  // Two flat bands, both with 1 ms of time of flight in their phase; the
  // second is aligned 3 ms later. Equal amplitudes: the sum's GD is the
  // mean, 2.5 ms, wherever the sum does not cancel.
  const freq = buildLogGrid(512, 20, 20000);
  const tof = 0.001;
  const band = (delay: number) => ({
    mag: freq.map(() => 0),
    phase: freq.map((f) => wrap(-360 * f * tof)),
    sign: 1 as const,
    delay,
  });
  const parts = [band(0), band(0.003)];

  it("reads 2.5 ms up to 20 kHz on the 512-point grid", () => {
    const gd = sumGroupDelayMs(freq, parts);
    const sum = coherentSum(freq, parts)!;
    let checked = 0;
    for (let j = 0; j < freq.length; j++) {
      if (freq[j] < 10000 || sum.mag[j] < 0) continue; // away from the comb nulls
      expect(gd[j]).toBeCloseTo(2.5, 1);
      checked++;
    }
    expect(checked).toBeGreaterThan(20);
  });

  it("the old unwrap of the summed phase aliased there", () => {
    const sum = coherentSum(freq, parts)!;
    const old = computeGroupDelay(freq, unwrapDegrees(sum.phase)).gdMs;
    let worst = 0;
    for (let j = 0; j < freq.length; j++) {
      if (freq[j] < 12300 || sum.mag[j] < 0) continue;
      worst = Math.max(worst, Math.abs(old[j] - 2.5) / 2.5);
    }
    expect(worst).toBeGreaterThan(0.1);
  });

  it("a single band reduces to its own GD, delay included", () => {
    const gd = sumGroupDelayMs(freq, [band(0.002)]);
    for (let j = 0; j < freq.length; j += 37) expect(gd[j]).toBeCloseTo(3, 3);
    const slope = phaseSlopeDegPerHz(freq, band(0).phase, band(0).mag);
    expect(-slope[400] / 360 * 1000).toBeCloseTo(1, 3);
  });

  it("polarity: an inverted band cancels its twin", () => {
    const inv = { ...band(0), sign: -1 as const };
    const gd = sumGroupDelayMs(freq, [band(0), inv]);
    expect(gd.every((v) => Number.isNaN(v))).toBe(true);
  });
});

describe("phaseEnteringSum (b141.154)", () => {
  it("is the phase a single band contributes to the coherent Σ", () => {
    const freq = buildLogGrid(256, 20, 20000);
    const phase = freq.map((f) => -90 * Math.log10(f / 20));
    const mag = freq.map(() => 0);
    for (const [inv, delay] of [[false, 0], [true, 0.0021], [false, -0.0007]] as const) {
      const sum = coherentSum(freq, [{ mag, phase, sign: inv ? -1 : 1, delay }])!;
      const mine = phaseEnteringSum(freq, phase, inv, delay);
      for (let k = 0; k < freq.length; k++) {
        const d = ((mine[k] - sum.phase[k]) % 360 + 540) % 360 - 180;
        expect(Math.abs(d)).toBeLessThan(1e-6);
      }
    }
  });
});

import { wrapPhase } from "../plot-helpers";

describe("Σ HF phase reference delay & stopband phase masking (a7)", () => {
  const freq = buildLogGrid(512, 20, 30000);

  it("recovers flat 0° HF phase without wraps or null erasure even at 3.5 ms tweeter delay", () => {
    // 2-way linear-phase crossover at 1700 Hz: woofer at 0 ms, tweeter delayed +0.96 ms
    // plus 2.54 ms unremoved time-of-flight (total HF arrival = 3.50 ms).
    const tof = 0.00254;
    const fc = 1700;
    const lpMag = freq.map((f) => -20 * Math.log10(1 + Math.pow(f / fc, 4)));
    const hpMag = freq.map((f) => -20 * Math.log10(1 + Math.pow(fc / f, 4)));
    const parts = [
      { mag: lpMag, phase: freq.map((f) => wrap(-360 * f * (tof + 0.00096))), sign: 1 as const, delay: 0 },
      { mag: hpMag, phase: freq.map((f) => wrap(-360 * f * tof)), sign: 1 as const, delay: 0.00096 },
    ];
    const sum = coherentSum(freq, parts)!;

    // Raw wrapped phase is completely unreadable at HF (dozens of wraps + null gaps above 8 kHz)
    const rawWrapped = wrapPhase(sum.phase);
    const rawHfNulls = freq.filter((f, j) => f >= 10000 && rawWrapped[j] === null).length;
    expect(rawHfNulls).toBeGreaterThan(30);

    // Auto HF reference delay finds 3.50 ms and restores clean flat 0° across 2–30 kHz
    const refSec = sumHfRefDelaySeconds(freq, parts, fc);
    expect(refSec * 1000).toBeCloseTo(3.5, 2);

    const cleanPhase = wrapPhase(shiftPhaseByRefDelay(freq, sum.phase, refSec));
    for (let j = 0; j < freq.length; j++) {
      if (freq[j] < 2000) continue;
      expect(cleanPhase[j]).not.toBeNull();
      expect(Math.abs(cleanPhase[j]!)).toBeLessThan(1.0);
    }
  });

  it("keeps inverted HF polarity at ±180° without spiraling", () => {
    const parts = [{
      mag: freq.map(() => 0),
      phase: freq.map(() => 0),
      sign: -1 as const,
      delay: 0.0012,
    }];
    const sum = coherentSum(freq, parts)!;
    const refSec = sumHfRefDelaySeconds(freq, parts, 1700);
    expect(refSec * 1000).toBeCloseTo(1.2, 3);
    const shifted = shiftPhaseByRefDelay(freq, sum.phase, refSec);
    for (let j = 0; j < freq.length; j++) {
      if (freq[j] < 2000) continue;
      expect(Math.abs(Math.abs(shifted[j]) - 180)).toBeLessThan(0.5);
    }
  });

  it("masks per-band stopband phase below −45 dB of the band's peak", () => {
    const mag = [0, -10, -44.9, -45.1, -90];
    const ph: (number | null)[] = [0, -20, -90, 120, -170];
    expect(maskStopbandPhase(mag, ph, 45)).toEqual([0, -20, -90, null, null]);
  });
});

import { createStore } from "solid-js/store";

describe("band АЧХ WYSIWYG snapshot capture & SolidJS store legend toggling (a8)", () => {
  const palette = ["#a78bfa", "#f472b6", "#22d3ee"];

  it("captures PEQ, FIR, and Thru-FIR (corrfir) — including when only Thru-FIR is visible", () => {
    const chartData = [
      [100, 1000, 10000],          // 0: freq
      [null, 0.2, -0.1],           // 1: Measurement (native only)
      [null, -1.5, 2.0],           // 2: PEQ
      [null, 0.0, 0.1],            // 3: Corrected (native)
      [null, -0.05, 0.35],         // 4: Corr FIR
      [-24.0, -1.5, -0.2],         // 5: FIR
      [-45, 0, 12],                // 6: Corr FIR °
      [-12.0, null, null],         // 7: Corr (ext)
    ];
    const [legend, setLegend] = createStore<FreqSnapLegendItem[]>([
      { label: "Measurement", visible: false, seriesIdx: 1, category: "measurement" },
      { label: "PEQ", visible: false, seriesIdx: 2, category: "peq" },
      { label: "Corrected", visible: true, seriesIdx: 3, category: "corrected" },
      { label: "Corr FIR", visible: true, seriesIdx: 4, category: "corrfir" },
      { label: "FIR", visible: false, seriesIdx: 5, category: "fir" },
      { label: "Corr FIR \u00B0", visible: true, seriesIdx: 6, category: "corrfir" },
      { label: "Corr (ext)", visible: true, seriesIdx: 7, category: "corrected" },
    ]);

    // Toggling "corrected" off via predicate toggles BOTH native and (ext) on a SolidJS store
    for (let i = 0; i < legend.length; i++) {
      if (legend[i].category === "corrected" && !legend[i].label.endsWith("\u00B0")) {
        setLegend(i, "visible", false);
      }
    }
    expect(legend.filter((e) => e.category === "corrected").every((e) => !e.visible)).toBe(true);

    // Only Thru-FIR (Corr FIR + Corr FIR °) is visible → Snap 1 captures it cleanly!
    const snaps1 = captureFreqSnapshotsFromChart(chartData, legend, [], palette);
    expect(snaps1).not.toBeNull();
    expect(snaps1).toHaveLength(1);
    expect(snaps1![0]).toEqual({
      label: "Snap 1",
      freq: [100, 1000, 10000],
      mag: [null, -0.05, 0.35],
      phase: [-45, 0, 12],
      color: "#a78bfa",
      alreadyNormalized: true,
    });

    // Turn Corrected (+ ext) and FIR on, plus an existing snapshot entry in legend:
    // Snap 2 captures Corrected (merged with ext) + Thru-FIR + FIR without re-capturing Snap 1!
    for (let i = 0; i < legend.length; i++) {
      if (legend[i].category === "corrected" || legend[i].category === "fir") {
        setLegend(i, "visible", true);
      }
    }
    const legendWithSnap: FreqSnapLegendItem[] = [
      ...legend,
      { label: "Snap 1", visible: true, seriesIdx: 4, category: "snapshot" },
      { label: "Snap 1 \u00B0", visible: true, seriesIdx: 6, category: "snapshot" },
    ];
    const snaps2 = captureFreqSnapshotsFromChart(chartData, legendWithSnap, snaps1!, palette);
    expect(snaps2).not.toBeNull();
    expect(snaps2!.map((s) => s.label)).toEqual([
      "Snap 1",
      "Snap 2 Corr",
      "Snap 2 FIR\u00D7Meas",
      "Snap 2 FIR",
    ]);
    // Merged native Corrected [null, 0.0, 0.1] + Corr (ext) [-12.0, null, null]
    expect(snaps2![1].mag).toEqual([-12.0, 0.0, 0.1]);
    expect(snaps2![1].color).toBe("#f472b6");
    expect(snaps2![3].mag).toEqual([-24.0, -1.5, -0.2]);
  });

  it("supports phase-only snapshots and returns null when all live curves are hidden", () => {
    const chartData = [
      [100, 1000],
      [0, -3],
      [-90, 45],
    ];
    const legend: FreqSnapLegendItem[] = [
      { label: "FIR", visible: false, seriesIdx: 1, category: "fir" },
      { label: "FIR \u00B0", visible: true, seriesIdx: 2, category: "fir" },
    ];
    const phSnap = captureFreqSnapshotsFromChart(chartData, legend, [], palette);
    expect(phSnap).toHaveLength(1);
    expect(phSnap![0].mag).toEqual([]);
    expect(phSnap![0].phase).toEqual([-90, 45]);

    const hidden = legend.map((e) => ({ ...e, visible: false }));
    expect(captureFreqSnapshotsFromChart(chartData, hidden, phSnap!, palette)).toBeNull();
  });
});

describe("Σ protective & nested filter curve overlays (a9)", () => {
  it("evaluates Linkwitz-Riley and Gaussian nested sections at −6.02 dB at fc and combines HP+LP nested overlays", () => {
    const lr2: FilterConfig = {
      filter_type: "LinkwitzRiley", order: 2, freq_hz: 400, shape: null, linear_phase: true, q: null,
    };
    const gauss: FilterConfig = {
      filter_type: "Gaussian", order: 2, freq_hz: 1700, shape: 1.5, linear_phase: true, q: null,
    };

    // At fc, both LR and Gaussian LP/HP hit −6.0206 dB (amplitude 0.5)
    expect(nestedSectionMagDb([400], lr2, true)[0]).toBeCloseTo(-6.0206, 3);
    expect(nestedSectionMagDb([400], lr2, false)[0]).toBeCloseTo(-6.0206, 3);
    expect(nestedSectionMagDb([1700], gauss, true)[0]).toBeCloseTo(-6.0206, 3);
    expect(nestedSectionMagDb([1700], gauss, false)[0]).toBeCloseTo(-6.0206, 3);

    // Band 2 (95–400 Hz) carrying nested HP @ 40 Hz (or LP @ 1700 Hz) anchored to reference_level_db = 80
    const hpWithNested: FilterConfig = {
      ...lr2, freq_hz: 400, nested: [{ ...lr2, freq_hz: 95 }],
    };
    const lpWithNested: FilterConfig = {
      ...gauss, freq_hz: 1700, nested: [{ ...gauss, freq_hz: 6000 }],
    };
    const overlay = bandNestedOverlayMagDb([95, 1000, 6000], hpWithNested, lpWithNested, 80);
    expect(overlay).not.toBeNull();
    expect(overlay!.summary).toBe("HP 95 + LP 6000");
    // At 1 kHz (well inside 95..6000 Hz passband), overlay sits near 80 dB
    expect(overlay!.mag[1]).toBeGreaterThan(79.9);
    expect(overlay!.mag[1]).toBeLessThanOrEqual(80.0);
    // At 95 Hz and 6000 Hz, nested sections drop by ~6.02 dB from 80 dB
    expect(overlay!.mag[0]).toBeCloseTo(80 - 6.0206, 2);
    expect(overlay!.mag[2]).toBeCloseTo(80 - 6.0206, 2);

    // Non-linear-phase filters or bands without nested sections return null
    expect(bandNestedOverlayMagDb([1000], { ...hpWithNested, linear_phase: false }, null, 0)).toBeNull();
    expect(bandNestedOverlayMagDb([1000], lr2, gauss, 0)).toBeNull();

    // Subsonic Butterworth 8th-order (48 dB/oct) hits −3.01 dB at fc/8
    expect(subsonicMagDb([50], 50)[0]).toBeCloseTo(-3.0103, 3);
  });
});
