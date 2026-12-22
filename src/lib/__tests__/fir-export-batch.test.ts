import { describe, it, expect, vi, beforeEach } from "vitest";

const dialogOpen = vi.hoisted(() => vi.fn());
const tauriInvoke = vi.hoisted(() => vi.fn());
const evalFull = vi.hoisted(() => vi.fn());

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: dialogOpen,
  save: vi.fn(),
  ask: vi.fn(async () => true),
}));
vi.mock("@tauri-apps/api/core", () => ({
  invoke: tauriInvoke,
}));
vi.mock("../band-evaluator", () => ({
  evaluateBandFull: evalFull,
}));

import {
  batchWavFileNames,
  exportAllBandsWav,
  formatConvolverSummaryMarkdown,
  type ConvolverSummary,
} from "../fir-export";
import type { BandState } from "../../stores/bands";

function mkBand(over: Partial<BandState> & { id: string; name: string }): BandState {
  return {
    color: "#4a90d9",
    measurement: null,
    measurementFile: null,
    settings: null,
    target: {
      reference_level_db: 0,
      tilt_db_per_octave: 0,
      tilt_ref_freq: 1000,
      high_pass: null,
      low_pass: null,
      low_shelf: null,
      high_shelf: null,
    },
    targetEnabled: true,
    inverted: false,
    linkedToNext: false,
    alignmentDelay: 0,
    peqBands: [],
    exclusionZones: [],
    ...over,
  } as BandState;
}

describe("batchWavFileNames (a5)", () => {
  it("matches single-band WAV naming 1:1 when band driver names are distinct", () => {
    const b1 = mkBand({ id: "1", name: "Band 1 · Sub" });
    const b2 = mkBand({ id: "2", name: "Band 2 · Mid", inverted: true });
    const names = batchWavFileNames([
      { band: b1, route: "iir", sampleRate: 48000, taps: 65536, windowName: "Blackman" },
      { band: b2, route: "cepstral", sampleRate: 48000, taps: 65536, windowName: "Kaiser" },
    ]);
    expect(names).toEqual([
      "Sub_48000_65536_IIR.wav",
      "Mid_48000_65536_Kaiser_INV.wav",
    ]);
  });

  it("disambiguates colliding driver names case-insensitively so batch export never overwrites", () => {
    const b1 = mkBand({ id: "1", name: "Band 1 · Sweep" });
    const b2 = mkBand({ id: "2", name: "Band 2 · sweep" });
    const names = batchWavFileNames([
      { band: b1, route: "cepstral", sampleRate: 96000, taps: 131072, windowName: "Blackman" },
      { band: b2, route: "cepstral", sampleRate: 96000, taps: 131072, windowName: "Blackman" },
    ]);
    expect(names).toEqual([
      "1_Sweep_96000_131072_Blackman.wav",
      "2_sweep_96000_131072_Blackman.wav",
    ]);
  });
});

describe("formatConvolverSummaryMarkdown (a5)", () => {
  it("formats host levels, convolver delays (with shortfall breakdown), and polarity into a Markdown table", () => {
    const summary: ConvolverSummary = {
      sampleRate: 48000,
      taps: 65536,
      windowName: "Blackman",
      skippedBandNames: [],
      rows: [
        {
          bandId: "1",
          bandName: "Sub",
          driverLabel: "Sub",
          bandColor: "#4a90d9",
          fileName: "Sub_48000_65536_IIR.wav",
          savedPath: null,
          route: "iir",
          routeLabel: "IIR",
          phaseLabel: "Min-Phase",
          hostLevelDb: 2.5,
          fileNormDb: 0,
          alignmentDelayMs: 0.82,
          shortfallDelayMs: 12.5,
          convolverDelayMs: 13.32,
          invertedInWav: false,
          floorDb: -150,
          maxMagErrDb: 0.04,
          warnings: ["Tail exceeded N/2"],
        },
        {
          bandId: "2",
          bandName: "Tweeter",
          driverLabel: "Tweeter",
          bandColor: "#22c55e",
          fileName: "Tweeter_48000_65536_Blackman_INV.wav",
          savedPath: null,
          route: "cepstral",
          routeLabel: "Blackman",
          phaseLabel: "Linear-Phase",
          hostLevelDb: -3.0,
          fileNormDb: -1.2,
          alignmentDelayMs: 1.45,
          shortfallDelayMs: 0,
          convolverDelayMs: 1.45,
          invertedInWav: true,
          floorDb: -112,
          maxMagErrDb: 0.12,
          warnings: [],
        },
      ],
    };
    const md = formatConvolverSummaryMarkdown(summary, "5 полос");
    expect(md).toContain("# 5 полос — 48 kHz · 65536 taps · Blackman");
    expect(md).toContain("| Sub | `Sub_48000_65536_IIR.wav` | +2.5 | 13.320 (0.820 + 12.500) | NOR |");
    expect(md).toContain("| Tweeter | `Tweeter_48000_65536_Blackman_INV.wav` | -3.0 | 1.450 | INV (in WAV) |");
  });
});

describe("exportAllBandsWav (a5)", () => {
  beforeEach(() => {
    dialogOpen.mockReset();
    tauriInvoke.mockReset();
    evalFull.mockReset();
    tauriInvoke.mockImplementation(async () => undefined);
    evalFull.mockImplementation(async (req: { band: BandState; fir: { taps: number; sampleRate: number } }) => {
      const taps = req.fir.taps;
      const imp = new Array<number>(taps).fill(0);
      imp[Math.floor(taps / 2)] = 0.75;
      return {
        freq: [20, 100, 1000, 10000],
        targetMag: [0, 0, 0, 0],
        peqMag: [0, 0, 0, 0],
        fir: {
          impulse: imp,
          realizedMag: [0, 0, 0, 0],
          realizedPhase: [0, 0, 0, 0],
          taps,
          sampleRate: req.fir.sampleRate,
          normDb: 0,
          causality: 0.5,
          wavDelaySamples: Math.floor(taps / 2),
          route: req.band.id === "1" ? "iir" : "cepstral",
          ultrasonicLpHz: null,
          devMag: [0, 0, 0, 0],
          devPhase: [0, 0, 0, 0],
          peakBoostDb: 0,
          warnings: [],
        },
      };
    });
  });

  it("returns null without evaluating or writing WAVs when folder picker is cancelled", async () => {
    dialogOpen.mockResolvedValueOnce(null);
    const res = await exportAllBandsWav([mkBand({ id: "1", name: "Sub" })]);
    expect(res).toBeNull();
    expect(evalFull).not.toHaveBeenCalled();
    expect(tauriInvoke).not.toHaveBeenCalledWith("export_fir_wav", expect.anything());
  });

  it("takes an independent copy of phase trims before the export dialog opens", async () => {
    dialogOpen.mockResolvedValueOnce("/tmp/pf-export/");
    const band = mkBand({ id: "2", name: "Band 2 · Mid",
      phaseTrims:[{edge:'["1","2"]', hz:1700, offset:13, slope:5}] });
    const pending = exportAllBandsWav([band]);
    band.phaseTrims![0].offset=52;
    const out = await pending;
    expect(evalFull.mock.calls[0][0].band.phaseTrims[0].offset).toBe(13);
    expect(out!.summary.rows[0].phaseLabel).toContain("φ FIR");
  });

  it("exports all target-enabled bands, skips disabled ones, and bakes INV polarity into WAV samples", async () => {
    dialogOpen.mockResolvedValueOnce("/tmp/pf-export/");
    const b1 = mkBand({ id: "1", name: "Band 1 · Sub", alignmentDelay: 0.0015 });
    const b2 = mkBand({ id: "2", name: "Band 2 · Mid", inverted: true });
    const b3 = mkBand({ id: "3", name: "Band 3 · Disabled", targetEnabled: false });

    const out = await exportAllBandsWav([b1, b2, b3]);
    expect(out).not.toBeNull();
    expect(out!.dir).toBe("/tmp/pf-export");
    expect(out!.summary.skippedBandNames).toEqual(["Band 3 · Disabled"]);
    expect(out!.summary.rows.length).toBe(2);
    expect(out!.summary.rows[0].convolverDelayMs).toBeCloseTo(1.5, 4);

    const wavCalls = tauriInvoke.mock.calls.filter((c) => c[0] === "export_fir_wav");
    expect(wavCalls.length).toBe(2);
    expect(wavCalls[0][1].path).toBe("/tmp/pf-export/Sub_48000_65536_IIR.wav");
    expect(wavCalls[1][1].path).toBe("/tmp/pf-export/Mid_48000_65536_Blackman_INV.wav");
    const peakIdx = Math.floor(wavCalls[0][1].impulse.length / 2);
    expect(wavCalls[0][1].impulse[peakIdx]).toBeCloseTo(0.75, 6);
    expect(wavCalls[1][1].impulse[peakIdx]).toBeCloseTo(-0.75, 6);
  });
});
