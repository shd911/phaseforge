import { describe, expect, it } from "vitest";
import { comparePeqFit, describeChanges } from "../peq-changes";
import type { PeqOptimizedTarget } from "../types";

function sample(): PeqOptimizedTarget {
  return {
    high_pass: { filter_type: "Gaussian", freq_hz: 120, order: 2, shape: 1.6, q: null, linear_phase: true },
    low_pass: null,
    measurement_key: "42:abc",
    sample_rate: 176400,
    exclusion_zones: [],
    shaping: {
      tilt_db_per_octave: 0,
      tilt_ref_freq: 1000,
      high_shelf: null,
      low_shelf: { freq_hz: 120, q: 0.71, gain_db: 2.1 },
    },
    fit: {
      measurement_name: "original",
      hybrid: true,
      smooth: true,
      range: [24, 18520],
      floor: 80,
      boost_floor: 30,
      max_filters: 20,
      taps: 131072,
      tolerance: 1,
      regularization: 0,
    },
  };
}
describe("PEQ fit comparison", () => {
  it("ignores reordered object fields, inactive flags and float round trip noise", () => {
    const a = sample(),
      b = sample();
    a.shaping = {
      high_shelf: null,
      low_shelf: { q: 0.71, gain_db: 2.1000000000000005, freq_hz: 120 },
      tilt_db_per_octave: 0,
      tilt_ref_freq: 1000,
    };
    a.high_pass!.subsonic_protect = false;
    b.high_pass!.nested = [];
    expect(comparePeqFit(a, b, 0)).toEqual([]);
    b.shaping!.low_shelf!.q = 0.8;
    expect(comparePeqFit(a, b, 0).map((r) => r.field)).toEqual(["low_shelf"]);
  });
  it("gives measurement and rate priority and retains the rest of the list", () => {
    const a = sample(),
      b = sample();
    b.fit!.measurement_name = "new";
    b.measurement_key = "42:def";
    b.sample_rate = 96000;
    b.high_pass!.freq_hz = 100;
    b.fit!.max_filters = 14;
    const changes = comparePeqFit(a, b, 0);
    expect(changes.map((x) => x.level)).toEqual(["critical", "critical", "review", "notice"]);
    const str = describeChanges(changes);
    for (const s of ["original", "new", "176400", "96000", "120", "100", "20 → 14"])
      expect(str).toContain(s);
  });
  it("compares nested section parameters including Q and not only their frequency", () => {
    const a = sample(),
      b = sample();
    a.high_pass!.nested = [{ ...sample().high_pass!, filter_type: "Custom", q: 0.6 }];
    b.high_pass!.nested = [{ ...a.high_pass!.nested[0], q: 0.7 }];
    expect(comparePeqFit(a, b, 0)[0]).toMatchObject({ field: "hp.nested.0", level: "review" });
  });
  it("isolates phase-only edits and detects changes to the fit range", () => {
    const a = sample(),
      b = sample();
    b.high_pass!.linear_phase = false;
    expect(comparePeqFit(a, b, 0)[0].level).toBe("notice");
    b.fit!.range = [55, 19000];
    b.fit!.smooth = false;
    expect(comparePeqFit(a, b, 0).map((c) => c.level)).toEqual(["review", "review", "notice"]);
  });
  it("does not invent historic settings and keeps a missing fingerprint unknown", () => {
    const a = sample(),
      b = sample();
    delete a.fit;
    delete a.measurement_key;
    delete a.sample_rate;
    expect(comparePeqFit(a, b, 0)).toEqual([]);
  });
  it("compares exclusion intervals regardless of order", () => {
    const a = sample(),
      b = sample();
    a.exclusion_zones = [
      { startHz: 45, endHz: 90 },
      { startHz: 150, endHz: 200 },
    ];
    b.exclusion_zones = [...a.exclusion_zones].reverse();
    expect(comparePeqFit(a, b, 0)).toEqual([]);
    b.exclusion_zones.pop();
    expect(comparePeqFit(a, b, 0)[0].level).toBe("review");
  });
});
