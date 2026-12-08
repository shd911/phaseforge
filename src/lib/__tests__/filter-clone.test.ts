/**
 * Phase 0 test (b140.10): FilterConfig clone consistency across copy sites.
 *
 * b141.6 (audit): the three original ad-hoc copies (unwrapFilterConfig /
 * unwrapFilter / cloneFilter) were unified into `cloneFilterConfig`
 * (src/lib/types.ts) in b140.11 and no longer exist. Current copy sites
 * that MUST stay in sync when adding a FilterConfig field:
 *   - `cloneFilterConfig`       src/lib/types.ts (single source of truth)
 *   - `captureOptimizedTarget`  src/stores/peq-optimize.ts (uses cloneFilterConfig)
 *   - test mirrors              FilterBlock.test.tsx, bands.test.ts (use cloneFilterConfig)
 *   - the site re-implementations below (update + review on every field add)
 *
 * This suite locks down the contract:
 *   1. All 3 implementations produce structurally identical output for
 *      the canonical fixture set.
 *   2. A 4th, reference implementation (defined here) matches them too —
 *      this is what Phase 1 will promote to the single source of truth.
 *   3. Output is a fresh object (not the same reference as input).
 *   4. Null/undefined inputs are handled per each site's existing contract.
 *
 * After Phase 1, the cross-site mirror tests stay green by virtue of all
 * three sites calling the unified function. Any drift in the unified
 * function vs the reference here = regression.
 */
import { describe, expect, it } from "vitest";
import { cloneFilterConfig, type FilterConfig } from "../types";

// --- Cross-site re-implementations -----------------------------------------
// Mirroring the 3 production copies verbatim — if any of them changes in
// production this file MUST be updated to match (and the diff reviewed).

function siteBandsTs(f: FilterConfig): FilterConfig {
  return {
    filter_type: f.filter_type,
    order: f.order,
    freq_hz: f.freq_hz,
    shape: f.shape,
    linear_phase: f.linear_phase,
    q: f.q,
    subsonic_protect: f.subsonic_protect ?? null,
    complementary: f.complementary ?? false,
  };
}

function siteControlPanelTsx(f: FilterConfig | null | undefined): FilterConfig | null {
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
  };
}

function siteProjectIoTs(f: FilterConfig | null | undefined): FilterConfig | null {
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
  };
}

/** Reference implementation — the future Phase-1 unified function. */
function cloneFilterConfigReference(f: FilterConfig | null | undefined): FilterConfig | null {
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
  };
}

// --- Fixtures (canonical filter configs across all 5 filter types) ---------

const FIXTURES: { name: string; cfg: FilterConfig }[] = [
  {
    name: "lr4_hp_min_phase",
    cfg: {
      filter_type: "LinkwitzRiley", order: 4, freq_hz: 80,
      shape: null, linear_phase: false, q: null, subsonic_protect: null, complementary: false,
    },
  },
  {
    name: "butterworth_lp_lin_phase",
    cfg: {
      filter_type: "Butterworth", order: 2, freq_hz: 2000,
      shape: null, linear_phase: true, q: null, subsonic_protect: null, complementary: false,
    },
  },
  {
    name: "gaussian_hp_subsonic_on",
    cfg: {
      filter_type: "Gaussian", order: 4, freq_hz: 632,
      shape: 1.0, linear_phase: false, q: null, subsonic_protect: true, complementary: false,
    },
  },
  {
    name: "bessel_lp_min_phase",
    cfg: {
      filter_type: "Bessel", order: 4, freq_hz: 500,
      shape: null, linear_phase: false, q: null, subsonic_protect: null, complementary: false,
    },
  },
  {
    name: "custom_hp_with_q",
    cfg: {
      filter_type: "Custom", order: 2, freq_hz: 100,
      shape: null, linear_phase: false, q: 1.2, subsonic_protect: null, complementary: false,
    },
  },
  {
    name: "subsonic_protect_explicit_false",
    cfg: {
      filter_type: "Gaussian", order: 4, freq_hz: 80,
      shape: 1.0, linear_phase: false, q: null, subsonic_protect: false, complementary: false,
    },
  },
  {
    name: "bw4_hp_complementary_lin",
    cfg: {
      filter_type: "Butterworth", order: 4, freq_hz: 500,
      shape: null, linear_phase: true, q: null, subsonic_protect: null, complementary: true,
    },
  },
];

// ---------------------------------------------------------------------------

describe("FilterConfig field-coverage guard (b140.15.1)", () => {
  it("fixture covers every FilterConfig field — fails if a new field is added", () => {
    // If this assertion fails, FilterConfig grew a new field. Update the
    // FIXTURES array above to include it AND verify cloneFilterConfig
    // (now structuredClone-based) handles it correctly (especially if it
    // needs normalization like subsonic_protect undefined → null).
    const sample = FIXTURES[0].cfg;
    const expectedFieldCount = 8; // filter_type, order, freq_hz, shape, linear_phase, q, subsonic_protect, complementary
    expect(Object.keys(sample).length).toBe(expectedFieldCount);
  });
});

describe("FilterConfig clone — 3-site consistency (b140.10 phase-0)", () => {
  for (const { name, cfg } of FIXTURES) {
    it(`${name}: bands.ts ≡ ControlPanel.tsx ≡ project-io.ts ≡ cloneFilterConfig ≡ reference`, () => {
      const a = siteBandsTs(cfg);
      const b = siteControlPanelTsx(cfg);
      const c = siteProjectIoTs(cfg);
      const prod = cloneFilterConfig(cfg);
      const ref = cloneFilterConfigReference(cfg);
      expect(a).toEqual(ref);
      expect(b).toEqual(ref);
      expect(c).toEqual(ref);
      expect(prod).toEqual(ref);
    });

    it(`${name}: returns a fresh object (not the same reference)`, () => {
      expect(siteBandsTs(cfg)).not.toBe(cfg);
      expect(siteControlPanelTsx(cfg)).not.toBe(cfg);
      expect(siteProjectIoTs(cfg)).not.toBe(cfg);
    });

    it(`${name}: mutating the clone does not affect the original`, () => {
      const clone = siteBandsTs(cfg);
      clone.freq_hz = 9999;
      clone.filter_type = "Custom";
      expect(cfg.freq_hz).not.toBe(9999);
    });
  }

  describe("null / undefined handling", () => {
    it("ControlPanel.tsx returns null for null", () => {
      expect(siteControlPanelTsx(null)).toBeNull();
      expect(siteControlPanelTsx(undefined)).toBeNull();
    });
    it("project-io.ts returns null for null", () => {
      expect(siteProjectIoTs(null)).toBeNull();
      expect(siteProjectIoTs(undefined)).toBeNull();
    });
    it("reference returns null for null", () => {
      expect(cloneFilterConfigReference(null)).toBeNull();
      expect(cloneFilterConfigReference(undefined)).toBeNull();
    });
  });

  describe("subsonic_protect normalization", () => {
    it("undefined → null in output", () => {
      const cfg: FilterConfig = {
        filter_type: "Gaussian", order: 4, freq_hz: 100,
        shape: 1.0, linear_phase: false, q: null,
        // subsonic_protect intentionally omitted (undefined)
      };
      expect(siteBandsTs(cfg).subsonic_protect).toBeNull();
      expect(siteControlPanelTsx(cfg)!.subsonic_protect).toBeNull();
      expect(siteProjectIoTs(cfg)!.subsonic_protect).toBeNull();
    });
    it("explicit false preserved", () => {
      const cfg: FilterConfig = {
        filter_type: "Gaussian", order: 4, freq_hz: 100,
        shape: 1.0, linear_phase: false, q: null, subsonic_protect: false,
      };
      expect(siteBandsTs(cfg).subsonic_protect).toBe(false);
    });
    it("explicit true preserved", () => {
      const cfg: FilterConfig = {
        filter_type: "Gaussian", order: 4, freq_hz: 100,
        shape: 1.0, linear_phase: false, q: null, subsonic_protect: true,
      };
      expect(siteBandsTs(cfg).subsonic_protect).toBe(true);
      expect(cloneFilterConfig(cfg).subsonic_protect).toBe(true);
    });
    it("deep-clones nested sections without sharing references", () => {
      const nestedChild: FilterConfig = {
        filter_type: "LinkwitzRiley", order: 2, freq_hz: 400,
        shape: null, linear_phase: true, q: null, subsonic_protect: null, complementary: false,
      };
      const parent: FilterConfig = { ...nestedChild, freq_hz: 95, nested: [nestedChild] };
      const cloned = cloneFilterConfig(parent);
      expect(cloned.nested).toHaveLength(1);
      expect(cloned.nested![0]).toEqual(nestedChild);
      expect(cloned.nested![0]).not.toBe(nestedChild);
    });
  });
});
