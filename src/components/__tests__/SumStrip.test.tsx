// b141.146: the Σ strip under the plot — band columns and crossover cards on
// the real store.
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import { render } from "solid-js/web";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(async () => { throw new Error("no backend"); }) }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ ask: vi.fn(async () => true), open: vi.fn(), save: vi.fn() }));

import SumStrip, { type SumStripProps } from "../SumStrip";
import {
  appState, addBand, removeBand, setBandHighPass, setBandLowPass, toggleBandLinked, toggleBandInverted,
  setNestedCrossovers,
  setNestedCrossoversMode,
} from "../../stores/bands";
import type { FilterConfig } from "../../lib/types";

let dispose: (() => void) | undefined;
afterEach(() => { dispose?.(); dispose = undefined; document.body.innerHTML = ""; });

const lr = (freq: number): FilterConfig =>
  ({ filter_type: "LinkwitzRiley", order: 2, freq_hz: freq, shape: null, linear_phase: false, q: null });

const props = (over: Partial<SumStripProps> = {}): SumStripProps => ({
  visEnabled: () => false,
  pairMode: () => false,
  cell: () => undefined,
  cellPair: () => ({ ir: undefined, step: undefined }),
  toggleCell: () => {},
  toggleColumn: () => {},
  toggleCategory: () => {},
  convDelays: () => ({}),
  xoX: () => ({}),
  hotXo: () => null,
  onHoverXo: () => {},
  ...over,
});

function mount(p: SumStripProps = props()) {
  const host = document.createElement("div");
  document.body.appendChild(host);
  dispose = render(() => <SumStrip {...p} />, host);
}

/** Three bands, crossovers at 200 and 2000 Hz, both linked. */
function threeWay() {
  while (appState.bands.length > 3) removeBand(appState.bands[appState.bands.length - 1].id);
  while (appState.bands.length < 3) addBand();
  const [a, b, c] = appState.bands.map((x) => x.id);
  for (const id of [a, b, c]) { setBandHighPass(id, null); setBandLowPass(id, null); }
  for (const id of [a, b]) if (appState.bands.find((x) => x.id === id)!.linkedToNext) toggleBandLinked(id);
  setBandLowPass(a, lr(200)); setBandHighPass(b, lr(200));
  setBandLowPass(b, lr(2000)); setBandHighPass(c, lr(2000));
  toggleBandLinked(a); toggleBandLinked(b);
  return { a, b, c };
}

const merged = () => document.querySelectorAll("[data-xo-band]");
const freqOf = (card: Element) => (card.querySelector("input.num-field") as HTMLInputElement | null)?.value;

beforeEach(() => { threeWay(); });

describe("SumStrip", () => {
  it("a column per band and a crossover card between each pair", () => {
    mount();
    expect(document.querySelectorAll(".ss-band").length).toBe(3);
    expect(merged().length).toBe(2);
    expect(document.querySelectorAll(".ss-edge").length).toBe(2);
  });

  it("the cards follow the number of bands", () => {
    mount();
    addBand();
    expect(document.querySelectorAll(".ss-band").length).toBe(4);
    // the new band is not linked to its neighbour: its boundary is a split card
    expect(document.querySelectorAll(".ss-xo:not(.ss-edge)").length).toBe(3);
    removeBand(appState.bands[3].id);
    expect(document.querySelectorAll(".ss-band").length).toBe(3);
    expect(document.querySelectorAll(".ss-xo:not(.ss-edge)").length).toBe(2);
  });

  it("a linked crossover is one editor; unlinking splits it in two", () => {
    const { a } = threeWay();
    mount();
    expect(document.querySelectorAll(".ss-xo-split").length).toBe(0);
    toggleBandLinked(a);
    expect(merged().length).toBe(1);
    expect(document.querySelectorAll(".ss-xo-split .filter-block").length).toBe(2);
  });

  it("a card edits the same store the band tabs read — both sides of the link", () => {
    const { a, b } = threeWay();
    mount();
    const card = merged()[0];
    expect(card.getAttribute("data-xo-band")).toBe(a);
    const sel = card.querySelector("select.fb-select") as HTMLSelectElement;
    sel.value = "Butterworth";
    sel.dispatchEvent(new Event("change", { bubbles: true }));
    expect(appState.bands.find((x) => x.id === a)!.target.low_pass!.filter_type).toBe("Butterworth");
    expect(appState.bands.find((x) => x.id === b)!.target.high_pass!.filter_type).toBe("Butterworth");
  });

  it("a store change shows in the card", () => {
    const { a } = threeWay();
    mount();
    setBandLowPass(a, lr(250));
    expect(freqOf(merged()[0])).toContain("250");
  });

  it("polarity button writes the band's own flag", () => {
    const { b } = threeWay();
    mount();
    const col = document.querySelectorAll(".ss-band")[1];
    const btn = col.querySelector(".invert-toggle") as HTMLButtonElement;
    const before = appState.bands.find((x) => x.id === b)!.inverted;
    btn.click();
    expect(appState.bands.find((x) => x.id === b)!.inverted).toBe(!before);
    expect(btn.textContent).toBe(!before ? "INV" : "NOR");
    toggleBandInverted(b);
  });

  it("hovering a crossover card reports its band; the plot's hover lights the card", () => {
    const { a } = threeWay();
    const seen: (string | null)[] = [];
    mount(props({ hotXo: () => a, onHoverXo: (id) => seen.push(id) }));
    const card = merged()[0] as HTMLElement;
    expect(card.classList.contains("ss-xo-hot")).toBe(true);
    card.dispatchEvent(new MouseEvent("mouseenter"));
    card.dispatchEvent(new MouseEvent("mouseleave"));
    // Solid delegates mouseenter/leave as non-bubbling native listeners.
    expect(seen).toEqual([a, null]);
  });

  it("curve cells call back with the plot's legend entry", () => {
    const entry = { visible: true, color: "#fff", dash: false };
    const toggled: unknown[] = [];
    mount(props({
      visEnabled: () => true,
      cell: (col, cat) => (col === "Σ" && cat === "corrected" ? entry : undefined),
      toggleCell: (e) => toggled.push(e),
    }));
    const btns = document.querySelectorAll(".ss-sigma .legend-item");
    expect(btns.length).toBe(1);
    (btns[0] as HTMLButtonElement).click();
    expect(toggled).toEqual([entry]);
  });

  it("band eye button reflects bandIncluded state (for Σ IR/GD exclusion)", () => {
    const secondName = appState.bands[1].name;
    mount(props({
      visEnabled: () => true,
      bandIncluded: (name) => name !== secondName,
    }));
    const eyes = document.querySelectorAll(".ss-band .ss-eye");
    expect(eyes.length).toBe(3);
    expect(eyes[0].classList.contains("ss-eye-off")).toBe(false);
    expect(eyes[0].getAttribute("aria-pressed")).toBe("true");
    expect(eyes[1].classList.contains("ss-eye-off")).toBe(true);
    expect(eyes[1].getAttribute("aria-pressed")).toBe("false");
  });

  it("renders a single project-wide nested crossovers toggle in the strip header instead of duplicating per card (a4)", () => {
    mount();
    const nestedBoxes = document.querySelectorAll('[role="checkbox"][aria-label="Вложенные кроссоверы"]');
    expect(nestedBoxes.length).toBe(1);
    expect(nestedBoxes[0].closest(".ss-labels .ss-head")).not.toBeNull();
  });

  it("keeps the nested crossovers checkbox mounted (disabled) even with 2 bands so header height never jumps (a9)", () => {
    setNestedCrossovers(false);
    while (appState.bands.length > 2) removeBand(appState.bands[appState.bands.length - 1].id);
    mount();
    const box = document.querySelector('[role="checkbox"][aria-label="Вложенные кроссоверы"]') as HTMLElement;
    expect(box).not.toBeNull();
    expect(box.getAttribute("aria-disabled")).toBe("true");
  });

  it("merged crossover card on Σ exposes Gaussian subsonic protection checkbox and both LP/HP nested sections (a9)", () => {
    const { a, b, c } = threeWay();
    setNestedCrossovers(false);
    mount();

    // Switch first merged crossover (200 Hz, Band 1 LP ↔ Band 2 HP) to Gaussian via UI select
    const card0 = merged()[0];
    const sel0 = card0.querySelector("select.fb-select") as HTMLSelectElement;
    sel0.value = "Gaussian";
    sel0.dispatchEvent(new Event("change", { bubbles: true }));

    // Linked right-hand HP (Band 2) automatically gets subsonic_protect = true (200 / 8 = 25 Hz)
    expect(appState.bands.find((x) => x.id === a)!.target.low_pass!.filter_type).toBe("Gaussian");
    expect(appState.bands.find((x) => x.id === b)!.target.high_pass!.filter_type).toBe("Gaussian");
    expect(appState.bands.find((x) => x.id === b)!.target.high_pass!.subsonic_protect).toBe(true);

    // Subsonic protection checkbox is visible right inside the merged Раздел card and toggles Band 2 HP
    const subBox = card0.querySelector('[role="checkbox"][aria-label="Раздел: защитный инфразвуковой фильтр"]') as HTMLElement;
    expect(subBox).not.toBeNull();
    expect(subBox.getAttribute("aria-checked")).toBe("true");
    expect(subBox.textContent).toContain("Защита 25\u00A0Гц");

    subBox.click();
    expect(appState.bands.find((x) => x.id === b)!.target.high_pass!.subsonic_protect).toBe(false);
    expect(subBox.getAttribute("aria-checked")).toBe("false");
    expect(subBox.textContent).toContain("⚠");

    // Add a 4th band (4-way: 95 / 400 / 1700 Hz, Lin-φ Gaussian) and enable Nested crossovers:
    // root = 400 Hz → Band 1 LP (card 0) gets + ФНЧ 400 Гц, Band 4 HP (card 2 right-hand HP!) gets + ФВЧ 400 Гц.
    addBand();
    const d = appState.bands[3].id;
    const linLp = (freq: number): FilterConfig =>
      ({ filter_type: "Gaussian", order: 2, freq_hz: freq, shape: 1.0, linear_phase: true, q: null, subsonic_protect: null });
    const linHp = (freq: number): FilterConfig =>
      ({ filter_type: "Gaussian", order: 2, freq_hz: freq, shape: 1.0, linear_phase: true, q: null, subsonic_protect: true });
    setBandLowPass(a, linLp(95)); setBandHighPass(b, linHp(95));
    setBandLowPass(b, linLp(400)); setBandHighPass(c, linHp(400));
    setBandLowPass(c, linLp(1700)); setBandHighPass(d, linHp(1700));
    if (!appState.bands.find((x) => x.id === c)!.linkedToNext) toggleBandLinked(c);
    setNestedCrossovers(true);

    try {
      expect(merged()[0].querySelector(".fb-meta-slot")?.textContent).toContain("+ ФНЧ 400 Гц");
      expect(merged()[2].querySelector(".fb-meta-slot")?.textContent).toContain("+ ФВЧ 400 Гц");

      // Switch tree direction via the header dropdown to "low_first" (Снизу ↑) and "edges" (Края ↔)
      const modeSel = document.querySelector(".ss-labels .ss-head select.nested-xo-mode-select") as HTMLSelectElement;
      expect(modeSel).not.toBeNull();
      modeSel.value = "low_first";
      modeSel.dispatchEvent(new Event("change", { bubbles: true }));
      expect(merged()[1].querySelector(".fb-meta-slot")?.textContent).toContain("+ ФВЧ 95 Гц");
      expect(merged()[2].querySelector(".fb-meta-slot")?.textContent).toContain("+ ФВЧ 95, 400 Гц");

      modeSel.value = "edges";
      modeSel.dispatchEvent(new Event("change", { bubbles: true }));
      expect(merged()[1].querySelector(".fb-meta-slot")?.textContent).toContain("+ ФНЧ 1700 Гц · + ФВЧ 95 Гц");
    } finally {
      setNestedCrossovers(false);
      setNestedCrossoversMode("center");
    }
  });
});
