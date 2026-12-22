// Run in src/components/__tests__ alongside SumStrip.test.tsx.
// Reproduces a committed change followed by a quick switch out of Σ.
import { it, expect, vi, afterEach } from "vitest";
import { Show } from "solid-js";
import { render } from "solid-js/web";
import SumStrip, { type SumStripProps } from "../SumStrip";
import {
  appState, isSum, setActiveBandSum, addBand, setAlignmentDelay, setBandReferenceLevel,
} from "../../stores/bands";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(async () => { throw new Error("no backend"); }) }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ ask: vi.fn(async () => true), open: vi.fn(), save: vi.fn() }));

const props: SumStripProps = {
  visEnabled: () => false, pairMode: () => false, cell: () => undefined,
  cellPair: () => ({ ir: undefined, step: undefined }), toggleCell: () => {},
  toggleColumn: () => {}, toggleCategory: () => {}, convDelays: () => ({}),
  xoX: () => ({}), hotXo: () => null, onHoverXo: () => {},
};
let dispose: (() => void) | undefined;
afterEach(() => {
  dispose?.();
  document.body.replaceChildren();
  vi.useRealTimers();
});

for (const wait of [300, 30, 0]) {
  for (const field of ["level", "delay"] as const) {
    it(`keeps ${field} when switching to PEQ after ${wait} ms`, () => {
      vi.useFakeTimers();
      while (appState.bands.length < 3) addBand();
      const band = appState.bands[1];
      setAlignmentDelay(band.id, 0.001019);
      setBandReferenceLevel(band.id, 0);
      setActiveBandSum();
      const host = document.createElement("div");
      document.body.appendChild(host);
      dispose = render(() => <Show when={isSum()}><SumStrip {...props} /></Show>, host);
      const mid = host.querySelectorAll(wait===300?".ss-band":".studio-channel")[1];
      const input = mid.querySelectorAll<HTMLInputElement>("input.delay-input")[field === "level" ? 0 : 1];
      input.value = field === "level" ? "-2" : "1.068";
      input.dispatchEvent(new Event("change", { bubbles: true }));
      vi.advanceTimersByTime(wait);
      mid.querySelector<HTMLButtonElement>(".ss-peq")!.click();
      expect(appState.activeBandId).toBe(band.id);
      expect(host.querySelector(".sum-strip")).toBeNull();
      vi.advanceTimersByTime(500);
      if (field === "level") expect(band.target.reference_level_db).toBe(-2);
      else expect(band.alignmentDelay).toBeCloseTo(0.001068, 9);
    });
  }
}

for (const method of ["blur", "type"] as const) {
  it(`keeps the last edit after two wheel steps followed by ${method}`, () => {
    vi.useFakeTimers();
    while (appState.bands.length < 3) addBand();
    const band = appState.bands[1];
    setBandReferenceLevel(band.id, 0);
    setActiveBandSum();
    const host = document.createElement("div");
    document.body.appendChild(host);
    dispose = render(() => <Show when={isSum()}><SumStrip {...props} /></Show>, host);
    const mid = host.querySelectorAll(".studio-channel")[1];
    const input = mid.querySelector<HTMLInputElement>("input.delay-input")!;
    input.focus();
    for (let n = 0; n < 2; ++n) {
      input.dispatchEvent(new WheelEvent("wheel", { deltaMode: 1, deltaY: -1, bubbles: true, cancelable: true }));
    }
    expect(Number(input.value)).toBe(1);
    if (method === "type") {
      input.value = "-3";
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
    input.blur();
    vi.advanceTimersByTime(30);
    mid.querySelector<HTMLButtonElement>(".ss-peq")!.click();
    vi.advanceTimersByTime(500);
    expect(band.target.reference_level_db).toBe(method === "type" ? -3 : 1);
  });
}
