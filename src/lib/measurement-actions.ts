import { open } from "@tauri-apps/plugin-dialog";
import { invoke } from "@tauri-apps/api/core";
import { createSignal } from "solid-js";
import {
  activeBand, appState, setBandMeasurement, renameBand, setBandMeasurementFile,
  setBandDelayInfo, markBandDelayRemoved, restoreBandDelay,
  setBandMergeSource, setBandAnalysis, setNeedAutoFit,
} from "../stores/bands";
import { copyMeasurementToProject, copyMergeFilesToProject, projectDir } from "./project-io";
import type { Measurement, AnalysisResult } from "./types";
import type { MergeSource } from "../stores/bands";
import { openMeasurementAnalysis } from "../components/MeasurementAnalysisDialog";
import { showToast } from "./toast";
import { L, lang, type Lang } from "./i18n";

export const [showMergeDialog, setShowMergeDialog] = createSignal(false);
const analysisLangByBand = new Map<string, Lang>();

function findBand(bandId: string) {
  return appState.bands.find((x) => x.id === bandId) ?? null;
}

async function autoRemoveDelayAndAnalyze(bandId: string, measurement: Measurement, fallbackName: string) {
  setNeedAutoFit(true);
  if (measurement.phase) {
    try {
      const [newPhase, delay, distance] = await invoke<[number[], number, number]>(
        "remove_measurement_delay",
        { freq: measurement.freq, magnitude: measurement.magnitude, phase: measurement.phase, sampleRate: measurement.sample_rate },
      );
      setBandDelayInfo(bandId, delay, distance);
      markBandDelayRemoved(bandId, newPhase);
    } catch (e) { console.error("Delay removal failed:", e); }
  }
  const finalName = findBand(bandId)?.name ?? fallbackName;
  await runAnalysis(bandId, measurement, finalName);
}

export async function handleImportMeasurement(targetBandId?: string) {
  const b = targetBandId ? findBand(targetBandId) : activeBand();
  if (!b) return;
  // Snapshot id and base name before any await so a band switch mid-dialog
  // never writes into another band or reads a stale store proxy.
  const bandId = b.id;
  const bandNum = b.name.match(/\d+/)?.[0] ?? "1";
  try {
    const selected = await open({
      multiple: false,
      filters: [{ name: L("Файлы измерений", "Measurement files"), extensions: ["txt", "frd"] }],
    });
    if (!selected) return;
    if (!findBand(bandId)) return;
    const filePath = Array.isArray(selected) ? selected[0] : selected;
    const measurement = await invoke<Measurement>("import_measurement", { path: filePath });
    if (!findBand(bandId)) return;
    setBandMeasurement(bandId, measurement);
    const newName = `Band ${bandNum} · ${measurement.name}`;
    renameBand(bandId, newName);
    try {
      const fileName = await copyMeasurementToProject(filePath, newName);
      if (fileName) setBandMeasurementFile(bandId, fileName);
    } catch (e) { console.warn("Failed to copy measurement:", e); }
    await autoRemoveDelayAndAnalyze(bandId, measurement, newName);
  } catch (e) {
    console.error("Import failed:", e);
    showToast(L(`Не удалось импортировать измерение: ${String(e)}`, `Could not import the measurement: ${String(e)}`), "warn", 12000);
  }
}

async function runAnalysis(bandId: string, m: Measurement, bandName: string): Promise<void> {
  try {
    const curLang = lang();
    const result = await invoke<AnalysisResult>("analyze_measurement", { measurement: m });
    analysisLangByBand.set(bandId, curLang);
    setBandAnalysis(bandId, result);
    openMeasurementAnalysis({ bandId, bandName, fileName: m.name, result });
  } catch (e) {
    console.warn("analyze_measurement failed:", e);
  }
}

/** Re-open existing measurement analysis, or run/refresh it on demand if absent or UI language changed. */
export async function openOrRunBandAnalysis(bandId: string): Promise<void> {
  const b = findBand(bandId);
  if (!b?.measurement) return;
  const existing = b.settings?.analysis;
  if (existing && analysisLangByBand.get(bandId) === lang()) {
    openMeasurementAnalysis({ bandId: b.id, bandName: b.name, fileName: b.measurement.name, result: existing });
    return;
  }
  await runAnalysis(b.id, b.measurement, b.name);
}

/** Single race-safe propagation-delay toggle shared by the band panel and plot toolbar. */
export async function toggleBandMeasurementDelay(bandId: string): Promise<void> {
  const b = findBand(bandId);
  if (!b?.measurement?.phase || !b.settings) return;
  if (b.settings.delay_removed) {
    restoreBandDelay(bandId);
    return;
  }
  const meas = b.measurement;
  const origPhase = b.settings.originalPhase ?? meas.phase!;
  try {
    const [newPhase, delay, distance] = await invoke<[number[], number, number]>(
      "remove_measurement_delay",
      { freq: meas.freq, magnitude: meas.magnitude, phase: origPhase, sampleRate: meas.sample_rate },
    );
    if (findBand(bandId)?.measurement!==meas) return;
    setBandDelayInfo(bandId, delay, distance);
    markBandDelayRemoved(bandId, newPhase);
  } catch (e) {
    console.error("[delay] remove failed:", e);
    showToast(L(`Не удалось снять задержку: ${e}`, `Could not remove delay: ${e}`), "warn");
  }
}

export async function handleMergeComplete(measurement: Measurement, source: MergeSource, targetBandId?: string) {
  const b = targetBandId ? findBand(targetBandId) : activeBand();
  if (!b) return;
  const bandId = b.id;
  const bandNum = b.name.match(/\d+/)?.[0] ?? "1";
  setBandMeasurement(bandId, measurement);
  setBandMergeSource(bandId, source);
  const newName = `Band ${bandNum} · ${measurement.name}`;
  renameBand(bandId, newName);
  try {
    const dir = projectDir();
    const files = await copyMergeFilesToProject(source.nfPath, source.ffPath, newName);
    if (files && dir) {
      setBandMeasurementFile(bandId, files.nfFile);
      setBandMergeSource(bandId, {
        ...source,
        nfPath: files.nfFile,
        ffPath: files.ffFile,
      });
    }
  } catch (e) { console.warn("Failed to copy merge files to project folder:", e); }
  await autoRemoveDelayAndAnalyze(bandId, measurement, newName);
}
