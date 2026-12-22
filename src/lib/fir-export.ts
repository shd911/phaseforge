import { invoke } from "@tauri-apps/api/core";
import { ask, open, save } from "@tauri-apps/plugin-dialog";
import type { BandState } from "../stores/bands";
import {
  exportSampleRate, exportTaps, exportWindow,
  firMaxBoost, firNoiseFloor, firIterations, firFreqWeighting,
  firNarrowbandLimit, firNbSmoothingOct, firNbMaxExcess,
} from "../stores/bands";
import { projectDir, sanitize } from "./project-io";
import { evaluateBandFull } from "./band-evaluator";
import { buildFirGrid } from "./band-evaluator/grid";
import { analyzePreRing, exportPhaseLabel, ringZone } from "./export-metrics";
import { F_MAX_REF, hasActiveSubsonicProtect, type PeqBand } from "./types";
import { showToast } from "./toast";
import { L } from "./i18n";

export function driverName(b: BandState): string {
  let name = b.measurement?.name ?? b.name;
  const dot = name.indexOf("·");
  if (dot >= 0) name = name.substring(dot + 1).trim();
  return name;
}

/** The evaluator request a WAV export runs — one place, so the Σ view's
 *  convolver delays come from exactly the FIR that is exported (same cache
 *  entry). Reads the export signals synchronously: call before any await. */
export function firExportRequest(
  b: BandState, opts?: { omitImpulse?: boolean },
): Parameters<typeof evaluateBandFull>[0] {
  return {
    band: b,
    // b141.19 (audit): the same grid the Export tab previews on. Without it
    // the evaluator fell back to the measurement's grid and shipped a
    // different impulse than the one on screen.
    freq: buildFirGrid(),
    fir: {
      taps: exportTaps(),
      sampleRate: exportSampleRate(),
      window: exportWindow(),
      maxBoostDb: firMaxBoost(),
      noiseFloorDb: firNoiseFloor(),
      iterations: firIterations(),
      freqWeighting: firFreqWeighting(),
      narrowbandLimit: firNarrowbandLimit(),
      nbSmoothingOct: firNbSmoothingOct(),
      nbMaxExcessDb: firNbMaxExcess(),
      ...(opts?.omitImpulse ? { omitImpulse: true } : {}),
    },
  };
}

async function generateBandImpulse(req: ReturnType<typeof firExportRequest>): Promise<{
  impulse: number[]; delaySamples: number; route: "iir" | "cepstral"; peakBoostDb: number;
  warnings: string[];
}> {
  // b139.3: route through canonical BandEvaluator. The b138.4 isLin
  // demotion (Gaussian linear + subsonic → MinimumPhase) lives inside the
  // evaluator, so this call site no longer carries duplicate phase logic.
  const result = await evaluateBandFull(req);
  if (!result.fir) {
    // The evaluator builds no FIR only for a band with its target off.
    throw new Error(L(`у полосы «${req.band.name}» выключена цель — включите её, чтобы экспортировать FIR`,
      `band “${req.band.name}” has its target off — turn it on to export the FIR`));
  }
  return {
    impulse: result.fir.impulse,
    delaySamples: result.fir.wavDelaySamples,
    route: result.fir.route,
    peakBoostDb: result.fir.peakBoostDb,
    warnings: result.fir.warnings,
  };
}

// b141.14: every route pads the impulse with leading zeros, N/2 unless the
// tail does not fit, so bands share a latency; a shortfall is made up in the
// convolver (`convolverDelaySeconds`). The b141.8 mixed-convention warning
// (`bandWavConvention` / `mixedWavConventionWarning`) is gone.

/** b141.16 (audit): residual desync check, b141.19: measured on the applied
 *  DELAY rather than the peak index. The N/2 shift is adaptive — when the
 *  impulse tail still carries content above -100 dB at N/2 (few taps + an
 *  LF/high-Q correction), the shift shrinks to avoid dropping it and the band
 *  ends up with less latency than its neighbours. The peak index cannot stand
 *  in for this: a min-phase band's peak sits past its delay by the filter's
 *  own rise time, which is a property of the filter, not a desync — reading it
 *  as one both under-reports the offset and misses it entirely when the rise
 *  time happens to fill the shortfall.
 *  Returns a user-facing warning, or null when the band carries the full N/2. */
export function offCenterWavWarning(
  delaySamples: number, taps: number, bandName: string,
): string | null {
  if (taps < 2) return null;
  const half = Math.floor(taps / 2);
  // 64 samples ≈ 1.3 ms @ 48k — below that the desync is inaudible.
  if (delaySamples >= half - 64) return null;
  const offsetSamples = half - delaySamples;
  return L(`Внимание: полоса «${bandName}» экспортирована с задержкой ` +
    `${delaySamples} отсчётов вместо ${half} — хвост фильтра не уместился в ` +
    `половину файла. В конвольвере он заиграет на ${offsetSamples} отсчётов ` +
    `раньше остальных: увеличьте число тапов или скомпенсируйте разницу ` +
    `задержкой в конвольвере (в WAV задержка полосы не запекается).`,
    `Warning: band “${bandName}” exported with a ${delaySamples}-sample delay ` +
    `instead of ${half} — the filter tail did not fit in half the file. ` +
    `In the convolver it plays ${offsetSamples} samples early: raise the taps ` +
    `or compensate with convolver delay (the WAV does not carry band delay).`);
}

/** b141.61: the delay to type into the convolver for a band (seconds) — its
 *  alignment delay plus what its WAV lacks of the common N/2 latency (an
 *  impulse tail that did not fit shrinks the leading zeros, so the band would
 *  otherwise play that much early). With it the convolver output is the Σ
 *  the plot shows. */
export function convolverDelaySeconds(
  alignmentDelayS: number, wavDelaySamples: number, taps: number, sampleRate: number,
): number {
  const shortfall = Math.max(0, Math.floor(taps / 2) - wavDelaySamples);
  return alignmentDelayS + shortfall / sampleRate;
}

/** b141.50 (audit 2026-10-01 H6): the alignment delay is shown in Σ but, like
 *  the per-band level, is NOT baked into the WAV — it belongs to the
 *  convolver/host (HQPlayer parity), so the export says so. Polarity IS written
 *  since b141.100 (`wavImpulse`): the export passes `inverted = false`.
 *  Returns a user-facing note, or null when nothing is left to set. */
export function hostSettingsNote(
  inverted: boolean, alignmentDelayS: number, bandName: string, shortfallS = 0,
): string | null {
  // b141.74 (audit stage 2 UI): ONE number for the convolver with its parts —
  // the shortfall used to be a separate warning in samples next to a delay
  // in ms, and neither said that the second already included the first.
  const total = alignmentDelayS + shortfallS;
  const parts: string[] = [];
  if (Math.abs(total) >= 1e-7) {
    const ms = (v: number) => (v * 1000).toFixed(3);
    const why = shortfallS >= 1e-7
      ? L(` (выравнивание ${ms(alignmentDelayS)} + нехватка ведущих нулей в WAV ${ms(shortfallS)} — ` +
        `хвост фильтра не уместился в половину файла)`,
        ` (alignment ${ms(alignmentDelayS)} + WAV leading-zero shortfall ${ms(shortfallS)} — ` +
        `the filter tail did not fit in half the file)`)
      : "";
    parts.push(L(`задержку ${ms(total)} ms${why}`, `a delay of ${ms(total)} ms${why}`));
  }
  if (inverted) parts.push(L("инверсию полярности", "inverted polarity"));
  if (parts.length === 0) return null;
  // «задержка» and «инверсия» are both feminine.
  const what = parts.length > 1 ? L("Они не записаны", "They are not written") : L("Она не записана", "It is not written");
  return L(`Полоса «${bandName}»: в конвольвере задайте ${parts.join(" и ")}. ` +
    `${what} в WAV — иначе сумма будет не такой, как на графике Σ.`,
    `Band “${bandName}”: set ${parts.join(" and ")} in the convolver. ` +
    `${what} to the WAV — otherwise the sum will differ from the Σ plot.`);
}

/** b141.53 (audit 2026-10-01 M2): «Макс. подъём» caps target + PEQ on the
 *  cepstral route; the analytic (IIR) route realises the biquads exactly and
 *  cannot cap them. Say so when the requested boost is above the limit. */
export function boostLimitNote(
  route: "iir" | "cepstral", peakBoostDb: number, maxBoostDb: number, bandName: string,
): string | null {
  if (route !== "iir" || !(peakBoostDb > maxBoostDb + 0.05)) return null;
  return L(`Полоса «${bandName}»: подъём ${peakBoostDb.toFixed(1)} дБ выше лимита ` +
    `${maxBoostDb.toFixed(1)} дБ — на аналитическом пути фильтр строится биквадами ` +
    `точно и лимит не применяется. Уменьшите усиление PEQ или полок.`,
    `Band “${bandName}”: boost ${peakBoostDb.toFixed(1)} dB exceeds the ` +
    `${maxBoostDb.toFixed(1)} dB limit — the analytic route builds exact biquads ` +
    `and cannot apply it. Reduce the PEQ or shelf gain.`);
}

/** b141.100: the samples that go into the WAV — an inverted band's file is
 *  negated, so the convolver needs no polarity flip (b141.50 left it to the
 *  convolver; the Export tab draws the file, and the file now matches it). */
export function wavImpulse(impulse: number[], inverted: boolean): number[] {
  return inverted ? impulse.map((v) => -v) : impulse;
}

/** Export active band to WAV. Returns true on success, false on cancel, throws on error.
 *  Stale PEQ is gated by a confirm dialog at higher-level call sites — keep this
 *  function focused on the export pipeline. */
export async function exportBandWav(b: BandState): Promise<boolean> {
  // b141.103 (audit 3.3): every setting is taken HERE, before the first
  // await — the FIR request, the WAV header rate and the file name come from
  // one snapshot. SR/taps/window used to be re-read after the FIR was
  // generated: switching SR during an export wrote a 384 kHz FIR with a
  // 48 kHz header.
  const req = firExportRequest(b);
  const fir = req.fir!;
  const sr = fir.sampleRate, taps = fir.taps, win = fir.window, maxBoostDb = fir.maxBoostDb;
  const inv = !!b.inverted;
  const name = driverName(b);
  const align = b.alignmentDelay ?? 0;
  const dir = projectDir();
  const { impulse, delaySamples, route, peakBoostDb, warnings } = await generateBandImpulse(req);
  // b141.74: the analytic route never applies the window — name it as IIR.
  const winTag = route === "iir" ? "IIR" : win;
  const fileName = `${sanitize(name)}_${sr}_${taps}_${winTag}${inv ? "_INV" : ""}.wav`;
  if (dir) await invoke("ensure_dir", { path: `${dir}/export` }).catch(() => {});
  const defPath = dir ? `${dir}/export/${fileName}` : fileName;
  const path = await save({
    defaultPath: defPath,
    filters: [{ name: "WAV", extensions: ["wav"] }],
  });
  if (!path) return false;
  await invoke("export_fir_wav", { impulse: wavImpulse(impulse, inv), sampleRate: sr, path });
  const shortfall = convolverDelaySeconds(align, delaySamples, impulse.length, sr) - align;
  const host = hostSettingsNote(false, align, name, shortfall);
  const boost = boostLimitNote(route, peakBoostDb, maxBoostDb, name);
  const saved = path.split(/[\\/]/).pop() ?? path;
  // b141.101: sections the FIR could not realise (at/above 0.49·sr).
  const fit = warnings.length ? L(`Полоса «${name}»: ${warnings.join(" ")}`, `Band “${name}”: ${warnings.join(" ")}`) : null;
  const msg = [host, boost, fit].filter(Boolean).join(" ");
  // A note carries the number to type into the convolver — it stays until
  // clicked. Without one, a short confirmation (there was none at all).
  if (msg) showToast(L(`Сохранено: ${saved}. ${msg}`, `Saved: ${saved}. ${msg}`), "warn", 0);
  else showToast(L(`Сохранено: ${saved}`, `Saved: ${saved}`), "info", 4000);
  return true;
}

// ---------------------------------------------------------------------------
// Project-wide Convolver Summary & Batch WAV Export (b142)
// ---------------------------------------------------------------------------

export interface ConvolverBandRow {
  bandId: string;
  bandName: string;
  driverLabel: string;
  bandColor: string;
  fileName: string;
  verified_sha256?:string;
  savedPath: string | null;
  route: "iir" | "cepstral";
  routeLabel: string;
  phaseLabel: string;
  hostLevelDb: number;
  fileNormDb: number;
  alignmentDelayMs: number;
  shortfallDelayMs: number;
  convolverDelayMs: number;
  invertedInWav: boolean;
  floorDb: number | null;
  maxMagErrDb: number;
  warnings: string[];
}

export interface ConvolverSummary {
  sampleRate: number;
  taps: number;
  windowName: string;
  skippedBandNames: string[];
  rows: ConvolverBandRow[];
}

/** Build collision-safe WAV file names across all exported bands.
 *  When every band has a unique sanitized driverName, names match single-band
 *  export 1:1; when two bands collide, prefix 1-based band slot (`1_...`). */
export function batchWavFileNames(
  items: { band: BandState; route: "iir" | "cepstral"; sampleRate: number; taps: number; windowName: string }[],
): string[] {
  const bases = items.map((it) => sanitize(driverName(it.band)) || "band");
  const counts = new Map<string, number>();
  for (const b of bases) {
    const k = b.toLowerCase();
    counts.set(k, (counts.get(k) ?? 0) + 1);
  }
  return items.map((it, idx) => {
    const base = bases[idx];
    const uniqueBase = (counts.get(base.toLowerCase()) ?? 0) > 1 ? `${idx + 1}_${base}` : base;
    const winTag = it.route === "iir" ? "IIR" : it.windowName;
    const invTag = it.band.inverted ? "_INV" : "";
    return `${uniqueBase}_${it.sampleRate}_${it.taps}_${winTag}${invTag}.wav`;
  });
}

interface EvaluatedBatchItem {
  row: ConvolverBandRow;
  impulse: number[];
}

interface BatchSnapshot {
  sampleRate: number;
  taps: number;
  windowName: string;
  skippedBandNames: string[];
  active: {
    band: BandState;
    req: ReturnType<typeof firExportRequest>;
    isStale: string | boolean;
  }[];
}

function snapshotConvolverBatch(
  bands: BandState[],
  opts?: { staleOf?: (b: BandState) => boolean | string },
): BatchSnapshot {
  const sampleRate = exportSampleRate();
  const taps = exportTaps();
  const windowName = exportWindow();
  const active: BatchSnapshot["active"] = [];
  const skippedBandNames: string[] = [];

  for (const b of bands) {
    if (!b.targetEnabled) {
      skippedBandNames.push(b.name);
      continue;
    }
    const bandSnap: BandState = {
      ...b,
      target: JSON.parse(JSON.stringify(b.target)),
      peqBands: JSON.parse(JSON.stringify(b.peqBands ?? [])),
      phaseTrims:b.phaseTrims?.map(t=>({...t})),
      settings: b.settings ? JSON.parse(JSON.stringify(b.settings)) : b.settings,
    };
    active.push({
      band: bandSnap,
      req: firExportRequest(bandSnap),
      isStale: opts?.staleOf ? opts.staleOf(b) : false,
    });
  }
  return { sampleRate, taps, windowName, skippedBandNames, active };
}

async function mapWithConcurrency<T, R>(items: readonly T[], limit: number, fn: (item: T, idx: number) => Promise<R>): Promise<R[]> {
  const results = new Array<R>(items.length);
  let nextIdx = 0;
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (nextIdx < items.length) {
      const i = nextIdx++;
      results[i] = await fn(items[i], i);
    }
  });
  await Promise.all(workers);
  return results;
}

async function runSnapshotBatch(
  snap: BatchSnapshot,
): Promise<{ summary: ConvolverSummary; items: EvaluatedBatchItem[] }> {
  const { sampleRate, taps, windowName, skippedBandNames, active } = snap;
  // Cap concurrent FIR evaluations at 2 so 5–8 bands at 1024K taps never spike >400 MB RAM
  const evals = await mapWithConcurrency(active, 2, async (entry) => {
    const res = await evaluateBandFull(entry.req);
    if (!res.fir || !res.targetMag) {
      throw new Error(L(`Не удалось рассчитать FIR для полосы «${entry.band.name}»`, `Could not evaluate FIR for band “${entry.band.name}”`));
    }
    return { ...entry, res, fir: res.fir };
  });

  const fileNames = batchWavFileNames(evals.map((e) => ({
    band: e.band,
    route: e.fir.route,
    sampleRate: e.fir.sampleRate,
    taps: e.fir.taps,
    windowName,
  })));

  const items: EvaluatedBatchItem[] = evals.map((e, idx) => {
    const { band, res, fir, isStale } = e;
    const sr = fir.sampleRate;
    const hostLevelDb = band.target.reference_level_db ?? 0;
    const alignS = band.alignmentDelay ?? 0;
    const totalDelayS = convolverDelaySeconds(alignS, fir.wavDelaySamples, fir.impulse.length, sr);
    const shortfallS = Math.max(0, totalDelayS - alignS);

    const enabledPeq = (band.peqBands ?? []).filter((p: PeqBand) => p.enabled);
    const peqMagArr = enabledPeq.length > 0 ? res.peqMag : [];
    const targetMag = res.targetMag!;
    const hpF = band.target.high_pass?.freq_hz ?? 20;
    const lpF = band.target.low_pass?.freq_hz ?? F_MAX_REF;
    const pbLo = Math.max(20, hpF * 1.2);
    const pbHi = Math.min(F_MAX_REF, lpF * 0.8);
    let maxErr = 0;
    for (let i = 0; i < res.freq.length; i++) {
      const f = res.freq[i];
      if (f >= pbLo && f <= pbHi) {
        const modelDb = targetMag[i] + (peqMagArr[i] ?? 0) - fir.normDb;
        const err = Math.abs(fir.realizedMag[i] - modelDb);
        if (err > maxErr) maxErr = err;
      }
    }

    const zone = ringZone(band);
    const pre = analyzePreRing(fir.impulse, sr, zone.ms);
    const phaseLabel = exportPhaseLabel(
      band.target.high_pass,
      band.target.low_pass,
      hasActiveSubsonicProtect(band.target.high_pass),
    );

    const warnings: string[] = [];
    if (isStale) {
      warnings.push(typeof isStale === "string" ? isStale : L("Проверить PEQ", "Review PEQ"));
    }
    if (shortfallS * 1000 >= 0.0005) {
      warnings.push(L(
        `Хвост не уместился в N/2 (+${(shortfallS * 1000).toFixed(3)} мс уже добавлено к задержке)`,
        `Tail exceeded N/2 (+${(shortfallS * 1000).toFixed(3)} ms included in delay)`,
      ));
    }
    const boostWarn = boostLimitNote(fir.route, fir.peakBoostDb, e.req.fir!.maxBoostDb, driverName(band));
    if (boostWarn) warnings.push(boostWarn);
    for (const w of fir.warnings) warnings.push(w);

    const row: ConvolverBandRow = {
      bandId: band.id,
      bandName: band.name,
      driverLabel: driverName(band),
      bandColor: band.color,
      fileName: fileNames[idx],
      savedPath: null,
      route: fir.route,
      routeLabel: fir.route === "iir" ? "IIR" : windowName,
      phaseLabel: phaseLabel + (band.phaseTrims?.length ? " + φ FIR" : ""),
      hostLevelDb,
      fileNormDb: fir.normDb - hostLevelDb,
      alignmentDelayMs: alignS * 1000,
      shortfallDelayMs: shortfallS * 1000,
      convolverDelayMs: totalDelayS * 1000,
      invertedInWav: !!band.inverted,
      floorDb: pre.floorDb,
      maxMagErrDb: Math.round(maxErr * 100) / 100,
      warnings,
    };
    return { row, impulse: fir.impulse };
  });

  return {
    summary: {
      sampleRate,
      taps,
      windowName,
      skippedBandNames,
      rows: items.map((it) => it.row),
    },
    items,
  };
}

/** The offline matrix package must consume the same samples, polarity,
 * host gain and delay as the ordinary batch export. */
export async function matrixFir(bands:BandState[],staleOf:(b:BandState)=>boolean|string){
  const snap=snapshotConvolverBatch(bands,{staleOf});
  if(snap.active.length!==bands.length)throw Error(L("Для SUM и прослушивания включите цели всех полос.","Enable all band targets for SUM and playback."));
  const {items,summary}=await runSnapshotBatch(snap);
  return {summary,playback:items.map(({row,impulse})=>({id:row.bandId,level:row.hostLevelDb,
    delay_ms:row.convolverDelayMs,impulse:wavImpulse(impulse,row.invertedInWav)}))};
}

export async function computeConvolverSummary(
  bands: BandState[],
  opts?: { staleOf?: (b: BandState) => boolean | string },
): Promise<ConvolverSummary> {
  const snap = snapshotConvolverBatch(bands, opts);
  const { summary } = await runSnapshotBatch(snap);
  return summary;
}

/** Export WAV files for all target-enabled bands into a single chosen folder.
 *  Returns `{ dir, summary }` on success, or `null` when the folder picker was cancelled. */
export async function exportAllBandsWav(
  bands: BandState[],
  opts?: { beforeWrite?:()=>Promise<void>;targetDir?: string; staleOf?: (b: BandState) => boolean | string },
): Promise<{ dir: string; summary: ConvolverSummary } | null> {
  // Snapshot synchronously before opening the native folder dialog
  const snap = snapshotConvolverBatch(bands, { staleOf: opts?.staleOf });
  if (snap.active.length === 0) {
    throw new Error(L("Нет полос с включённой целью для экспорта", "No bands with an enabled target to export"));
  }
  const pDir = projectDir();

  let chosenDir = opts?.targetDir ?? null;
  if (!chosenDir) {
    const defDir = pDir ? `${pDir}/export` : undefined;
    if (defDir) await invoke("ensure_dir", { path: defDir }).catch(() => {});
    const picked = await open({
      directory: true,
      multiple: false,
      defaultPath: defDir,
      title: L("Выберите папку для экспорта WAV", "Choose WAV export folder"),
    });
    if (!picked) return null;
    chosenDir = Array.isArray(picked) ? (picked[0] ?? null) : picked;
  }
  if (!chosenDir) return null;
  const cleanDir = chosenDir.replace(/[\\/]+$/, "");
  await invoke("ensure_dir", { path: cleanDir }).catch(() => {});

  const { summary, items } = await runSnapshotBatch(snap);

  // Confirm before overwriting any existing WAV files in the target folder
  const existing: string[] = [];
  for (const it of items) {
    const fullPath = `${cleanDir}/${it.row.fileName}`;
    if (await invoke<boolean>("check_path_exists", { path: fullPath }).catch(() => false)) {
      existing.push(it.row.fileName);
    }
  }
  if (existing.length > 0) {
    if(opts?.beforeWrite)throw Error("Export directory changed");
    const ok = await ask(
      L(
        `В папке уже есть файлы (${existing.length}):\n${existing.join("\n")}\nПерезаписать их?`,
        `The folder already contains ${existing.length} file(s):\n${existing.join("\n")}\nOverwrite them?`,
      ),
      { title: L("Подтверждение перезаписи WAV", "Confirm WAV overwrite"), kind: "warning" },
    );
    if (!ok) return null;
  }

  for (const it of items) {
    const fullPath = `${cleanDir}/${it.row.fileName}`;
    await opts?.beforeWrite?.();
    const digest=await invoke<string>("export_fir_wav", {
      impulse: wavImpulse(it.impulse, it.row.invertedInWav),
      sampleRate: summary.sampleRate,
      path: fullPath,
    });
    if(opts?.beforeWrite&&!/^[0-9a-f]{64}$/.test(digest))throw Error("Missing WAV verification");
    if(digest)it.row.verified_sha256=digest;
    it.row.savedPath = fullPath;
  }

  const warnCount = summary.rows.reduce((acc, r) => acc + r.warnings.length, 0);
  showToast(
    warnCount > 0
      ? L(`Экспортировано ${items.length} WAV в ${cleanDir} (есть замечания: ${warnCount})`,
          `Exported ${items.length} WAVs to ${cleanDir} (${warnCount} warning(s))`)
      : L(`Экспортировано ${items.length} WAV в ${cleanDir}`,
          `Exported ${items.length} WAVs to ${cleanDir}`),
    warnCount > 0 ? "warn" : "info",
    6000,
  );

  return { dir: cleanDir, summary };
}

/** Format the convolver setup summary as a Markdown table for HQPlayer / CamillaDSP notes. */
export function formatConvolverSummaryMarkdown(
  summary: ConvolverSummary,
  projectTitle?: string | null,
): string {
  const escCell = (s: string) =>
    s.replace(/[\r\n]+/g, " ")
     .replace(/[|\\`<>]/g, (ch) => ({ "|": "\\|", "\\": "\\\\", "`": "'", "<": "&lt;", ">": "&gt;" }[ch] ?? ch));
  const rawTitle = projectTitle?.trim() || "PhaseForge";
  const title = rawTitle.replace(/[\r\n<>]+/g, " ");
  const srKhz = summary.sampleRate / 1000;
  const header = `# ${title} — ${srKhz} kHz · ${summary.taps} taps · ${summary.windowName}`;
  const cols = [
    L("Полоса", "Band"),
    L("Файл WAV", "WAV File"),
    L("Уровень в хосте (дБ)", "Host Gain (dB)"),
    L("Задержка в конвольвер (мс)", "Convolver Delay (ms)"),
    L("Полярность WAV", "WAV Polarity"),
    L("Маршрут", "Route"),
    L("Фон до пика (дБ)", "Pre-peak Floor (dB)"),
    L("Ошибка АЧХ (дБ)", "Mag Error (dB)"),
    L("Примечания", "Notes"),
  ];
  const sep = cols.map(() => "---");
  const fmtSigned = (v: number, d: number) => `${v > 0 ? "+" : ""}${v.toFixed(d)}`;
  const fmtFloor = (f: number | null) => (f == null ? "—" : f <= -150 ? "≤ -150" : f.toFixed(0));

  const lines = [
    header,
    "",
    `| ${cols.join(" | ")} |`,
    `| ${sep.join(" | ")} |`,
  ];

  for (const r of summary.rows) {
    const pol = r.invertedInWav ? "INV (in WAV)" : "NOR";
    const delayStr = r.shortfallDelayMs >= 0.0005
      ? `${r.convolverDelayMs.toFixed(3)} (${r.alignmentDelayMs.toFixed(3)} + ${r.shortfallDelayMs.toFixed(3)})`
      : r.convolverDelayMs.toFixed(3);
    const notes = r.warnings.length > 0 ? escCell(r.warnings.join("; ")) : "OK";
    lines.push(
      `| ${escCell(r.bandName)} | \`${escCell(r.fileName)}\` | ${fmtSigned(r.hostLevelDb, 1)} | ${delayStr} | ${pol} | ${escCell(r.routeLabel)} (${escCell(r.phaseLabel)}) | ${fmtFloor(r.floorDb)} | ${r.maxMagErrDb.toFixed(2)} | ${notes} |`,
    );
  }
  return lines.join("\n");
}
