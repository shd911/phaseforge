import { createSignal, Show } from "solid-js";
import Modal from "./Modal";
import NumField from "./NumField";
import { clampNum } from "../lib/slope";
import { L } from "../lib/i18n";
import { STANDARD_SAMPLE_RATES, STANDARD_TAPS, type WindowType } from "../lib/types";
import {
  exportSampleRate, setExportSampleRate,
  exportTaps, setExportTaps,
  exportWindow, setExportWindow,
  firIterations, setFirIterations,
  firFreqWeighting, setFirFreqWeighting,
  firMaxBoost, setFirMaxBoost,
  firNoiseFloor, setFirNoiseFloor,
  preRingPeakSpl, setPreRingPeakSpl,
} from "../stores/bands";

const ITER = { min: 0, max: 20 };
const BOOST = { min: 0, max: 60 };
const FLOOR = { min: -200, max: -40 };
const SPL = { min: 60, max: 130 };
// b141.148: the noise floor is also shown and typed as a word length —
// 1 bit = 20·log10(2) dB. Both fields edit the one dB value.
const DB_PER_BIT = 20 * Math.log10(2);
const round1 = (v: number) => Math.round(v * 10) / 10;
const dbToBits = (db: number) => round1(-db / DB_PER_BIT);
const bitsToDb = (bits: number) => clampNum(round1(-bits * DB_PER_BIT), FLOOR.min, FLOOR.max);
const BITS = { min: dbToBits(FLOOR.max), max: dbToBits(FLOOR.min) };

const [visible, setVisible] = createSignal(false);

export function openFirSettings() { setVisible(true); }
export function closeFirSettings() { setVisible(false); }

export function FirWindowOptions() {
  return (
    <>
      <optgroup label={L("Базовые", "Basic")}>
        <option value="Rectangular">Rectangular</option>
        <option value="Bartlett">Bartlett</option>
        <option value="Hann">Hann</option>
        <option value="Hamming">Hamming</option>
        <option value="Blackman">Blackman</option>
      </optgroup>
      <optgroup label="Blackman-Harris">
        <option value="ExactBlackman">Exact Blackman</option>
        <option value="BlackmanHarris">Blackman-Harris</option>
        <option value="Nuttall3">Nuttall 3-term</option>
        <option value="Nuttall4">Nuttall 4-term</option>
        <option value="FlatTop">Flat Top</option>
      </optgroup>
      <optgroup label={L("Параметрические", "Parametric")}>
        <option value="Kaiser">Kaiser (β=10)</option>
        <option value="DolphChebyshev">Dolph-Chebyshev</option>
        <option value="Gaussian">Gaussian (σ=2.5)</option>
        <option value="Tukey">Tukey (α=0.5)</option>
      </optgroup>
      <optgroup label={L("Специальные", "Special")}>
        <option value="Lanczos">Lanczos</option>
        <option value="Poisson">Poisson</option>
        <option value="HannPoisson">Hann-Poisson</option>
        <option value="Bohman">Bohman</option>
        <option value="Cauchy">Cauchy</option>
        <option value="Riesz">Riesz</option>
      </optgroup>
    </>
  );
}

export default function FirSettingsDialog() {
  // Local state synced on open
  const [sampleRate, setSampleRate] = createSignal(48000);
  const [taps, setTaps] = createSignal(65536);
  const [win, setWin] = createSignal<WindowType>("Blackman");
  const [iterations, setIterations] = createSignal(3);
  const [freqWeight, setFreqWeight] = createSignal(true);
  const [maxBoost, setMaxBoost] = createSignal(24.0);
  const [noiseFloor, setNoiseFloor] = createSignal(-150.0);
  const [peakSpl, setPeakSpl] = createSignal(105);

  function initFromStore() {
    setSampleRate(exportSampleRate());
    setTaps(exportTaps());
    setWin(exportWindow());
    setIterations(firIterations());
    setFreqWeight(firFreqWeighting());
    setMaxBoost(firMaxBoost());
    setNoiseFloor(firNoiseFloor());
    setPeakSpl(preRingPeakSpl());
  }

  function handleApply() {
    if (sampleRate() !== exportSampleRate()) setExportSampleRate(sampleRate());
    if (taps() !== exportTaps()) setExportTaps(taps());
    if (win() !== exportWindow()) setExportWindow(win());
    setFirIterations(Math.round(clampNum(iterations(), ITER.min, ITER.max)));
    setFirFreqWeighting(freqWeight());
    setFirMaxBoost(clampNum(maxBoost(), BOOST.min, BOOST.max));
    setFirNoiseFloor(clampNum(noiseFloor(), FLOOR.min, FLOOR.max));
    setPreRingPeakSpl(clampNum(peakSpl(), SPL.min, SPL.max));
    closeFirSettings();
  }

  function handleCancel() {
    closeFirSettings();
  }

  const fmtSr = (sr: number) => {
    const khz = sr / 1000;
    return `${Number.isInteger(khz) ? khz : khz.toFixed(1)} ${L("кГц", "kHz")}`;
  };
  const fmtTapsOption = (t: number) => {
    const k = t >= 1024 ? `${t / 1024}K` : String(t);
    const ms = (t / sampleRate()) * 1000;
    const msStr = ms >= 100 ? Math.round(ms).toString() : ms.toFixed(1);
    return `${k} (${t} · ${msStr} ${L("мс", "ms")})`;
  };

  return (
    <Show when={(() => { const v = visible(); if (v) initFromStore(); return v; })()}>
      <Modal overlayClass="xo-overlay" dialogClass="xo-dialog" dialogStyle={{ "min-width": "410px", "max-width": "480px" }}
        titleId="fir-dlg-title" onEnter={handleApply} onEscape={handleCancel}>
          <div class="xo-title" id="fir-dlg-title">{L("Настройки FIR и контроля", "FIR and monitoring settings")}</div>

          {/* 1. Project FIR Format */}
          <div class="fir-dlg-section-title">{L("Формат проекта и экспорта WAV", "Project & WAV export format")}</div>

          <div class="xo-row">
            <label class="xo-label" for="fir-sample-rate">{L("Частота дискр.", "Sample rate")}</label>
            <select
              id="fir-sample-rate"
              class="fb-select fir-dlg-select"
              value={sampleRate()}
              onChange={(e) => setSampleRate(Number(e.currentTarget.value))}
            >
              {STANDARD_SAMPLE_RATES.map((sr) => (
                <option value={sr}>{fmtSr(sr)}</option>
              ))}
            </select>
          </div>

          <div class="xo-row">
            <label class="xo-label" for="fir-taps">{L("Длина фильтра", "Filter length")}</label>
            <select
              id="fir-taps"
              class="fb-select fir-dlg-select"
              value={taps()}
              onChange={(e) => setTaps(Number(e.currentTarget.value))}
            >
              {STANDARD_TAPS.map((t) => (
                <option value={t}>{fmtTapsOption(t)}</option>
              ))}
            </select>
          </div>

          <div class="xo-row">
            <label class="xo-label" for="fir-window">{L("Окно FIR", "FIR window")}</label>
            <select
              id="fir-window"
              class="fb-select fir-dlg-select"
              value={win()}
              onChange={(e) => setWin(e.currentTarget.value as WindowType)}
            >
              <FirWindowOptions />
            </select>
          </div>
          <div class="xo-hint">{L("Общие параметры для всех полос проекта. На минимально-фазовом аналитическом маршруте окно не используется (хвост гасится плавным спадом на последних 5 %).", "Project-wide across all bands. Minimum-phase analytical cascades ignore the window (fading the last 5 % of taps smoothly).")}</div>

          {/* 2. Synthesis parameters */}
          <div class="fir-dlg-section-title">{L("Синтез FIR", "FIR synthesis")}</div>

          {/* Iterations */}
          <div class="xo-row">
            <label class="xo-label" for="fir-iter">{L("Итерации (WLS)", "Iterations (WLS)")}</label>
            <NumField id="fir-iter" integer value={iterations()} onChange={setIterations}
              min={ITER.min} max={ITER.max} step={1} />
          </div>
          <div class="xo-hint">{L("Проходы итеративной коррекции ошибки. 0 = выкл, 3–5 оптимально", "Iterative error-correction passes. 0 = off, 3–5 is best")}</div>

          {/* Freq weighting */}
          <div class="xo-checkbox">
            <input
              type="checkbox" id="fir-freq-weight"
              checked={freqWeight()}
              onChange={(e) => setFreqWeight(e.currentTarget.checked)}
            />
            <label class="xo-checkbox-label" for="fir-freq-weight">
              {L("Частотно-зависимое взвешивание", "Frequency weighting")}
            </label>
          </div>
          <div class="xo-hint">{L("Приоритет зонам кроссовера и речи (200 Гц – 4 кГц)", "Favours crossover and speech regions (200 Hz – 4 kHz)")}</div>

          {/* Max boost */}
          <div class="xo-row">
            <label class="xo-label" for="fir-max-boost">{L("Макс. подъём", "Max boost")}</label>
            <NumField id="fir-max-boost" value={maxBoost()} onChange={setMaxBoost}
              min={BOOST.min} max={BOOST.max} step={1} />
            <span class="xo-unit">{L("дБ", "dB")}</span>
          </div>
          <div class="xo-hint">{L("Ограничивает подъём цели и PEQ. Не действует на полосы, которые строятся аналитическим каскадом (мин-фаза без subsonic и гауссов) — экспорт об этом предупредит", "Caps target and PEQ boost. Not applied to bands built by the analytical cascade (min phase, no subsonic or Gaussian); export warns about it")}</div>

          {/* Noise floor */}
          <div class="xo-row">
            <label class="xo-label" for="fir-noise-floor">{L("Шумовой порог", "Noise floor")}</label>
            <NumField id="fir-noise-floor" value={noiseFloor()} onChange={setNoiseFloor}
              min={FLOOR.min} max={FLOOR.max} step={5} />
            <span class="xo-unit">{L("дБ", "dB")}</span>
            <NumField id="fir-noise-floor-bits" label={L("Шумовой порог в битах", "Noise floor in bits")}
              value={dbToBits(noiseFloor())} onChange={(b) => setNoiseFloor(bitsToDb(b))}
              min={BITS.min} max={BITS.max} step={0.1} />
            <span class="xo-unit">{L("бит", "bit")}</span>
          </div>
          <div class="xo-hint">{L("Коррекция ниже этого уровня игнорируется. Поднимите при шумном измерении. 1 бит = 6,02 дБ: 16 бит ≈ −96 дБ, 24 бита ≈ −144,5 дБ", "Correction below this level is ignored. Raise it for a noisy measurement. 1 bit = 6.02 dB: 16 bit ≈ −96 dB, 24 bit ≈ −144.5 dB")}</div>

          {/* 3. Psychoacoustic monitoring */}
          <div class="fir-dlg-section-title">{L("Психоакустика и контроль предзвона", "Psychoacoustics & pre-ring monitoring")}</div>

          <div class="xo-row">
            <label class="xo-label" for="prering-peak-spl">{L("Пик у слушателя", "Peak at the listener")}</label>
            <NumField id="prering-peak-spl" value={peakSpl()} onChange={setPeakSpl}
              min={SPL.min} max={SPL.max} step={1} />
            <span class="xo-unit">{L("дБ SPL", "dB SPL")}</span>
          </div>
          <div class="xo-hint">{L("Пиковый уровень транзиента в месте прослушивания. По нему оценивается слышимость предзвона фазолинейных фильтров (строка «Предзвон» в блоках ФВЧ/ФНЧ): на 6 дБ громче — на 6 дБ ближе к порогу", "Transient peak level at the listening seat. The pre-ring audibility of linear-phase filters («Pre-ring» line in the HP/LP blocks) is judged at it: 6 dB louder — 6 dB closer to the threshold")}</div>

          <div class="xo-buttons">
            <button class="dlg-btn" onClick={handleCancel}>{L("Отмена", "Cancel")}</button>
            <button class="dlg-btn dlg-btn-primary" onClick={handleApply}>{L("Применить", "Apply")}</button>
          </div>
      </Modal>
    </Show>
  );
}
