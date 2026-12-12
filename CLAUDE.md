# PhaseForge — Project Rules

> **Last reviewed:** 2026-12-08 (b142: UI reorganization, batch WAV export & convolver summary, Σ HF phase reference t₀, protective/nested overlays on Σ, WYSIWYG band snapshots, cached section-ring IPC, 7-vector security/perf/i18n audit).
> Before that 2026-10-23 (b141.101–105: full audit, 113 findings fixed, docs/audit-2026-10-23.md).
> Before that 2026-10-01 (b141.46–58: functional audit, docs/audit-2026-10-01.md).
> Before that 2026-09-16 (b141.35–36: export sets to 384 kHz / 1024K taps,
> Win dropdown disabled on the analytical route). Before that 2026-09-05 (audit b141.26–31: min-phase at true Nyquist, cache snapshot keys, taps/project validation, dead-code −545 LOC; open items in docs/audit-2026-09-05.md).
> Файл актуализируется в конце каждой длинной сессии. Перед началом новой
> — пробежать сверху вниз и удалить устаревшее.

## Project Architecture
- **Stack**: Rust/Tauri 2 backend + SolidJS/TypeScript frontend. Do NOT assume Python/numpy for DSP code.
- **Versioning**: bNN (b89, b89.1, etc.) — increment on each release
- **Key dirs**: `src-tauri/src/` (Rust DSP, FIR, target eval), `src/components/` (SolidJS UI), `src/stores/` (state), `src/lib/` (helpers)
- **Version files**: `src-tauri/tauri.conf.json` (version + title), `src-tauri/src/lib.rs` (startup log), `src/lib/version.ts`

## DSP conventions
- **Linkwitz-Riley**: PhaseForge LR-N response = `(BU-N)² = 12N dB/oct`
  (`target/mod.rs::filter_lp_response::LinkwitzRiley` doubles BU-N
  magnitude in dB and phase). Internally consistent and REPhase-validated;
  textbook "LR-N = N total order" convention is NOT used here. UI Slope
  dropdown reflects the actual slope (LR4 → 48 dB/oct, b140.7.13).
- **Band → FIR request lives in Rust** (b141.70, `fir/band.rs::generate_band_fir`,
  Tauri `generate_band_fir`): FIR grid, target, Gaussian/subsonic Hilbert terms,
  noise tail, PEQ, routing, config, dispatch. The frontend sends the TargetCurve
  WHOLE; the release-readiness gate drives the same function (`fir::band::evaluate_on`)
  with each band's real target. Golden-verified on 27 real-project bands (bit-identical).
  Display phase uses the same terms (`compute_target_hilbert_phase`).
- **FIR pipeline routing** (`fir::route_for`, called inside generate_band_fir):
  - **IIR analytical cascade** (`fir/iir_path.rs`) — Min-Phase main +
    non-Gaussian (LR / Butterworth / Custom / Bessel HP+LP + PEQ) +
    no subsonic. Bessel is a cascade since b141.108 (poles at |p|·fc,
    pre-warped once at fc) — through the Hilbert of its floor-clipped
    magnitude the WAV was 41–94° off the plot. Peak-at-0 by construction, REPhase-parity tested.
  - **FFT cepstral path** (`fir/mod.rs::generate_model_fir`) — every
    other configuration: Linear-Phase main, Composite + subsonic,
    Gaussian, Custom measured targets.
- **Alignment delay convention** (b141.10): положительное значение =
  полоса ИГРАЕТ ПОЗЖЕ (паритет с HQPlayer). Единая точка —
  `alignmentPhaseDeg` (types.ts, −360·f·τ); legacy-проекты мигрируются
  при загрузке (`migrateDelayConvention`). Менять знак где-либо
  точечно — запрещено.
  Σ target (SPL/GD/IR) суммирует цели БЕЗ DELAY (b141.113, TARGET_DELAY
  в sum.ts): DELAY компенсирует сдвиг замера, у цели его нет.
  Исключение (b141.114, `targetCarriesDelay`): ни у одной полосы нет замера
  с фазой → DELAY — проектная задержка, Σ target её несёт (иначе в проекте
  из одних целей DELAY не виден ни на одном графике Σ).
  Решается по ВСЕМ полосам проекта (b141.130, опция `targetDelayed` у
  `evaluateSum`), а не по показанным в легенде.
- **Golden baselines платформо-зависимы** (b141.13): хэши FIR бит-точные,
  libm (tan/cos) различается macOS↔Linux. golden_fir скипается на чужой
  ОС, pipeline_contract сравнивает только routes. Re-baseline: удалить
  json и прогнать тест дважды.
- **WAV delay convention** (b141.14, уточнена в b141.19): выравнивается
  **ЗАДЕРЖКА** (ведущие нули), а НЕ позиция пика. Все пути дают N/2
  ведущих нулей — cepstral min-phase получил тот же адаптивный сдвиг
  `min(N/2, n-1-last_significant)`, что и IIR-путь (cepstral.rs, после
  realized-анализа — кривые плота не сдвигаются).
  **Пик min-фазной полосы законно стоит ПОЗЖЕ N/2** на время нарастания
  фильтра: НЧ-секция физически достигает максимума позже ВЧ. Попытка
  целиться пиком в N/2 (пробовали в аудите 2026-08-19) рассинхронизирует
  полосы на разницу времён нарастания — сумма LR4-двухполоски проседает
  на −1.15 dB на 400 Hz вместо ровных 0.00 dB. Формулировка «все пути
  кладут пик у N/2» была неточной и спровоцировала ложную находку.
  Идея «генерация на 2N» не нужна: комната для хвоста при задержке N/2 —
  ровно N/2, адаптивный сдвиг честнее (контент важнее задержки).
  Фактическая задержка возвращается в `wav_delay_samples`; недобор
  (хвост не уместился) — предупреждение при экспорте. С b141.61 окно Σ
  показывает под полем DELAY «конв. X» = выравнивание + недобор
  (`convolverDelaySeconds`, по тому же FIR, что экспортируется,
  `firExportRequest`) — это число вводится в конвольвер.
  Acceptance: `tests/wav_peak_convention.rs` — `two_way_sum_stays_flat`
  (главный инвариант), `wav_delay_matches_the_leading_zeros`,
  `short_taps_lf_tail_falls_short_of_center_and_says_so`.
- **Min-phase reconstruction for the plot** (`dsp::minimum_phase_on_log_grid`,
  Tauri `compute_minimum_phase`, 2026-09-05): ALWAYS pass the export
  `sampleRate` — Nyquist must come from the sample rate, never from the last
  grid point; magnitude beyond the grid is extrapolated by its log-log slope,
  never held flat. Grid-dependent phase was 30–100° off the exported FIR.
  Pinned by `min_phase_matches_analytic_bw2_hp_on_both_grids`.
- **Eval cache keys are built from a snapshot** (`snapshotBandRequest`,
  b141.27) — never key from the live store proxy and then read the proxy
  after an await. Do NOT JSON-clone bands before `evaluateSum`: the cache
  keys measurements by object identity, a clone = guaranteed miss.
  The snapshot also copies `freq` (b141.42): a store-proxy grid reaching the
  cached result makes structuredClone throw DataCloneError — Σ IR/Step drew
  nothing for 10 releases because of it.
- **Taps**: `fir::taps_valid` (power of two, 32..=`MAX_TAPS`) is checked in
  both generators and in `validate_project` (load_project/load_snapshot). The
  vDSP FFT `assert!`s otherwise and a panic in an async command hangs the
  IPC promise forever. `MAX_TAPS` = 2^20 since b141.35 (was 2^18) — a product
  limit, not a backend one: vDSP takes radix-2 setups to log2n=23, and the
  largest transform a 1024K export runs is 2^21 (`generate_half_window` asks
  for 2x the taps). Quote the constant, never the number: the three error
  messages that spelled out 262144 had to be fixed when it moved.
- **Export sets** (b141.35): `STANDARD_SAMPLE_RATES` / `STANDARD_TAPS` in
  lib/types.ts are the ONLY values the UI offers, and `loadProject` silently
  falls back to 48000/65536 for anything else. Rust already accepts
  8000..768000 for the rate, so a new rate is a frontend-only change; a new
  tap count is not. Pinned against the Rust limits by
  `src/lib/__tests__/export-sets.test.ts`.
- **The window does NOT apply on the IIR route** (b141.36): the analytical
  cascade builds its impulse by running a delta through the biquads and fades
  only the last 5 % with its own raised cosine — `config.window` is never
  read. The Export tab disables the Win dropdown when a band takes that route
  (`fir.route`, reported by `dispatchFirInvoke` — do NOT re-derive the
  condition in the UI, that is a second predicate beside `pick_fir_route`).
  Pinned by `iir_route_output_is_identical_for_every_window`. Window choice
  matters on the cepstral route, and mostly at short tap counts or sharp
  target transitions: on a smooth LR4 target at 16384 taps the spread between
  Rectangular and FlatTop is 0.015 dB, on a brickwall it is 170 ms vs 67 ms
  of pre-ringing.
- **Export metrics: pre-ring ≠ floor** (b141.37, `lib/export-metrics.ts`).
  Pre-ring = first crossing of −60 dB → peak; floor = loudest pre-peak
  level OUTSIDE the ring zone (2 + slope/12 periods, ≥ 4, of the band's
  linear-phase HP/LP). The old single −80 dB threshold read wrapped tails
  as ringing: 79 ms at 64K vs 5.5 ms true on a real 352.8 kHz band with
  20/30 Hz PEQ boosts. A floor louder than −66 dB raises the threshold and
  the value is shown as a lower bound («≥»). Do not widen the zone "for
  safety" — the plateau also lies inside it (10 periods let a −37 dB
  plateau pass as ringing). Pinned by `export-metrics.test.ts` (real
  impulses in gitignored `test-fixtures/prering/`).
- **Ultrasonic low-pass** (b141.40, `fir/ultrasonic.rs`): at export rates
  ≥ 88.2 kHz every FIR (both routes) gets a ZERO-PHASE Butterworth-8 @ 30 kHz,
  applied as a spectral multiply of the finished impulse. The FIR target now
  runs to 0.95·Nyquist — the old 40 kHz cap + noise-floor tail was a brick
  wall whose ringing read as 2.24 ms pre-ring on a 352.8 kHz tweeter. Chosen
  by measurement over BW4/BW8/LR24/LR48 × 30–50 kHz: 0.007 dB at 20 kHz,
  6.6 kHz ultrasonic noise bandwidth (wall 17, IIR unlimited 161), −4 dB
  worst-case peak. Do NOT make it min-phase: ~27 µs delay would reach only
  bands with content above 30 kHz (19° at a 2 kHz crossover). Causality is
  taken before the low-pass. 44.1/48 kHz exports are untouched. Pinned by
  `tests/ultrasonic_lp.rs`.
- **Working range 20 Hz–30 kHz** (b141.34): `F_MIN_WORK`/`F_MAX_WORK` in
  lib/types.ts, `dsp::F_MAX_WORK` in Rust — crossover/PEQ input limits,
  extension grid, plot X axis, default crossover split. Sample-rate-bound
  grids cap at Nyquist·0.95 (`fMaxForRate`). The LEVEL-MATCHING passband
  (auto-ref, Σ level match, export metrics) stays capped at `F_MAX_REF` =
  20 kHz on purpose — do not "unify" it with F_MAX_WORK.
- **Cepstral min-phase: LR/BW/Custom come from the digital cascade**
  (b141.51, `helpers::DigitalSection`): the Tauri `generate_model_fir`
  receives `highPass/lowPass`; on Composite + min main those sections are
  the same bilinear biquads the IIR route ships, and only the bounded
  residual (tilt, shelves, Gaussian, level) goes through Hilbert. A Hilbert
  of the floor-clipped steep rolloff stole 35° at an LR4 corner. Do NOT feed
  the ANALOG model phase to a causal realisation — an HP's analog phase is
  not causal in discrete time (zeros at f=0 ⇒ N/2-sample offset). Pinned by
  `tests/cepstral_model_phase.rs` (cepstral vs IIR 0.000°).
- **One Hilbert grid for plot and FIR** (b141.52): `reconstructTargetPhase`
  runs every Gaussian/subsonic term on 5 Hz–0.95·Nyquist with the absolute
  −150 dB floor; the FIR continues magnitude below its first grid point by
  slope (never flat). Pinned by `tests/plot_min_phase_matches_fir.rs`.
  The tilt is one of those terms on a min-phase main (b141.101,
  `fir::band::min_phase_main`; lin/mixed main → zero-phase tilt on both
  sides): `reconstructTargetPhase` takes the whole target, not hp/lp.
  Above 0.95·Nyquist the FIR request continues by slope on a min-phase main
  too (b141.101) — a −150 dB noise-floor step there lagged the cepstral
  phase 91° at 15 kHz vs IIR. The linear main too since b141.112: its floor
  step was a zero-phase brick wall in a tweeter HP's passband (LR4 2 kHz at
  44.1/48 kHz: 7.3–8.0 ms pre-ring to −60 dB, 230–250 ms to −100 dB; 0.7–0.9 /
  1.8 ms continued). Pinned by `tests/linear_top_edge.rs`.
  The tail HOLDS the last phase (b141.115 — 0° under a mixed main's verbatim
  model phase was a step, 0.2–0.4°) and its slope is capped at max(tilt, 0)
  (a shelf still rising at the edge must not lift the ultrasonic band).
  Pinned by `fir::band` `cepstral_min_phase_matches_iir_up_to_nyquist`,
  `tilt_phase_of_the_plot_is_the_fir_phase`.
- **Sections at/above 0.49·sr** (b141.101, `fir::SECTION_MAX_FRACTION`):
  no RBJ biquad exists there (poles outside the unit circle → NaN WAV). One
  rule for both routes: PEQ there is dropped, a crossover or shelf there
  routes to cepstral (its in-band part), each with a user warning
  (`BandFirResult.warnings` → export toast). Never an error, never NaN.
  The plot drops the same PEQ (b141.127, `fir::band::peq_response_as_exported`,
  behind `compute_peq_complex`): Corr FIR drew it beside an impulse without it.
- **The FIR is level-free** (b141.101): `generate_band_fir` evaluates the
  target with `reference_level_db = 0` — the level used to move «Макс.
  подъём», the noise floor and `peak_boost_db`. `norm_db` gets the level
  added back so `realized_mag + norm_db` = the requested response.
- **The file peaks at 0 dB down to DC** (b141.133, `fir::helpers::file_peak_db`,
  `dsp::below_grid_db`): the norm also reads the bins under the grid's 5 Hz, and
  a curve still rising toward DC there saturates (a falling one still continues
  by slope, b141.52). A tilt of −1 dB/oct ended +7.8 dB over full scale at DC,
  LS 8 Hz +12 dB +12.3 dB (22 dB lift). A boost costs its full size in level:
  a low shelf or Linkwitz transform +12 dB without an HP puts the band at −12 dB
  — by design; an HP 20 Hz brings it back to about −4.5 dB (LT 30 Hz +12 dB).
  Pinned by `tests/below_grid_peak.rs`.
- **Band SPL tab «FIR» and «PEQ» are at the file's level** (b141.140): FIR =
  `realizedMag` itself (peak ≤ 0 dB, as on the Export tab), PEQ shifted by the
  file's normalization (`peqFileShiftDb` = level − normDb, handles too). Do not
  lift them onto «target + PEQ» — the file never carries +20 dB of shelf.
- **«Corrected» = measurement + PEQ + `filterSection`** (b141.48): HP/LP,
  tilt, shelves and the ultrasonic LP — the whole level-free section the FIR
  bakes in. One TS builder for band, band IR, Σ and Σ IR.
- **Host-side settings** (b141.50): per-band level and alignment delay are
  NOT written to the WAV; the export names the delay for the convolver.
  Polarity IS written since b141.100: an inverted band's WAV is negated
  (`_INV` in the name), the Export tab draws that file (phase +180°) and its
  INV checkbox is the band's own NOR/INV flag.
- **«Макс. подъём»** (b141.53) caps target+PEQ once on the cepstral route;
  the IIR route cannot cap biquads and the export warns above the limit.
- **Wrapped-phase interpolation is delay-aware** (b141.49,
  `interpPhaseOnGrid` with `mag`): bulk delay removed before shortest-arc
  interpolation — > 180° per bin above ~10 kHz at 2–3 ms otherwise.
- **Refinement correction is min-phase on a linear main** (b141.85,
  `iterative_refine`): the correction (refined − requested) rides with the
  PEQ Hilbert term, not with the zero-phase main. Zero-phase, it was a
  symmetric copy of the window-cut min-phase PEQ tails: −50 dB of 25–35 Hz
  pre-ring 10–200 ms ahead of the peak on a real woofer (+6 dB @ 23 Hz),
  −97 dB after. Mixed phase (HP min + LP lin, b141.86): the correction gets
  its own Hilbert on top of the fixed model phase (−52 → −97 dB). Pinned by
  `tests/refine_no_prering.rs`.
- **Refinement never lifts a request under the noise floor to it** (b141.141,
  `iterative_refine`, floor = min(noise floor, request) on every route, as the
  digital section had since b141.51): clamping a PEQ cut under the floor up made
  the correction an inverted cut whose Hilbert (mixed phase) stripped the cut's
  phase from the passband (8° at 1 kHz, 94° at the knee). Invariant: the
  refinement never grows the phase error vs the model by > 0.5° above 100 Hz
  (3° at the LF edge, where it restores window-cut PEQ tails), wherever the
  band is above −140 dB. Pinned by `tests/refine_phase_invariant.rs`
  (phase modes × families × PEQ placement × 48k/176.4k).
- **Optimizer PEQ rules** (b141.92–95, manual filters exempt — only flagged
  in the «мс» column): boosts only where the target is within «Подъём до»
  of its reference (`PeqConfig::boost_range`); boosts and cuts shallower than
  3 dB stay wide, Q ≤ 2 (`q_envelope::q_cap_for_gain`); no filter rings to
  −100 dB longer than half the export file (`max_ring_ms`, same model as the
  UI column, `q_envelope::ring_ms` ↔ `peqRingCost`). Narrow LF boosts chased
  position-made dips and rang (+43 ms of decay at 91 Hz on a real woofer).
  Pinned by `tests/peq_boost_floor.rs`, `peq_ring_limit.rs`, `peq_q_rules.rs`.
  b141.149: one Q ceiling, `q_envelope::q_cap(freq, gain)` — the low-pass is not
  part of it. «Q ≤ 2.5 above the low-pass» (five copies, plus a penalty from
  Q 1.5 on every filter there) left a break-up peak beyond the crossover
  half-cut: +15 dB Q 6 → +6 dB left, a real sub's peak 1.5 dB HIGHER after the
  PEQ. Above the low-pass only boosts and shallow cuts stay wide
  (`q_envelope::wide_only`). The optimizer does NOT read the FIR noise floor
  (−150 dB): its reach into the stopband is «Порог, дБ» (60). Pinned by
  `tests/peq_breakup_cut.rs`.
  b141.101: the ring limit is a guarantee — `q_envelope::fit_ring` lowers Q
  no further than Q_MIN (0.5) and then lowers the gain; a boosting shelf
  promotion may not lift outside `boost_range` more than the peaking band it
  replaces; `max_error_db` is measured on the filters actually returned.
  b141.106: the hybrid flat line is the MEDIAN of the measurement over
  HP..LP inside the optimized range (`peq::passband_median`) — a mean over
  HP..LP took the roll-off below the range start (−17 dB at 20 Hz) and put
  the line 1.5 dB under a real sub's passband (four filters cut it down).
  «Без отражений» is 1/6 octave below 100 Hz (was 1/48): it keeps a +6 dB
  Q 5 mode at +5.4 dB but only partly removes room ripple whose period is
  wider than the window (4 Hz at 30 Hz). Pinned by `tests/peq_flat_level.rs`.
- **Linkwitz transform = a PEQ type** (b141.107, `PeqFilterType::LinkwitzTransform`,
  `lib/linkwitz.ts`): `freq_hz` = assumed sealed-box f0, `q` = its Qtc,
  `gain_db` = LF lift → BU2 at fp = f0/10^(gain/40). No new PeqBand field.
  THEORETICAL by design (the measured bottom edge is often the sweep start —
  wall 10x4: 35–97 dB/oct, phase the wrong way): marked «≈» in the table.
  The optimizer keeps enabled transforms and fits on the model below f0 +
  the transform (`measurementWithTransforms`). Same bilinear biquad on both
  FIR routes (`peq::linkwitz_coeffs`). Pinned by `tests/linkwitz_transform.rs`,
  `peq_flat_level.rs::wall_sub_band_with_a_linkwitz_transform`.
- **Section ring** (b141.111, `fir/section_ring.rs`, Tauri `compute_section_ring`,
  FilterBlock): the ФВЧ/ФНЧ ring to −60/−100 dB is measured on the section's
  own impulse at the export rate (min LR/BW/Custom/Bessel = analog at the
  warped frequency, Gaussian min = cepstrum on the FFT grid — grows until its
  aliasing floor is 40 dB under −100 dB, linear = zero phase + the plot's
  Hilbert terms). An HP is read on 1 − HP (click removed) — reading against
  the click made it rate-dependent (×4.8 instead of ×10 for 100 Hz vs 1 kHz).
  Warns when the −100 dB tail exceeds half the file (linear: either side;
  min: rise + tail, b141.115). Asymmetric linear (Gaussian + subsonic) shows
  before/after apart (`lib/section-ring.ts`).
  Pinned by `tests/section_ring.rs` vs the exported WAV (it found the linear
  main's 0.95·Nyquist wall, fixed in b141.112).
- **Pre-ring audibility of a linear section** (b141.153, `fir/prering_audibility.rs`,
  algorithm from the «5 полос» project): the first-lobe level is fc-invariant, so
  it is not the verdict (kept in the tooltip). The section impulse (peak 1, HP on
  1 − HP) through 4th-order gammatones fc·2^−1.5…fc·2 in ½ ERB, energy before
  t_peak − τ (1/2/5 ms) vs ISO 226 over 200 ms; the UI adds «Пик у слушателя»
  (project setting, 105 dB SPL). Envelope = 2·|y| on EVERY bin, negative
  frequencies included — an analytic signal is not causal (LP DC through the
  skirt, −8 instead of −37 dB). Green M(1 ms) ≤ −6, red M(5 ms) > 0.
  b141.155: τ counts from the main lobe's EDGE (`section_ring::first_pre_lobe`,
  first sign change back from the peak), never from the peak: the main lobe
  lasts ~0.5/fc, so at 95 Hz a 2 ms window from the peak read the attack's own
  front (−4.3 dB) as pre-ring (LR 24 dB/oct +14.9 → −4.5 dB). The attack's smear
  is group delay. No pre-lobe (LR 12 dB/oct, Gaussian M ≤ ~1.4) = no pre-ring.
  Pinned by `prering_audibility::matches_the_reference_table` («5 полос» values).
- **Complementary crossover «1 − H»** (b141.109, `FilterConfig::complementary`,
  `target::complement_active`): a section = 1 − |its mirror| (same type/order/
  Q/freq). Honoured only on linear phase and not for Custom Q > 0.708
  (`COMPLEMENT_CUSTOM_Q_MAX`, 1 − |H| changes sign). UI (b141.110): a type
  «1 − H (вычитание)» in the Type dropdown, offered only against a linked
  «Произвольный Q» ≤ 0.708 (`complementPartnerOk`); choosing it turns linear
  phase on for the link; `withCrossoverOf` drops it when the partner stops
  qualifying. Rust stays family-agnostic (the matrix covers every family). A band with BOTH sections linear and one complementary is
  HP + LP − 1, not HP·LP — the product leaked +0.9 dB (BW1) in a 4-way sum;
  the additive form telescopes to exactly 1. One side of a link only
  (`withCrossoverOf` clears the partner). Everything goes through
  `target::evaluate`, so plot, Corrected and FIR agree. Pinned by the
  `LinComp` rows of `export_matrix_4way.rs` (design ±0.01 dB, files ±0.05 dB).
- **Nested crossovers** (b141.134, b142.1, `lib/nested-crossovers.ts`, `FilterConfig::nested`,
  `nestedCrossovers` + `nestedCrossoversMode` settings, «Вложенные» + tree selector): a tree of pairs that
  sum to 1 sums to exactly 1, so a band also carries the LPs/HPs of other
  crossovers and stops leaking past its neighbour. Four topologies (`center`, `low_first`,
  `high_first`, `edges`) live in TS; Rust only multiplies `nested` into the section's
  magnitude (`target::section_response`, linear sections only), and `section_ring` spans
  gammatone channels across `min..max` of own + nested corners. `nested` is
  DERIVED: a `createComputed` in stores/bands.ts rewrites it from the crossovers
  and the flag (it reads `nested` too, so an undo gets re-derived) and does not
  mark the project dirty. Changed lists bump `bandsVersion` (b141.136): the plot redraws on it
  alone, and the flag's setter only marks settings dirty. Absent when empty — keys, snapshots and golden stay
  as they were. Only linear LR/Gaussian pairs qualify; «1 − H» (HP + LP − 1 as a
  whole) and other families split the chain. A nested HP below the band's own
  counts in `ringZone`. Pinned by `tests/nested_crossovers.rs`, the `LinNested`
  rows of `export_matrix_4way.rs`, `nested-crossovers*.test.ts`.
- **Bilinear digital cascade** (IIR path) has frequency-dependent
  deviation up to ~20° vs analog reference accumulated over 8 biquads.
  REPhase reference comparison gives tighter empirical bound (≤ 2.5° on
  sr=44.1k). Not a bound for a high LP at a low rate: LR4 15 kHz at 48 kHz is
  3.3° at 500 Hz, 27° at 4 kHz, 48° at 8 kHz plot vs file (audit 2026-10-29). UI plot guardrail uses 25° tolerance — hard fail signals a
  real regression beyond bilinear math.
- **Shelf phase on a linear main is zero** on the plot and in the file (b141.125,
  `target::linear_main` — no min-phase crossover, none at all counts): the FIR
  is zero-phase, `target::evaluate` used to draw the shelf's analog phase (27.6°
  at the corner of HS 4 kHz +6 dB). Pinned by
  `plot_min_phase_matches_fir::shelf_phase_of_the_plot_is_the_file_phase`.
- **Target shelves: analog on the plot and cepstral route, RBJ on the IIR
  route** — known bilinear deviation, kept on purpose (audit 2026-10-23 1.5).
  The RBJ shelf IS the pre-warped bilinear transform of the same analog
  prototype, so the difference is pure frequency warping near Nyquist:
  HS 10 kHz −6 dB at 44.1 kHz → −0.72 dB / +6.9° at 15 kHz, +12.9° at
  20 kHz; negligible for LF shelves and at ≥ 88.2 kHz. A single biquad cannot
  match the analog curve; making the plot digital would need the export rate
  in every `evaluate_target` call. Do not "fix" one side pointwise.

## State & history conventions (b141.103–105, audit 2026-10-23)
- **Undo covers band content only** (target, PEQ, measurement, crossovers,
  order, smoothing). Export/FIR/optimizer settings are project settings, not
  history: undo never rolls them back. Every such signal is a
  `settingSignal()` (stores/bands.ts) — its setter marks the project dirty on
  a real change. New global setting → `settingSignal`, never `createSignal`.
- **Dirty vs save:** `doSave` clears the flag only if `dirtyGeneration()` did
  not move during the write.
- **Quit goes through the close confirmation** (b141.143, `quit_guard.rs`): Dock
  Quit and ⌘Q are `terminate:`, which tao never asks about — the delegate gets an
  `applicationShouldTerminate:` that cancels and emits `request-close-confirm`
  unless `allow_close` is set. Any new exit path must end in `close_window_now`.
- **Band IR/Step, Σ IR and the FIR use the RAW measurement**; screen
  smoothing applies to SPL only.
- **Measurement copies into the project** go through Rust
  `copy_into_project_unique` (same-named files from different folders get
  `_2`, `_3`…). Paths: split on both «/» and «\\» (`pathBaseName`).
- **Measurement delay estimate without a sample rate** assumes the smallest
  standard rate ≥ 2·f_last (≥ 48 kHz) — the parsed file never carries one.
  A NEGATIVE delay (measurement starts before t = 0 — REW acoustic timing
  reference) is removed, i.e. shifted later (b141.145), only when the
  excess-phase fit and the impulse peak (read circularly, phase unwrapped
  first) agree; an unbacked negative fit falls back to the impulse, ≥ 0.
  Pinned by `phase::tests::a_measurement_starting_before_zero_is_shifted_later`.
- **Modals:** every dialog renders through `components/Modal.tsx`; the stack
  in `lib/dialog-keys.ts` lets Escape/backdrop close only the top one and
  turns app hotkeys off while any modal is open. NumberInput fires onChange
  only on a real value change.

## Debugging Rules
- **NEVER guess at root cause.** Always add diagnostic logging first, get user's console output, then fix based on evidence.
- **Log file (b141.63):** `~/Library/Logs/PhaseForge/phaseforge.log` (Windows `%LOCALAPPDATA%\PhaseForge\logs`)
  holds all Rust `tracing` output plus the frontend's console.error/warn and every `console.log("[TAG] …")`
  (lib/log-forward.ts → `log_frontend`), project opens included. Read it yourself after the user reproduces —
  don't ask them to copy the devtools console. Tag diagnostics `[XX]` so they are forwarded. Menu: Файл → «Показать журнал…».
- Do not attempt more than 2 fix iterations without diagnostic data.
- Before fixing chart/rendering bugs, read the relevant render function END TO END — don't patch blindly.
- SolidJS gotcha: signals inside async functions are NOT tracked by createEffect. Read them synchronously before any await.
- **Cascade detection.** If the same fix is needed in 3+ places (duplicate copy functions, parallel pipelines, mirror tests) — STOP, surface the architectural duplication to the user before pointwise patches. One refactor beats five cascaded fixes.

## Adding fields to shared structures
- Before adding a field to a struct (e.g. FilterConfig, BandState): grep for ALL functions that copy this struct field-by-field. Known duplicate sites must be enumerated in the prompt and updated in the same commit.
- Snapshot site: `snapshotBandRequest` (band-evaluator/evaluate.ts) copies
  target/peqBands/settings — a new DSP-relevant field must be included in
  `bandContentKey` (cache.ts) too, or the cache serves stale results.
- Copy sites in this repo (актуально с b141.71): `cloneFilterConfig` (lib/types.ts — single source of truth; все прод-сайты идут через него), `withCrossoverOf` (types.ts — общие поля связанного кроссовера, 3 сайта в bands.ts), `captureOptimizedTarget` (stores/peq-optimize.ts), test mirrors (FilterBlock.test.tsx, bands.test.ts), site re-implementations в lib/__tests__/filter-clone.test.ts.
- Project schema: a new saved field must also exist in Rust `project.rs` — `tests/project_contract.rs`
  (fed by `project-contract.test.ts`) fails on any field the Rust round trip drops (b141.71).
- Forgetting one site = silent loss of the new field across part of the pipeline. Caught only via UI testing on real workflow, expensive.

## Testing / Verification
- **Exported-WAV matrix** (`tests/export_matrix_4way.rs`, b141.108, ~35 s):
  4 flat bands at 100/500/2000 Hz × every family (LR/BW/Bessel 1–8,
  «Произвольный Q», Gaussian M ± subsonic) × 4 phase modes, export rates/taps
  and all 20 windows; each WAV is read back FROM DISK, FFT'd and compared with
  the design (bilinear pre-warped for all-min-phase LR/BW/Custom/Bessel bands,
  analog otherwise), its N/2 delay and causality, and the sum of the four.
  Any change to FIR generation, routing, refinement or the plot's phase
  terms must keep it green — it caught the zero-phase refinement, the
  Hilbert Bessel and the floored subsonic phase. Report:
  src-tauri/target/export_matrix_report.md.
- After every fix, verify that existing functionality on OTHER tabs/views still works.
- Fixes to one component must not regress others (Export fix must not break IR, snapshot fix must not break legends).
- Before committing, mentally trace: "what else reads/writes this state?" — if unsure, grep for the variable name.
- **Repro tests must use production parameters, not synthetic.** Copy ALL parameters from the user's logs (freq grid, taps, sample rate, narrowband_limit, etc.) — not simplified defaults. A test that uses `5–40 kHz` instead of the user's `20–20 kHz` may pass while the bug persists.
- **Golden snapshots before refactor.** Before any architectural refactor: capture golden snapshots / hashes of current outputs for the canonical fixtures. Only way to prove "no behaviour change" on each stage.

### DSP testing strategy (lesson from b140.7.x — 14+ iteration cycle)
When a DSP bug has visual manifestation (REW, Plot, etc.) but the
in-code behaviour reads correct:

1. **External reference tests beat UI verify cycles.** Build a fixture
   directory (`test-fixtures/<reference-tool>/`) with WAV/snapshot
   output from an industry tool the user trusts (REPhase, Acourate,
   REW). Cargo integration test compares PhaseForge output bin-by-bin
   at key passband freqs. Tolerances calibrated to the math floor
   (e.g. bilinear vs analog: ~3° passband). PASS → DSP correct,
   problem is elsewhere (renderer, encoder, reader).
2. **Test fixtures gitignored** — large binary files. Tests skip
   cleanly when missing so CI / clean checkouts still pass.
3. **Subjective UI verify is a tie-breaker, not the primary signal.**
   Once REPhase tests PASS, treat user "still looks wrong" as a UI /
   reader question, not a DSP regression.
4. **Internal guardrail tests use loose tolerances** (20–25°). They
   catch math broken beyond bilinear deviation, not bilinear vs
   analog mismatch which is fundamental.
5. **Iteration pacing**: if 3+ rounds of "fix → user says still
   broken", STOP and demand external-reference fixtures. Continuing
   without them is the entry to a 10-iteration cascade (see
   `docs/archive/b140.7-min-phase-iir/`).

## Workflow
- Commit after EACH completed block of changes — not after a giant batch.
- Format: `type: description (bNN)` — feat/fix/cleanup/chore
- Run code review (7-vector audit) before marking a feature complete.
- Co-Authored-By trailer in every commit.

## Versioning rule (с b140.7.1)
Каждый промт / прим. fix / diagnostic patch (даже инкрементальный
внутри одной major версии) — **обязан bump версию**: b140.7 →
b140.7.1 → b140.7.2 etc. И tauri.conf.json title, и lib.rs startup,
и version.ts — все три. Это даёт visual confirmation в title bar
что новый код применён; без bump-а невозможно отличить пересборку
от no-op (пользователь не знает старый бинарник запущен или новый).

## Build & Development
- **Dev**: `cargo tauri dev`
- **Release**: `cargo tauri build` -> launch from `target/release/bundle/macos/PhaseForge.app`
- **NEVER**: `cargo build --release` — it does NOT embed frontend assets correctly
- If white/black screen after build: kill all processes on port 1420, rebuild clean

## End-of-prompt automation (с b140.3.x)
В конце **каждого** промта (включая diagnostic patches без коммита) —
Code-сессия выполняет автоматически (без отдельной просьбы пользователя):

1. **Закрыть ВСЕ варианты запущенного PhaseForge** (dev, release, dmg):
   ```
   osascript -e 'tell application "PhaseForge" to quit' 2>/dev/null || true
   pkill -9 -f -i "phaseforge" 2>/dev/null || true
   pkill -9 -f "tauri dev" 2>/dev/null || true
   pkill -9 -f "tauri-driver" 2>/dev/null || true
   sleep 1
   lsof -ti:1420 | xargs kill -9 2>/dev/null || true
   lsof -ti:5173 | xargs kill -9 2>/dev/null || true
   sleep 1
   ```

2. **Запустить dev в фоне** (для быстрой итерации):
   ```
   cd /Users/olegryzhikov/phaseforge && nohup cargo tauri dev > /tmp/phaseforge-dev.log 2>&1 &
   ```

3. Сообщить пользователю что dev запущен, путь к логам — `/tmp/phaseforge-dev.log`.

Это экономит время на каждом цикле — пользователь сразу видит результат
без ручного перезапуска. Для финальной сборки `.dmg` (release) —
по запросу пользователя, не автоматом.

## Diagnostic patches — обязательный маркер (с b140.6)

Любой временный diagnostic patch (без bump, без коммита) **обязан**
добавить строку в startup log `src-tauri/src/lib.rs` рядом с версией:

```rust
tracing::info!("[DIAG ACTIVE] <тег>: <краткое описание>");
```

Пример: `[DIAG ACTIVE] MP-peak: post-IFFT/window/iter peak idx`.

**Зачем**: версия `bNN` не меняется на diagnostic патчах →
неотличимо «диагностика применена» vs «инкрементальная пересборка
без изменений». Маркер виден в первой же строке после рестарта dev,
путаницы нет.

**Откат**: при удалении диагностики — убрать и маркер.

**В каждый diagnostic промт включать step 0**:
```
cd /Users/olegryzhikov/phaseforge
git diff --stat
```
Должны быть modified файлы в `src-tauri/`. Если пусто — патч не
применён, не запускать build.

## Token Economy (Claude Max subscription)
- **No progress narration.** Don't describe what you're about to do — just do it.
- **No confirmations.** Don't ask "shall I proceed?" — proceed.
- **No summaries after completion.** User can read the diff.
- **Minimal output.** Return only: changed file paths + one-line result. No explanations unless asked.
- **Read only what's needed.** Don't read whole files — grep for the specific function/line first.
- **One task per message.** Don't batch unrelated changes into one response.
- **Errors:** show only last 20-30 lines of output, not full logs.

## Timestamps (Claude Code CLI)
Каждый ответ Claude в CLI начинается с **актуального** timestamp для
разметки работы пользователя. Никаких выдуманных дат.

- **В начале каждого ответа** — выполнить `date '+%H:%M'` через bash и
  использовать вывод. Формат: `[HH:MM]` префикс.
- **Никогда** не писать даты или время "от себя" — только из `date`.
- **При записи в файлы** (CLAUDE.md, changelog, TODO, commit messages
  кроме `(bNN)` маркера) — если нужна дата, сначала `date '+%Y-%m-%d'`,
  иначе — не писать (использовать relative references типа "после b138
  каскада").
- Git commit timestamps авторитетны — для истории смотреть
  `git log --format='%ai %h %s'`.

## Communication style (Cowork side)
- All chat replies in Russian. No internal code identifiers (function names, type names) in user-facing explanations. Refer to UI labels and DSP concepts the user can see.
- One step per response. Do NOT predict the next step ("after this works we'll do X") — wait for the user's confirmation of current step result.
- After a failed fix attempt: STOP, request diagnostic data, do NOT propose a second hypothesis blindly.

## Refactor — when NOT to propose unified entity migration
Из опыта b140.2.x (11 итераций каскада на миграцию SUM через копирование legacy, паритет не достигнут):

- ❌ Legacy DSP функция ≥ 500 строк inline → НЕ предлагать миграцию через копирование legacy hacks. Накопленные неявные deps (avgRef, normalization timing, phase reconstruction depth, display state, separate IR grid) выявляются по одному при visual testing.
- ❌ Visual-only тестируемый код без automated visual regression → каждый fix требует ручную проверку, каскад почти неизбежен.
- ✅ < 200 строк, чистая pure function → unified migration ок.
- ✅ Полное automated test coverage (включая phase, не только magnitude) → миграция безопасна.

**Что РАБОТАЕТ для большого legacy кода (опыт b140.3.x — 8 итераций до паритета):**
- **Start from scratch** с минимальным новым pipeline.
- Физически мотивированные правила (per-band normalize, target+Hilbert extension), не legacy mimicry. (Width-aware excess limiter убран в b141.97: опускал полосу целиком из-за горбов вне пассбанда — средний уровень пассбанда уходил на 0.2–1.4 dB ниже цели.)
- Маленькие шаги: одна категория кривых за один промт (target → corrected → measurement → IR).
- Single point of truth: extension/normalization логика в одном месте (evaluateBandFull, не в evaluateSum).
- Honest pipeline: что используется в SUM, то видно на band view (faded для synthesis).

Накопленные emergency hacks legacy не унифицируются — выкидывать и переоткрывать необходимые правила физически.

## Prompt effectiveness tracking
С b140.2.2 каждый промт начинается с самооценки и заканчивается
фактической после результата. Накопленные слабые места:
- Synthetic tests PASS, real FAIL — fixture from real production
  project (`test-fixtures/` gitignored). For DSP — external reference
  WAVs (REPhase / Acourate), see `tests/rephase_compare.rs`.
- Phase domain не покрывается magnitude-тестами — acceptance явно
  проверяет phase где relevant.
- При extension magnitude — phase должна быть согласована (та же
  target phase или Hilbert от extended magnitude).
- Большие промты с N фиксами → partial реализация → каскад.
  Trade-off: малые промты сами по себе создают каскад. Pre-flight
  audit перед промтом ловит false hypotheses.
- **UI-driven debugging spawns cascades.** Если "пользователь видит
  X неправильно" → объективные тесты должны быть до DSP правок.
  Пример: b140.7.x от subjective REW screenshot → 14 итераций без
  acceptance до того как добавили REPhase fixture tests.

## Early architectural detection — главный системный гайд
Перед точечным фиксом в любой DSP/UI функции:

**Триггеры архитектурного сигнала** (любой = STOP, поднять архитектурный вопрос):
1. Один и тот же расчёт делается в нескольких файлах.
2. Добавление поля в структуру требует правки в N местах.
3. Фикс бага требует одинаковой правки в N местах.
4. Тестирование одного сценария PASS, другой FAIL.
5. Пользователь говорит «X раз пересчитываем», «дублирование».

**Действие при триггере:**
1. Описать дублирование явно (где какие функции).
2. Предложить два пути: точечный фикс vs refactor.
3. НЕ патчить пока пользователь не выберет.

**Когда поздно:** если пользователь сам говорит «давайте refactor» — я опоздал на 2-3 итерации. Должен был заметить раньше.

## UI conventions (b141.38)
- **Dialog keys go through `handleDialogKeys`** (lib/dialog-keys.ts): Enter on a
  focused button belongs to that button. Overlay handlers that ran the primary
  action on any Enter made «Не сохранять»+Enter save the project.
- **Numeric dialog fields: parse on input, clamp on blur/Apply.** `parseFloat(v)
  || default` and per-keystroke clamping both make a field uneditable.
- **CSS tokens must not reference themselves** — a cyclic custom property is
  invalid and silently drops the colour (--warn-amber was dead b141.4→b141.38).
- **UI language RU | EN** (b141.142, `lib/i18n.ts`, top-bar switch): every
  user-visible string is an inline pair `L("…", "…")` — Russian first and
  verbatim (tests query it). A string in a module-level constant does not switch:
  make it a function or call `L` at the render site. Code keys (plot series
  labels, `===`/`startsWith` targets, saved values) stay untranslated. Plurals
  via `plural(n, [ru×3], [en×2])`, never `n === 1 ? "" : "а"`. Backend messages:
  `crate::tr!(ru, en, args)` / `i18n::l` (Rust `i18n.rs`, set by `set_ui_language`).
  The choice is an app preference (localStorage), not a project setting.
- **Σ view edits under the plot** (b141.146, `components/SumStrip.tsx`): left to
  right in frequency order — a column per band (curve visibility, level,
  polarity, delay, PEQ state) and between two bands the card of their
  crossover; the right panel is absent in Σ. The cards ARE the band panel's
  filter block (`BandFilterBlock` in ControlPanel.tsx — one wired HP/LP editor
  for both places; do not write a second one). A linked pair with both sections
  is one card, anything else two blocks side by side. Curve cells are the plot's
  own legend entries (`findCellEntry`/`toggleLegendEntry` passed as props) — the
  old Σ matrix above the plot is gone, IR/Step switches sit in the toolbar.
  Leader lines: the crossover draw hook publishes each point's client X
  (`publishXoX`), the strip measures its cards. Pinned by `SumStrip.test.tsx`.
  b141.147: the separate crossover window is removed — a double-click on a
  point puts the caret in its card's frequency field; a dragged point writes
  the store's own section with a new frequency (never rebuild a FilterConfig
  from picked fields — the drag used to drop «1 − H»).
  b142: merged crossover cards pass `mergedNextBandId` to `BandFilterBlock` so
  the linked right-hand band's Gaussian subsonic protection checkbox and nested
  HP sections are editable/visible directly on Σ; Σ SPL also offers display-only
  `Фаза t₀` (HF arrival reference delay so causal delays don't wrap HF phase)
  and `Защитные` / `Вложенные` overlay checkboxes. Right panel is a resizable
  3-section vertical layout (`Замер` / `Цель` with editable shelves / `PEQ`)
  with fixed-height single-row `.cursor-readout` and `.band-curve-bar` (28 px)
  and synchronous LRU-cached `useCachedIpc` for section ring / PEQ decay so
  panels never jump post-render. Batch WAV export & convolver setup table live
  in `ConvolverSummaryDialog.tsx` + `fir-export.ts`.
- **Scroll-wheel adjustment goes through `lib/wheel-step.ts`** (b141.43):
  active only after the field is clicked (never preventDefault an inactive
  field — it freezes panel scrolling), steps from `wheelSteps` (macOS mouse
  notch = exactly 4.000244 px, trackpad deltas accumulate at 40 px), PEQ edits
  as one interaction (`peqDragging` + begin/commitInteraction) so Export/IR/GD
  rebuild once at the end.

- **PEQ «мс» colour is judged on the result** (b141.139, Rust `peq::net_decay`,
  Tauri `compute_peq_net_decay`, `peqNetVerdict` in lib/peq-quality.ts): the
  decay of measurement × all PEQ with and without the filter, through a real
  4th-order gammatone (1.019·ERB) at its resonance (fp for an LT), Schroeder
  to −20/−30 dB. Lengthening over the ear's own decay > 0.25 — red number,
  > 1 or the −100 dB tail past half the file — red row. The number is still
  the filter's own ring. The filter-alone law (b141.138, `peqRingVerdict`)
  over-flagged LF: a cut on a mode rings ×3–7 the ear alone yet shortens the
  room. A boost into a MIN-phase dip (reflection weaker than the direct) is
  its inverse and shortens too; only excess-phase dips or an off-centre boost
  lengthen. Measurement held flat past its ends (a roll-off there rings).
  Resonance < ½ oct inside the measurement → null (half-file rule only); no
  phase → b141.138 law. UI only — the optimizer is unchanged.
  The tail after the energy peak is read CIRCULARLY (b141.144): a measurement
  starting before t = 0 (overshot delay removal) peaks at the buffer end — cut
  there, −30 dB came back as ∞ → JSON null → the tooltip threw and froze the plot.
  Pinned by `tests/peq_net_decay.rs`, `peq-ring-cost.test.ts`.

## SolidJS Patterns
- `batch()`: wrap multiple signal updates to prevent intermediate effects
- PEQ drag: debounce via `peqDragging` signal + `setTimeout(150ms)`
- Store proxies: deep clone via `JSON.parse(JSON.stringify(obj))` before passing to async
- Gaussian min-phase: Rust `target::evaluate` returns 0 phase for Gaussian filters (and for the tilt); the min-phase terms come from Rust `compute_target_hilbert_phase` (b141.70), which `reconstructTargetPhase` calls only when a Gaussian/subsonic term or a tilt on a min-phase main exists (b141.101)
