pub mod mcp;
pub mod analysis;
pub mod dsp;
pub mod error;
pub mod export;
pub mod applog;
pub mod fir;
pub mod i18n;
pub mod io;
pub mod rew;
pub mod hqp;
pub mod fdtd;
mod hqp_template;
#[cfg(target_os = "macos")]
mod player_link;
mod mac_registry;
pub mod geometry;
pub mod project_inputs;
pub mod peq;
pub mod phase;
pub mod project;
mod project_folders;
mod project_files;
mod measurement_assets;
mod quit_guard;
pub mod recent;
pub mod snapshots;
pub mod target;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use dsp::SmoothingConfig;
use dsp::impulse::ImpulseResult;
use dsp::baffle::{BaffleConfig, BaffleStepPreview};
use dsp::merge::{MergeConfig, MergeResult};
use io::Measurement;
use peq::{ExclusionZone, PeqBand, PeqConfig, PeqResult};
use target::{TargetCurve, TargetResponse};
use tauri::{Emitter, Manager, WindowEvent};
use tracing::info;

pub struct AppCloseState {
    pub allow_close: AtomicBool,
}

#[tauri::command]
fn close_window_now(
    state: tauri::State<AppCloseState>,
    window: tauri::Window,
) -> Result<(), String> {
    state.allow_close.store(true, Ordering::SeqCst);
    match window.close() {
        Ok(()) => Ok(()),
        Err(e) => {
            // Reset so a subsequent CloseRequested still triggers the dialog.
            state.allow_close.store(false, Ordering::SeqCst);
            Err(e.to_string())
        }
    }
}

/// Validate an export destination. b141.6 (audit): delegates to the shared
/// write guard (traversal / null bytes / hidden dirs / launch persistence);
/// the old `contains("..")` heuristic also rejected legitimate "..." names.
fn validate_export_path(path: &str) -> Result<PathBuf, String> {
    project::validate_write_target(path)?;
    Ok(PathBuf::from(path))
}

/// b141.102 (audit 2026-10-23 2.6): arrays an IPC command zips or indexes
/// together must have one length — a mismatch was an index panic deep in
/// the DSP (interp_at, compute_group_delay, bulk_delay, the smoothing prefix
/// sum), and a panicking async command leaves the frontend's promise hanging.
fn check_lengths(cmd: &str, arrays: &[(&str, usize)]) -> Result<(), String> {
    let Some(&(first, n)) = arrays.first() else { return Ok(()) };
    for &(name, len) in &arrays[1..] {
        if len != n {
            return Err(format!("{cmd}: {name} has {len} points, {first} has {n}"));
        }
    }
    Ok(())
}

#[tauri::command]
async fn import_measurement(path: String) -> Result<Measurement, String> {
    info!("import_measurement: {}", path);
    let p = PathBuf::from(&path);
    io::import_measurement(&p).map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_smoothed(
    freq: Vec<f64>,
    magnitude: Vec<f64>,
    config: SmoothingConfig,
) -> Result<Vec<f64>, String> {
    info!("get_smoothed: {} points", freq.len());
    check_lengths("get_smoothed", &[("freq", freq.len()), ("magnitude", magnitude.len())])?;
    Ok(dsp::variable_smoothing(&freq, &magnitude, &config))
}


#[tauri::command]
async fn evaluate_target(target: TargetCurve, freq: Vec<f64>) -> Result<TargetResponse, String> {
    info!("evaluate_target: {} points", freq.len());
    Ok(target::evaluate(&target, &freq))
}

const MAX_STANDALONE_POINTS: usize = 1 << 16;

#[tauri::command]
async fn evaluate_target_standalone(
    target: TargetCurve,
    n_points: Option<usize>,
    f_min: Option<f64>,
    f_max: Option<f64>,
) -> Result<(Vec<f64>, TargetResponse), String> {
    let n = n_points.unwrap_or(512);
    let fmin = f_min.unwrap_or(20.0);
    let fmax = f_max.unwrap_or(dsp::F_MAX_WORK);
    // b141.102 (audit 2026-10-23 2.11): f_max = 0 gave a NaN grid, and the
    // point count was unbounded.
    if !(2..=MAX_STANDALONE_POINTS).contains(&n) {
        return Err(format!("evaluate_target_standalone: n_points {n} outside 2..={MAX_STANDALONE_POINTS}"));
    }
    if !(fmin.is_finite() && fmax.is_finite() && fmin > 0.0 && fmax > fmin) {
        return Err(format!("evaluate_target_standalone: bad range {fmin}..{fmax} Hz"));
    }
    let freq = dsp::generate_log_freq_grid(n, fmin, fmax);
    let response = target::evaluate(&target, &freq);
    info!("evaluate_target_standalone: {} points", n);
    Ok((freq, response))
}


#[tauri::command]
async fn remove_measurement_delay(
    freq: Vec<f64>,
    magnitude: Vec<f64>,
    phase: Vec<f64>,
    sample_rate: Option<f64>,
) -> Result<(Vec<f64>, f64, f64), String> {
    check_lengths("remove_measurement_delay",
        &[("freq", freq.len()), ("magnitude", magnitude.len()), ("phase", phase.len())])?;
    let delay = phase::estimate_delay(&freq, &magnitude, &phase, sample_rate);
    let distance = phase::compute_distance(delay);
    let new_phase = phase::remove_delay(&freq, &phase, delay);
    let residual_gd = phase::residual_group_delay(&freq, &new_phase);
    if residual_gd.abs() > 0.0002 {
        let what = if residual_gd > 0.0 { "undercorrection" } else { "overcorrection" };
        info!("remove_measurement_delay: WARNING {what}, residual GD={:.3}ms", residual_gd * 1000.0);
    }
    info!("remove_measurement_delay: removed {:.4}ms ({:.3}m)", delay * 1000.0, distance);
    Ok((new_phase, delay, distance))
}

/// Apply a user-specified delay (manual override).
#[tauri::command]
async fn apply_manual_delay(
    freq: Vec<f64>,
    phase: Vec<f64>,
    delay_seconds: f64,
) -> Result<Vec<f64>, String> {
    check_lengths("apply_manual_delay", &[("freq", freq.len()), ("phase", phase.len())])?;
    let new_phase = phase::remove_delay(&freq, &phase, delay_seconds);
    let distance = phase::compute_distance(delay_seconds);
    info!("apply_manual_delay: {:.4}ms ({:.3}m)", delay_seconds * 1000.0, distance);
    Ok(new_phase)
}

#[tauri::command]
async fn compute_impulse(
    freq: Vec<f64>,
    magnitude: Vec<f64>,
    phase: Vec<f64>,
    sample_rate: Option<f64>,
) -> Result<ImpulseResult, String> {
    let sr = sample_rate.unwrap_or(48000.0);
    info!("compute_impulse: {} points, sr={}", freq.len(), sr);
    check_lengths("compute_impulse",
        &[("freq", freq.len()), ("magnitude", magnitude.len()), ("phase", phase.len())])?;
    Ok(dsp::impulse::compute_impulse_response(&freq, &magnitude, &phase, sr))
}

/// b141.59: one part of a coherent Σ impulse — the band's own response on the
/// shared grid plus its alignment delay (s, positive = later) and polarity.
#[derive(serde::Deserialize)]
struct SumImpulsePart {
    magnitude: Vec<f64>,
    phase: Vec<f64>,
    delay: f64,
    sign: f64,
}

/// Σ IR/Step: each band interpolated on its own (smooth phase), delay and
/// polarity applied exactly on the linear FFT bins, then summed. Baking a
/// 3 ms delay ramp into the wrapped phase of the 1024-point log grid gave a
/// 25 % pre-response at 96 kHz (b141.59).
#[tauri::command]
async fn compute_sum_impulse(
    freq: Vec<f64>,
    parts: Vec<SumImpulsePart>,
    sample_rate: Option<f64>,
) -> Result<ImpulseResult, String> {
    let sr = sample_rate.unwrap_or(48000.0);
    if parts.iter().any(|p| p.magnitude.len() != freq.len() || p.phase.len() != freq.len()) {
        return Err("compute_sum_impulse: part length mismatch".into());
    }
    let views: Vec<dsp::impulse::SpectrumPart> = parts.iter().map(|p| dsp::impulse::SpectrumPart {
        magnitude: &p.magnitude, phase: &p.phase, delay_s: p.delay, sign: p.sign,
    }).collect();
    info!("compute_sum_impulse: {} points, {} parts, sr={}", freq.len(), parts.len(), sr);
    Ok(dsp::impulse::compute_sum_impulse_response(&freq, &views, sr))
}

/// Compute minimum phase from magnitude spectrum via Hilbert transform.
/// Input: freq (log grid), magnitude (dB), the export sample rate.
/// Output: phase (degrees) on the same grid.
///
/// 2026-09-05 audit: the result used to depend on the GRID, not on the
/// filter — the last grid point was treated as Nyquist (20 kHz on a
/// measurement grid, 40 kHz standalone), the magnitude was held flat below
/// `freq[0]` (a HP roll-off became a DC plateau) and the FFT had ~12 Hz bins.
/// That put every Gaussian / subsonic min-phase band 30–100° away from the
/// FIR that is actually exported. Now: true Nyquist from `sample_rate`,
/// log-log slope extrapolation beyond the grid, 2^17-point FFT, −120 dB floor.
#[tauri::command]
async fn compute_minimum_phase(
    freq: Vec<f64>,
    magnitude: Vec<f64>,
    sample_rate: Option<f64>,
    floor_db: Option<f64>,
) -> Result<Vec<f64>, String> {
    dsp::minimum_phase_on_log_grid(&freq, &magnitude, sample_rate, floor_db)
}

#[tauri::command]
async fn merge_measurements(
    nf_path: String,
    ff_path: String,
    config: MergeConfig,
) -> Result<MergeResult, String> {
    info!("merge_measurements: NF={}, FF={}", nf_path, ff_path);
    let nf = io::import_measurement(&PathBuf::from(&nf_path)).map_err(|e| e.to_string())?;
    let ff = io::import_measurement(&PathBuf::from(&ff_path)).map_err(|e| e.to_string())?;
    dsp::merge::merge_nf_ff(&nf, &ff, &config).map_err(|e| e.to_string())
}

#[tauri::command]
async fn preview_baffle_step(config: BaffleConfig) -> Result<BaffleStepPreview, String> {
    let freq = dsp::generate_log_freq_grid(256, 10.0, 24000.0);
    let result =
        dsp::baffle::compute_baffle_step(&freq, &config).map_err(|e| e.to_string())?;
    Ok(BaffleStepPreview {
        freq,
        correction_db: result.correction_mag_db,
        f3_hz: result.f3_hz,
        edge_frequencies: result.edge_frequencies,
    })
}

// ---------------------------------------------------------------------------
// Auto Align: PEQ commands
// ---------------------------------------------------------------------------

// b141.2: removed dead Tauri commands `auto_peq`, `auto_peq_above_lp` (frontend
// uses only `auto_peq_lma`). peq::auto_peq remains for the peq module's own
// tests; peq::auto_peq_above_lp was removed in b141.101.

#[tauri::command]
async fn joint_peq_pool(request: peq::assess::Request) -> Result<peq::assess::JointPool, String> {
    tauri::async_runtime::spawn_blocking(move || peq::assess::assess_pool(request,true))
        .await.map_err(|e| e.to_string())?
}

#[tauri::command]
async fn joint_fir(
    target: target::TargetCurve, peq: Vec<peq::PeqBand>, settings: fir::band::BandFirSettings,
    trims: Vec<fir::studio::Trim>, freq: Vec<f64>, zone_ms:f64
) -> Result<fir::studio::Inspection,String> {
    tauri::async_runtime::spawn_blocking(move || fir::studio::inspect(&target,&peq,&settings,&trims,&freq,zone_ms))
        .await.map_err(|e|e.to_string())?
}

#[tauri::command]
async fn assess_peq(request: peq::assess::Request) -> Result<peq::assess::Assessment, String> {
    tauri::async_runtime::spawn_blocking(move || peq::assess::assess(request))
        .await.map_err(|e| e.to_string())?
}

#[tauri::command]
async fn auto_peq_lma(
    freq: Vec<f64>,
    measurement_mag: Vec<f64>,
    target_mag: Option<Vec<f64>>,
    config: PeqConfig,
    hp_freq: f64,
    lp_freq: f64,
    exclusion_zones: Option<Vec<ExclusionZone>>,
    smooth_fit: Option<bool>,
) -> Result<PeqResult, String> {
    // The smoothing below indexes both arrays before peq's own length check.
    check_lengths("auto_peq_lma", &[("freq", freq.len()), ("measurement_mag", measurement_mag.len())])?;
    let zones = exclusion_zones.unwrap_or_default();
    let smooth_fit = smooth_fit.unwrap_or(false);
    info!(
        "auto_peq_lma: {} points, hp={}, lp={}, range={:?}, exclusions={}, smooth_fit={}",
        freq.len(), hp_freq, lp_freq, config.freq_range, zones.len(), smooth_fit
    );
    // b141.87: «Без отражений» — fit the smoothed measurement, not the
    // reflection ripple of a long-window export.
    let measurement_mag = if smooth_fit {
        dsp::reflection_free_smoothing(&freq, &measurement_mag)
    } else {
        measurement_mag
    };
    peq::auto_peq_lma(
        &measurement_mag,
        target_mag.as_deref(),
        &freq,
        &config,
        hp_freq,
        lp_freq,
        &zones,
    )
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn compute_peq_complex(
    freq: Vec<f64>,
    bands: Vec<PeqBand>,
    sample_rate: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let sr = sample_rate.unwrap_or(48000.0);
    info!("compute_peq_complex: {} points, {} bands, sr={}", freq.len(), bands.len(), sr);
    Ok(fir::band::peq_response_as_exported(&freq, &bands, sr))
}

// ---------------------------------------------------------------------------
// Cross-section: the level-free filter section of the corrected curve
// ---------------------------------------------------------------------------

/// Compute the filter section of the corrected curve: HP/LP, tilt and shelves
/// through `target::evaluate` plus, at ≥ 88.2 kHz, the ultrasonic low-pass.
/// Returns (magnitude dB, phase °, norm_db = its peak if above 0 dB, else 0).
/// No measurement, PEQ or makeup here: the caller composes
/// measurement + PEQ + this section.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn compute_cross_section(
    freq: Vec<f64>,
    high_pass: Option<target::FilterConfig>,
    low_pass: Option<target::FilterConfig>,
    low_shelf: Option<target::ShelfConfig>,
    high_shelf: Option<target::ShelfConfig>,
    tilt_db_per_octave: Option<f64>,
    tilt_ref_freq: Option<f64>,
    sample_rate: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let n = freq.len();
    if n == 0 {
        return Err("cross_section: empty freq".into());
    }

    // b141.48 (audit 2026-10-01 H5): the section is the level-free target —
    // HP/LP, tilt and shelves through the very `target::evaluate` the FIR
    // target uses — plus (at ≥ 88.2 kHz) the zero-phase ultrasonic low-pass.
    // It used to be HP/LP only, so «Corrected» missed +2.3 dB at 100 Hz on a
    // −1 dB/oct tilt and +3.3 dB under a +4 dB low shelf that the WAV has.
    let section = target::TargetCurve {
        reference_level_db: 0.0,
        tilt_db_per_octave: tilt_db_per_octave.unwrap_or(0.0),
        tilt_ref_freq: tilt_ref_freq.unwrap_or(1000.0),
        high_pass: high_pass.clone(),
        low_pass: low_pass.clone(),
        low_shelf,
        high_shelf,
    };
    let target::TargetResponse { magnitude: mut filt_mag, phase: filt_phase } =
        target::evaluate(&section, &freq);
    if let Some(corner) = sample_rate.and_then(fir::ultrasonic::ultrasonic_lp_for) {
        for (m, &f) in filt_mag.iter_mut().zip(&freq) {
            *m += 20.0 * fir::ultrasonic::ultrasonic_lp_gain(f, corner).max(1e-30).log10();
        }
    }

    // Return filter-only response (no makeup).
    // Makeup was a preview artifact — FIR export recomputes correction from scratch.
    // Showing meas + PEQ + filt (without makeup) gives honest preview of what filters do.

    // Normalization estimate: peak of filter correction
    let norm_db = filt_mag.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let norm_db = if norm_db.is_finite() && norm_db > 0.0 { norm_db } else { 0.0 };

    info!("compute_cross_section: {} points, hp={}, lp={}, norm_db={:.1}",
        n, high_pass.is_some(), low_pass.is_some(), norm_db);

    Ok((filt_mag, filt_phase, norm_db))
}

// ---------------------------------------------------------------------------
// Auto Align: FIR commands
// ---------------------------------------------------------------------------

// b141.2: removed dead Tauri commands `generate_fir`, `generate_hybrid_fir`,
// `recommend_fir_taps` — the frontend never invoked them. b141.101 (audit
// 2026-10-23 2.18): `generate_model_fir` / `generate_model_fir_iir` too — the
// frontend has gone through `generate_band_fir` since b141.70. The underlying
// fir::generate_fir / generate_hybrid_fir live on under cfg(test) as the
// golden-snapshot baseline. b141.69: compute_peq_response (no caller since
// the frozen-PEQ bake went in b141.46) and fir::recommend_taps removed.

/// b141.70: the whole band → FIR request in Rust (`fir::band`) — the same
/// function the release-readiness and golden tests drive.
#[tauri::command]
async fn generate_band_fir(
    target: target::TargetCurve,
    peq: Vec<peq::PeqBand>,
    settings: fir::band::BandFirSettings,
    omit_impulse: Option<bool>,
    phase_trims: Option<Vec<fir::studio::Trim>>,
    inspect_at: Option<Vec<f64>>,
) -> Result<fir::band::BandFirResult, String> {
    info!("generate_band_fir: taps={}, sr={}, peq={}", settings.taps, settings.sample_rate, peq.len());
    let ts = phase_trims.unwrap_or_default();
    let omit = omit_impulse == Some(true);
    let mut r = fir::band::generate_band_fir(&target, &peq, &settings, omit && ts.is_empty() && inspect_at.is_none())
        .map_err(|e| e.to_string())?;
    fir::studio::apply(&mut r, &ts)?;
    if let Some(freq) = inspect_at {
        if freq.len() > 16384 || freq.iter().any(|f| !f.is_finite() || *f < 0.) || r.fir.impulse.is_empty() {
            return Err("Invalid phase preview grid".to_string());
        }
        let (mag, ph) = fir::studio::response(&r.fir.impulse, r.fir.wav_delay_samples, r.fir.sample_rate, &freq);
        r.fir.realized_mag = mag;
        r.fir.realized_phase = ph;
        r.freq = freq;
        r.dev_mag.clear();
        r.dev_phase.clear();
        r.fir.impulse.clear();
    }
    if omit { r.fir.impulse.clear(); }
    Ok(r)
}

/// b141.70: the Gaussian / subsonic minimum-phase terms of a target (degrees
/// on `freq`) — what the frontend adds to the analytic target phase.
#[tauri::command]
async fn compute_target_hilbert_phase(
    freq: Vec<f64>,
    high_pass: Option<target::FilterConfig>,
    low_pass: Option<target::FilterConfig>,
    tilt_db_per_octave: Option<f64>,
    tilt_ref_freq: Option<f64>,
    sample_rate: f64,
) -> Result<Vec<f64>, String> {
    // b141.101: the tilt's min-phase term on a min-phase main (audit 1.3).
    let tilt = tilt_db_per_octave.map(|t| (t, tilt_ref_freq.unwrap_or(1000.0)));
    fir::band::target_hilbert_phase(&freq, high_pass.as_ref(), low_pass.as_ref(), tilt, sample_rate)
}

/// b141.112: ring time of one crossover section at the export rate (b141.152: + first pre-ring lobe, b141.153: + its audibility).
#[tauri::command]
async fn compute_section_ring(
    config: target::FilterConfig,
    is_low_pass: bool,
    sample_rate: f64,
) -> Result<fir::section_ring::SectionRing, String> {
    fir::section_ring::section_ring(&config, is_low_pass, sample_rate)
}

/// b141.139: what each PEQ filter does to the decay of measurement × PEQ,
/// heard through the ear's filter at its frequency.
#[tauri::command]
async fn compute_peq_net_decay(
    freq: Vec<f64>,
    magnitude: Vec<f64>,
    phase: Vec<f64>,
    peq_bands: Vec<peq::PeqBand>,
    sample_rate: f64,
) -> Result<Vec<Option<peq::net_decay::NetDecay>>, String> {
    peq::net_decay::net_decay(&freq, &magnitude, &phase, &peq_bands, sample_rate)
}

#[tauri::command]
async fn export_fir_wav(impulse: Vec<f64>, sample_rate: f64, path: String) -> Result<String, String> {
    info!("export_fir_wav: {} samples, sr={}, path={}", impulse.len(), sample_rate, path);

    // Validate path to prevent path traversal attacks
    let p = validate_export_path(&path)?;

    fir::export_checked(&impulse, sample_rate, &p).map_err(|e| e.to_string())
}

#[cfg(test)]
mod ipc_guard_tests {
    use super::*;
    use tauri::async_runtime::block_on;

    /// Audit 2026-10-23 2.6: ragged arrays are an error, not a panic.
    #[test]
    fn ragged_arrays_are_an_error() {
        let f = vec![100.0, 200.0, 400.0];
        let short = vec![0.0, 0.0];
        assert!(block_on(get_smoothed(f.clone(), short.clone(), SmoothingConfig::default())).is_err());
        assert!(block_on(remove_measurement_delay(f.clone(), f.clone(), short.clone(), None)).is_err());
        assert!(block_on(remove_measurement_delay(f.clone(), short.clone(), f.clone(), None)).is_err());
        assert!(block_on(apply_manual_delay(f.clone(), short.clone(), 0.001)).is_err());
        assert!(block_on(compute_impulse(f.clone(), f.clone(), short.clone(), None)).is_err());
    }

    /// Audit 2026-10-23 2.11.
    #[test]
    fn standalone_target_rejects_bad_grid() {
        let t: target::TargetCurve = serde_json::from_str(r#"{"reference_level_db":0.0,
            "tilt_db_per_octave":0.0,"tilt_ref_freq":1000.0,"high_pass":null,"low_pass":null,
            "low_shelf":null,"high_shelf":null}"#).unwrap();
        for (n, lo, hi) in [(Some(512), Some(20.0), Some(0.0)), (Some(512), Some(0.0), Some(20000.0)),
                            (Some(512), Some(f64::NAN), None), (Some(1), None, None),
                            (Some(10_000_000), None, None)] {
            assert!(block_on(evaluate_target_standalone(t.clone(), n, lo, hi)).is_err(), "{n:?} {lo:?} {hi:?}");
        }
        let (freq, r) = block_on(evaluate_target_standalone(t, Some(512), Some(5.0), Some(40000.0))).unwrap();
        assert_eq!(freq.len(), 512);
        assert!(r.magnitude.iter().all(|v| v.is_finite()));
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    {
        use tracing_subscriber::prelude::*;
        let filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
        // b141.63: stdout as before + a plain-text copy in the log file.
        let file_layer = applog::open_log_file().map(|f| {
            tracing_subscriber::fmt::layer().with_ansi(false).with_writer(f)
        });
        tracing_subscriber::registry()
            .with(filter)
            .with(tracing_subscriber::fmt::layer())
            .with(file_layer)
            .init();
    }

    info!("PhaseForge Studio b174 starting...");
    info!("log file: {}", applog::log_path().map(|p| p.display().to_string()).unwrap_or_else(|| "—".into()));

    let builder = tauri::Builder::default();
    #[cfg(unix)]
    let builder = builder.manage(mcp::Bridge::default());
    builder
        .plugin(tauri_plugin_dialog::init())
        .manage(AppCloseState { allow_close: AtomicBool::new(false) })
        .setup(|app| {
            quit_guard::install(app.handle());
            #[cfg(unix)]
            mcp::start(app.handle().clone());
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let state: tauri::State<AppCloseState> = window.state();
                if !state.allow_close.load(Ordering::SeqCst) {
                    api.prevent_close();
                    let _ = window.emit("request-close-confirm", ());
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            #[cfg(unix)]
            mcp::local::mcp_info,
            #[cfg(unix)]
            mcp::local::mcp_export_dir,
            #[cfg(unix)]
            mcp::local::mcp_reply,
            #[cfg(unix)]
            mcp::local::mcp_pending,
            i18n::set_ui_language,
            applog::log_frontend,
            applog::reveal_log_file,
            import_measurement,
            get_smoothed,
            evaluate_target,
            evaluate_target_standalone,
            remove_measurement_delay,
            apply_manual_delay,
            compute_impulse,
            compute_sum_impulse,
            compute_minimum_phase,
            merge_measurements,
            preview_baffle_step,
            auto_peq_lma,
            assess_peq,
            joint_peq_pool,
            joint_fir,
            compute_peq_complex,
            compute_cross_section,
            generate_band_fir,
            compute_target_hilbert_phase,
            compute_section_ring,
            compute_peq_net_decay,
            export_fir_wav,
            project::save_project,
            project::load_project,
            project::create_project_folder,
            project_folders::ensure_project_folders,
            project_files::project_files,
            project_files::validate_room,
            project_files::project_measurement,
            project_files::project_text,
            project_files::project_image,
            project_folders::project_folder_status,
            project_folders::reveal_project_folder,
            project_folders::add_plan_file,
            project_folders::save_output_plan,
            measurement_assets::measurement_asset,
            measurement_assets::store_hqp_source,
            measurement_assets::inspect_sweep,
            project_folders::load_output_plan,
            project::copy_into_project_unique,
            project::check_path_exists,
            project::ensure_dir,
            project::copy_dir_contents,
            export::export_target_txt,
            rew::capture::rew_capture_check,
            rew::capture::rew_launch,
            rew::capture::rew_capture_start,
            rew::capture::rew_capture_commit,
            rew::capture::rew_capture_ready,
            rew::capture::rew_capture_finish,
            hqp::hqp_package,
            #[cfg(target_os = "macos")]
            player_link::hqp_agent,
            mac_registry::player_registry,
            fdtd::fdtd_simulate,
            hqp_template::hqp_template_load,
            hqp_template::hqp_template_store,
            hqp_template::hqp_template_forget,
            rew::rew_list,
            rew::rew_trace,
            recent::load_recent_projects,
            recent::startup_recent_project,
            recent::add_recent_project,
            recent::clear_recent_projects,
            close_window_now,
            snapshots::create_snapshot,
            snapshots::list_snapshots,
            snapshots::load_snapshot,
            snapshots::delete_snapshot,
            snapshots::rebuild_snapshot_index,
            analysis::analyze_measurement,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(all(test, target_os = "macos"))]
mod stdio_disk_test;
