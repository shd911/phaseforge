use serde::{Deserialize, Serialize};
use tracing::info;

use crate::analysis::AnalysisResult;
use crate::dsp::merge::MergeConfig;
use crate::io::Measurement;
use crate::peq::PeqBand;
use crate::target::TargetCurve;

// ---------------------------------------------------------------------------
// Project file data model (v1 + v2)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectFile {
    // Unfinished wizard only. Not part of the validated HQPlayer signal path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setup_draft: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room: Option<crate::fdtd::Room>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hqp: Option<crate::hqp::Routing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<crate::geometry::Geometry>,
    pub version: u32,
    /// b141.10 convention marker: `Some(true)` means the alignment delays in
    /// this file use "positive = plays later" (HQPlayer parity). Absent means a
    /// legacy file that the frontend migrates on load.
    ///
    /// b141.18 (audit): the frontend wrote this flag but `ProjectFile` had no
    /// field for it, so serde dropped it on every save. The migration then fired
    /// on every load and the delays flip-flopped between two states, never
    /// converging. Round-trip pinned by `delay_convention_flag_survives_round_trip`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay_positive_is_late: Option<bool>,
    pub app_name: String,

    /// v2: project name (used for file naming)
    #[serde(default)]
    pub project_name: Option<String>,

    pub bands: Vec<BandData>,
    pub active_band_id: String,
    pub show_phase: bool,
    pub show_mag: bool,
    pub show_target: bool,
    pub next_band_num: u32,

    // Export settings
    #[serde(default = "default_sample_rate")]
    pub export_sample_rate: u32,
    #[serde(default = "default_taps")]
    pub export_taps: u32,
    #[serde(default = "default_window")]
    pub export_window: String,

    // UI state
    #[serde(default = "default_tab")]
    pub active_tab: String,

    // PEQ/FIR settings (saved by frontend, passed through for round-trip)
    #[serde(default)]
    pub export_hybrid_phase: Option<bool>,
    #[serde(default)]
    pub nested_crossovers: Option<bool>,
    #[serde(default)]
    pub nested_crossovers_mode: Option<String>,
    #[serde(default)]
    pub peq_tolerance: Option<f64>,
    #[serde(default)]
    pub peq_max_bands: Option<u32>,
    #[serde(default)]
    pub peq_gain_regularization: Option<f64>,
    #[serde(default)]
    pub peq_floor: Option<u32>,
    #[serde(default)]
    pub peq_smooth_fit: Option<bool>,
    #[serde(default)]
    pub peq_boost_floor: Option<f64>,
    #[serde(default)]
    pub peq_range_mode: Option<String>,
    #[serde(default)]
    pub peq_direct_low: Option<f64>,
    #[serde(default)]
    pub peq_direct_high: Option<f64>,
    #[serde(default)]
    pub fir_iterations: Option<u32>,
    #[serde(default)]
    pub fir_freq_weighting: Option<bool>,
    #[serde(default)]
    pub fir_narrowband_limit: Option<bool>,
    #[serde(default)]
    pub fir_nb_smoothing_oct: Option<f64>,
    #[serde(default)]
    pub fir_nb_max_excess_db: Option<f64>,
    #[serde(default)]
    pub fir_max_boost_db: Option<f64>,
    #[serde(default)]
    pub fir_noise_floor_db: Option<f64>,
    /// b141.153: peak SPL at the listener for the pre-ring audibility.
    #[serde(default)]
    pub prering_peak_spl_db: Option<f64>,

    // Snapshot metadata: present only inside snapshots/<id>.pfproj copies.
    // Lets rebuild_snapshot_index reconstruct the index from orphan files.
    // skip_serializing_if keeps the live <name>.pfproj free of these fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_app_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_ts: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandData {
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub bem: Option<crate::project_inputs::Bem>,
    pub id: String,
    pub name: String,
    pub measurement: Option<Measurement>,
    /// v2: relative filename of measurement in project folder (measurement data loaded from file)
    #[serde(default)]
    pub measurement_file: Option<String>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub rew: Vec<crate::rew::Trace>,
    pub settings: Option<SettingsData>,
    pub target: TargetCurve,
    pub target_enabled: bool,
    #[serde(default)]
    pub inverted: bool,
    #[serde(default)]
    pub linked_to_next: bool,
    #[serde(default)]
    pub peq_bands: Vec<PeqBand>,
    #[serde(default)]
    pub exclusion_zones: Vec<serde_json::Value>,
    #[serde(default)]
    pub color: Option<String>,
    #[serde(default)]
    pub alignment_delay: Option<f64>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub phase_trims: Vec<crate::fir::studio::Trim>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peq_optimized_target: Option<PeqOptimizedTargetData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeqOptimizedTargetData {
    pub high_pass: Option<crate::target::FilterConfig>,
    pub low_pass: Option<crate::target::FilterConfig>,
    #[serde(default)]
    pub exclusion_zones: Vec<serde_json::Value>,
    /// b141.22 (audit): export sample rate the PEQ was fitted at. Absent in
    /// projects written before b141.22 — `peqStale` reads that as "unknown"
    /// rather than stale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<f64>,
    /// b141.67: tilt + shelves at fit time (opaque to Rust; read by `peqStale`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shaping: Option<serde_json::Value>,
    /// b141.126: the target's level at fit time, absent for a hybrid fit, which
    /// does not depend on it (read by `peqStale`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_level_db: Option<f64>,
    /// b141.103: fingerprint of the measurement the PEQ was fitted to
    /// (opaque to Rust; read by `peqStale`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement_key: Option<String>,
    // Fit provenance is optional so a legacy snapshot remains unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<PeqFitSettings>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeqFitSettings {
    pub measurement_name: Option<String>,
    pub hybrid: bool,
    pub smooth: bool,
    pub range: Option<[f64; 2]>,
    pub floor: f64,
    pub boost_floor: f64,
    pub max_filters: usize,
    pub tolerance: f64,
    pub regularization: f64,
    pub taps: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettingsData {
    pub smoothing: String,
    pub delay_seconds: Option<f64>,
    pub distance_meters: Option<f64>,
    #[serde(default)]
    pub delay_removed: bool,
    pub original_phase: Option<Vec<f64>>,
    pub floor_bounce: Option<FloorBounceData>,
    pub merge_source: Option<MergeSourceData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<AnalysisResult>,
    #[serde(default)]
    pub analysis_dismissed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FloorBounceData {
    pub enabled: bool,
    pub speaker_height: f64,
    pub mic_height: f64,
    pub distance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeSourceData {
    pub nf_path: String,
    pub ff_path: String,
    pub config: MergeConfig,
}

// ---------------------------------------------------------------------------
// Defaults for serde
// ---------------------------------------------------------------------------

fn default_sample_rate() -> u32 { 48000 }
fn default_taps() -> u32 { 65536 }
fn default_window() -> String { "Blackman".to_string() }
fn default_tab() -> String { "measurements".to_string() }

// ---------------------------------------------------------------------------
// IPC commands
// ---------------------------------------------------------------------------

const MAX_VERSION: u32 = 11;

/// b141.6 (audit): shared guard for every command that WRITES to a path
/// received from the webview. The commands accept arbitrary absolute paths
/// (the user picks project folders via the OS dialog, including external
/// volumes), so we cannot whitelist a root — instead reject the classic
/// code-execution write primitives a compromised webview would aim for:
/// path traversal, null bytes, hidden files/dirs (~/.zshrc, ~/.ssh, ...)
/// and macOS launch-persistence directories.
fn check_write_components(p: &std::path::Path) -> Result<(), String> {
    const BLOCKED_DIRS: &[&str] = &[
        "launchagents", "launchdaemons", "startupitems", "startup",
        "system32", "syswow64", "windows", "cron", "crontab",
        "systemd", "autostart", "application scripts",
    ];
    for component in p.components() {
        match component {
            std::path::Component::ParentDir => {
                return Err("path traversal detected: '..' not allowed".into());
            }
            std::path::Component::Prefix(pref) => {
                if matches!(pref.kind(), std::path::Prefix::UNC(..) | std::path::Prefix::VerbatimUNC(..) | std::path::Prefix::DeviceNS(..)) {
                    return Err("invalid path: network/device prefixes are not allowed".into());
                }
            }
            std::path::Component::Normal(name) => {
                let s = name.to_string_lossy();
                if s.starts_with('.') {
                    return Err(format!(
                        "invalid path: writing into hidden files/directories is not allowed ({s})"
                    ));
                }
                if s.contains(':') {
                    return Err("invalid path: ':' is not allowed in path components".into());
                }
                let lower = s.to_lowercase();
                if BLOCKED_DIRS.contains(&lower.as_str()) {
                    return Err(format!("invalid path: writing into {lower} is not allowed"));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub(crate) fn validate_write_target(path: &str) -> Result<(), String> {
    if path.is_empty() || path.contains('\0') {
        return Err("invalid path: empty or contains null bytes".into());
    }
    if path.starts_with("\\\\") {
        return Err("invalid path: UNC paths are not allowed".into());
    }
    let p = std::path::Path::new(path);
    check_write_components(p)?;
    if std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err("invalid path: target is a symlink".into());
    }
    let mut anc = p.parent();
    while let Some(a) = anc {
        if a.as_os_str().is_empty() {
            break;
        }
        if std::fs::symlink_metadata(a).is_ok() {
            let canon = std::fs::canonicalize(a)
                .map_err(|e| format!("invalid path: cannot resolve ancestor {}: {e}", a.display()))?;
            check_write_components(&canon)?;
            break;
        }
        anc = a.parent();
    }
    Ok(())
}

fn validate_routing(project:&ProjectFile)->Result<(),String>{
    if let Some(room)=&project.room {
        if !(8..=11).contains(&project.version){return Err("Room simulation requires Studio v8".into())}
        room.validate_project(project.version,&project.bands.iter().map(|b|b.id.as_str()).collect::<Vec<_>>())?;
    }
    if let Some(q)=&project.hqp {
        if !(7..=11).contains(&project.version){return Err("HQPlayer routing requires Studio v7".into())}
        q.validate(&project.bands.iter().map(|b|b.id.as_str()).collect::<Vec<_>>())?;
    }
    Ok(())
}

#[tauri::command]
pub async fn save_project(path: String, project: ProjectFile) -> Result<(), String> {
    info!("save_project: {}", path);
    validate_write_target(&path)?;
    validate_routing(&project)?;
    crate::geometry::validate(&project)?;
    crate::project_inputs::validate(&project)?;
    for band in &project.bands { crate::rew::validate_band(band,project.version)?; }
    let json = serde_json::to_string_pretty(&project)
        .map_err(|e| format!("Serialization error: {e}"))?;
    write_atomic(std::path::Path::new(&path), json.as_bytes())
        .map_err(|e| format!("Write error: {e}"))?;
    info!("save_project: wrote {} bytes", json.len());
    Ok(())
}

/// Atomic file write: tmp in the same directory + fsync + rename, so a crash,
/// kill or ENOSPC mid-write never leaves a truncated `.pfproj` in place of
/// the previous good one (2026-09-05 audit).
///
/// b141.102 (audit 2026-10-23 2.4): the temporary name is unique per call
/// (pid + process-wide counter, created with `create_new`). A fixed
/// `<name>.tmp` let two concurrent saves to one path truncate / rename each
/// other's temp file — a false «write error» on one of them.
pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".into());
    let pid = std::process::id();
    let (tmp, mut f) = loop {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_file_name(format!("{file_name}.{pid}-{seq}.tmp"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => break (tmp, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let written = f.write_all(bytes).and_then(|_| f.sync_all());
    drop(f);
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Reject a project whose numeric payload would panic downstream DSP
/// (hand-edited or foreign `.pfproj`): FFT sizes must be powers of two,
/// measurement arrays must be equal-length and finite. Called by
/// `load_project` and `load_snapshot` (2026-09-05 audit).
fn validate_filter_config(band_name: &str, f: &crate::target::FilterConfig) -> Result<(), String> {
    let ordered = !matches!(f.filter_type, crate::target::FilterType::Gaussian);
    if ordered && !(1..=8).contains(&f.order) {
        return Err(format!("band '{band_name}': filter order {} is out of range (1..8)", f.order));
    }
    if !(f.freq_hz.is_finite() && (1.0..=200_000.0).contains(&f.freq_hz)) {
        return Err(format!("band '{band_name}': crossover freq {} Hz is out of range (1..200000)", f.freq_hz));
    }
    if let Some(q) = f.q {
        if !(q.is_finite() && (0.01..=100.0).contains(&q)) {
            return Err(format!("band '{band_name}': filter Q {q} is out of range (0.01..100)"));
        }
    }
    if let Some(m) = f.shape {
        if !(m.is_finite() && (0.05..=100.0).contains(&m)) {
            return Err(format!("band '{band_name}': Gaussian shape {m} is out of range (0.05..100)"));
        }
    }
    for n in &f.nested {
        validate_filter_config(band_name, n)?;
    }
    Ok(())
}

pub(crate) fn validate_project(project: &ProjectFile) -> Result<(), String> {
    if project.version > MAX_VERSION {
        return Err(format!(
            "Project version {} is newer than supported (max {}). Update PhaseForge.",
            project.version, MAX_VERSION
        ));
    }
    validate_routing(project)?;
    crate::geometry::validate(project)?;
    crate::project_inputs::validate(project)?;
    let taps = project.export_taps;
    if !crate::fir::taps_valid(taps as usize) {
        return Err(format!(
            "export_taps={taps} is invalid: must be a power of two between 32 and {}",
            crate::fir::MAX_TAPS
        ));
    }
    let sr = project.export_sample_rate;
    if !(8_000..=768_000).contains(&sr) {
        return Err(format!("export_sample_rate={sr} is out of range (8000..768000)"));
    }
    // b141.101 (audit 2026-10-23 2.2): a noise floor above the boost limit
    // is not a pair the FIR can honour (it used to panic in f64::clamp).
    for (name, v) in [("fir_max_boost_db", project.fir_max_boost_db), ("fir_noise_floor_db", project.fir_noise_floor_db)] {
        if let Some(v) = v {
            if !v.is_finite() { return Err(format!("{name}={v} is not a finite number")); }
        }
    }
    if let (Some(boost), Some(floor)) = (project.fir_max_boost_db, project.fir_noise_floor_db) {
        if floor > boost {
            return Err(format!("fir_noise_floor_db={floor} is above fir_max_boost_db={boost}"));
        }
    }
    for band in &project.bands {
        // b141.101 (audit 2026-10-23 2.17): PEQ bands are hand-editable in
        // the .pfproj — gain_db 1e300 on a min-phase band gave 32768 NaN
        // samples without an error. The bounds are generous (far outside
        // what the UI produces); they reject garbage, not unusual settings.
        for (i, p) in band.peq_bands.iter().enumerate() {
            let ok = p.freq_hz.is_finite() && p.gain_db.is_finite() && p.q.is_finite()
                && (1.0..=200_000.0).contains(&p.freq_hz)
                && p.gain_db.abs() <= 100.0
                && (0.01..=100.0).contains(&p.q);
            if !ok {
                return Err(format!(
                    "band '{}': PEQ #{} is out of range (freq {} Hz, gain {} dB, Q {}; \
                     expected 1..200000 Hz, |gain| <= 100 dB, Q 0.01..100)",
                    band.name, i + 1, p.freq_hz, p.gain_db, p.q
                ));
            }
        }
        // b141.46 (audit 2026-10-01 L2): order 0 silently fell through to
        // Bessel-8 (and to "no filter" for the others). The UI offers 1..=8.
        for f in [&band.target.high_pass, &band.target.low_pass].into_iter().flatten() {
            validate_filter_config(&band.name, f)?;
        }
        crate::fir::studio::validate(&band.phase_trims)?;
        if let Some(d) = band.alignment_delay {
            if !(d.is_finite() && d.abs() <= 10.0) {
                return Err(format!("band '{}': alignment_delay {} s is out of range (-10..10)", band.name, d));
            }
        }
        if !(band.target.reference_level_db.is_finite()
            && band.target.tilt_db_per_octave.is_finite()
            && band.target.tilt_ref_freq.is_finite()
            && band.target.tilt_ref_freq > 0.0)
        {
            return Err(format!("band '{}': target level/tilt contains invalid numbers", band.name));
        }
        for (kind, shelf) in [("low_shelf", &band.target.low_shelf), ("high_shelf", &band.target.high_shelf)] {
            if let Some(s) = shelf {
                let ok = s.freq_hz.is_finite() && s.gain_db.is_finite() && s.q.is_finite()
                    && (1.0..=200_000.0).contains(&s.freq_hz)
                    && s.gain_db.abs() <= 100.0
                    && (0.01..=100.0).contains(&s.q);
                if !ok {
                    return Err(format!(
                        "band '{}': {} is out of range (freq {} Hz, gain {} dB, Q {})",
                        band.name, kind, s.freq_hz, s.gain_db, s.q
                    ));
                }
            }
        }
        crate::rew::validate_band(band,project.version)?;
        if let Some(m) = &band.measurement {
            let n = m.freq.len();
            if n < 2 {
                return Err(format!("band '{}': measurement has fewer than 2 points", band.name));
            }
            if m.magnitude.len() != n {
                return Err(format!(
                    "band '{}': measurement freq/magnitude length mismatch ({} vs {})",
                    band.name, n, m.magnitude.len()
                ));
            }
            if let Some(ph) = &m.phase {
                if ph.len() != n {
                    return Err(format!(
                        "band '{}': measurement freq/phase length mismatch ({} vs {})",
                        band.name, n, ph.len()
                    ));
                }
            }
            let finite = m.freq.iter().chain(m.magnitude.iter())
                .chain(m.phase.iter().flatten())
                .all(|v| v.is_finite());
            if !finite {
                return Err(format!("band '{}': measurement contains NaN/Inf", band.name));
            }
            if m.freq.windows(2).any(|w| w[1] <= w[0]) {
                return Err(format!("band '{}': measurement freq is not strictly ascending", band.name));
            }
        }
    }
    Ok(())
}

#[tauri::command]
pub async fn load_project(path: String) -> Result<ProjectFile, String> {
    info!("load_project: {}", path);
    let json = std::fs::read_to_string(&path)
        .map_err(|e| format!("Read error: {e}"))?;
    let project: ProjectFile = serde_json::from_str(&json)
        .map_err(|e| format!("Parse error: {e}"))?;
    validate_project(&project)?;
    info!("load_project: {} bands loaded", project.bands.len());
    Ok(project)
}

// ---------------------------------------------------------------------------
// v2: Project folder management
// ---------------------------------------------------------------------------

/// Create a project folder: `parent_dir/project_name/`
#[tauri::command]
pub async fn create_project_folder(parent_dir: String, project_name: String) -> Result<String, String> {
    let trimmed = project_name.trim();
    if trimmed.is_empty() || trimmed.contains(['/', '\\', ':', '\0']) || trimmed.contains("..") || trimmed.starts_with('.') {
        return Err("invalid project name: cannot be empty or contain path separators, '..', or leading '.'".into());
    }
    let mut comps = std::path::Path::new(trimmed).components();
    let Some(std::path::Component::Normal(only)) = comps.next() else {
        return Err("invalid project name".into());
    };
    if comps.next().is_some() || only.to_string_lossy() != trimmed {
        return Err("invalid project name".into());
    }
    let safe_name = trimmed.to_string();

    let folder = std::path::PathBuf::from(&parent_dir).join(&safe_name);
    validate_write_target(&folder.to_string_lossy())?;
    // Atomically reserve the project name. Never reuse a pre-existing directory.
    std::fs::create_dir(&folder).map_err(|e| format!("Cannot create folder {}: {e}", folder.display()))?;
    crate::project_folders::ensure(&folder)?;
    let path = folder.to_string_lossy().to_string();
    info!("create_project_folder: {}", path);
    Ok(path)
}

/// Resolve canonical paths for source and destination, then return true when
/// they point at the same on-disk file. Used to short-circuit copies that
/// would otherwise truncate the source (std::fs::copy opens dest first with
/// O_TRUNC, which empties the file before reading source). The destination
/// is allowed to not exist yet — in that case we canonicalise its parent
/// directory and join the file name back.
fn paths_resolve_to_same_file(source: &std::path::Path, dest: &std::path::Path) -> bool {
    let Ok(src_canon) = std::fs::canonicalize(source) else {
        return false;
    };
    let dst_canon_opt = if dest.exists() {
        std::fs::canonicalize(dest).ok()
    } else {
        dest.parent()
            .and_then(|p| std::fs::canonicalize(p).ok())
            .and_then(|cp| dest.file_name().map(|f| cp.join(f)))
    };
    matches!(dst_canon_opt, Some(d) if d == src_canon)
}

/// b141.103 (audit 2026-10-23 3.12): copy a measurement into `dest_dir`
/// under a name no other file there holds. A plain copy overwrote
/// `inbox/<name>` — `/L/wfr.txt` and `/R/wfr.txt` both landed on
/// `inbox/wfr.txt` and band 1 silently reopened with band 2's measurement.
/// A taken name gets `_2`, `_3`, … before the extension; a file that is the
/// source itself or has identical bytes is reused (copying the same source
/// again yields the same file). Returns the file name chosen.
#[tauri::command]
pub async fn copy_into_project_unique(source_path: String, dest_dir: String) -> Result<String, String> {
    copy_unique(&source_path, std::path::Path::new(&dest_dir), &[".txt",".frd",".csv"])
}

pub(crate) fn copy_unique(source_path: &str, dir: &std::path::Path, extensions: &[&str]) -> Result<String, String> {
    if source_path.starts_with("\\\\") || source_path.contains('\0') {
        return Err("invalid source path".into());
    }
    let source = std::path::Path::new(&source_path);
    let src_meta = std::fs::symlink_metadata(source)
        .map_err(|e| format!("invalid source file {source_path}: {e}"))?;
    if src_meta.file_type().is_symlink() || !src_meta.is_file() {
        return Err(format!("invalid source file (must be a regular file): {source_path}"));
    }
    let base = source
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && *n != ".." && !n.starts_with('.'))
        .ok_or_else(|| format!("invalid source file name: {source_path}"))?;
    let (stem, ext) = match base.rfind('.') {
        Some(i) if i > 0 => (&base[..i], &base[i..]),
        _ => (base, ""),
    };
    if !extensions.contains(&ext.to_ascii_lowercase().as_str()) {
        return Err(format!("unsupported file extension '{ext}' in {base}"));
    }
    for k in 1..=9999u32 {
        let name = if k == 1 { base.to_string() } else { format!("{stem}_{k}{ext}") };
        let dest = dir.join(&name);
        let dest_str = dest.to_string_lossy().to_string();
        validate_write_target(&dest_str)?;
        if !dest.exists() {
            info!("copy_into_project_unique: {} -> {}", source_path, dest_str);
            copy_new_file(source, &dest)?;
            return Ok(name);
        }
        if paths_resolve_to_same_file(source, &dest) || files_identical(source, &dest) {
            return Ok(name);
        }
    }
    Err(format!("no free file name for {base} in {}", dir.display()))
}

fn files_identical(a: &std::path::Path, b: &std::path::Path) -> bool {
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(ma), Ok(mb)) if ma.len() == mb.len() => {}
        _ => return false,
    }
    matches!((std::fs::read(a), std::fs::read(b)), (Ok(x), Ok(y)) if x == y)
}

/// Check if a path exists on disk.
#[tauri::command]
pub fn check_path_exists(path: String) -> Result<bool, String> {
    Ok(std::path::Path::new(&path).exists())
}

/// Ensure a directory exists (create if missing). For backward-compat with old projects.
#[tauri::command]
pub fn ensure_dir(path: String) -> Result<(), String> {
    validate_write_target(&path)?;
    std::fs::create_dir_all(&path).map_err(|e| format!("{e}"))?;
    Ok(())
}

fn copy_new_file(src: &std::path::Path, dst: &std::path::Path) -> Result<(),String> {
    let mut input=std::fs::File::open(src).map_err(|e| e.to_string())?;
    let mut output=std::fs::OpenOptions::new().create_new(true).write(true).open(dst)
        .map_err(|e|format!("{}: {e}", dst.display()))?;
    if let Err(e)=std::io::copy(&mut input,&mut output) {
        drop(output);
        let _=std::fs::remove_file(dst);
        return Err(format!("{}: {e}",dst.display()));
    }
    Ok(())
}

/// Save As uses only managed data folders. Never follow links or copy into a descendant.
#[tauri::command]
pub async fn copy_dir_contents(source_dir: String, dest_dir: String) -> Result<u32, String> {
    use std::{fs, path::Path};
    validate_write_target(&dest_dir)?;
    let src=Path::new(&source_dir);
    let dst=Path::new(&dest_dir);
    match fs::symlink_metadata(src) {
        Err(e) if e.kind()==std::io::ErrorKind::NotFound=>return Ok(0),
        Err(e)=>return Err(e.to_string()),
        Ok(m) if !m.is_dir()=>return Err(format!("Not a regular folder: {}",src.display())),
        _=>{}
    }
    fs::create_dir_all(dst).map_err(|e|e.to_string())?;
    let from=fs::canonicalize(src).map_err(|e|e.to_string())?;
    let to=fs::canonicalize(dst).map_err(|e|e.to_string())?;
    if from!=to && (to.starts_with(&from)||from.starts_with(&to)) {
        return Err("Project folders cannot overlap".into())
    }
    let mut count=0;
    let mut work=vec![(src.to_owned(),dst.to_owned())];
    while let Some((a,b))=work.pop(){
        for entry in fs::read_dir(&a).map_err(|e|e.to_string())? {
            let entry=entry.map_err(|e|e.to_string())?;
            let kind=entry.file_type().map_err(|e|e.to_string())?;
            if kind.is_symlink() || entry.file_name().to_string_lossy().starts_with('.') {continue}
            let dest=b.join(entry.file_name());
            validate_write_target(&dest.to_string_lossy())?;
            if kind.is_dir(){
                if from!=to {fs::create_dir(&dest).map_err(|e|format!("{}: {e}",dest.display()))?;}
                work.push((entry.path(),dest));
            }else if kind.is_file(){
                if from!=to {copy_new_file(&entry.path(),&dest)?;}
                count+=1;
            }
        }
    }
    Ok(count)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// b141.6 (audit): the write guard must block the classic persistence /
    /// code-execution write primitives while keeping normal project paths
    /// (including external volumes) working.
    #[test]
    fn write_guard_blocks_dangerous_targets() {
        for bad in [
            "/Users/x/.zshrc",
            "/Users/x/.ssh/authorized_keys",
            "/Users/x/Library/LaunchAgents/evil.plist",
            "/Library/LaunchDaemons/evil.plist",
            "/Users/x/Projects/../../.zshrc",
            "/Users/x/Proj/inbox/m.txt\0.wav",
        ] {
            assert!(validate_write_target(bad).is_err(), "must reject: {bad}");
        }
        for good in [
            "/Users/x/Music/MyProj/MyProj.pfproj",
            "/Volumes/Ext/Speakers/proj/export/fir-48000-65536.wav",
            "/Users/x/Documents/Проект... финал/inbox/meas.txt",
        ] {
            assert!(validate_write_target(good).is_ok(), "must accept: {good}");
        }
    }

    #[test]
    fn hidden_names_do_not_get_past_the_guard() {
        let src = make_scratch_dir("guard-src");
        let dst = make_scratch_dir("guard-dst");
        std::fs::write(src.join(".zshrc"), "x").unwrap();
        std::fs::write(src.join("a.txt"), "x").unwrap();
        let n = tauri::async_runtime::block_on(copy_dir_contents(
            src.to_string_lossy().into(), dst.to_string_lossy().into())).unwrap();
        assert_eq!(n, 1);
        assert!(dst.join("a.txt").exists() && !dst.join(".zshrc").exists());
        let bad = dst.join(".hidden").to_string_lossy().to_string();
        assert!(tauri::async_runtime::block_on(create_project_folder(bad, "p".into())).is_err());
        let _ = std::fs::remove_dir_all(&src);
        let _ = std::fs::remove_dir_all(&dst);
    }

    static TEST_DIR_COUNTER: AtomicU32 = AtomicU32::new(0);

    /// Allocate a unique scratch dir under the OS temp root. Caller is
    /// responsible for `remove_dir_all` cleanup.
    fn make_scratch_dir(label: &str) -> std::path::PathBuf {
        let n = TEST_DIR_COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("phaseforge-{label}-{pid}-{n}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Audit 2026-10-23 2.4: concurrent atomic writes to ONE path all
    /// succeed (a shared fixed `.tmp` failed 40/40), the result is one whole
    /// payload and no temporary file is left behind.
    #[test]
    fn concurrent_atomic_writes_to_one_path_all_succeed() {
        let dir = make_scratch_dir("atomic-race");
        let path = dir.join("proj.pfproj");
        let handles: Vec<_> = (0..8).map(|t| {
            let path = path.clone();
            std::thread::spawn(move || {
                let payload = format!("{t}:").repeat(20_000);
                (0..20).map(|_| write_atomic(&path, payload.as_bytes()).is_ok()).all(|ok| ok)
            })
        }).collect();
        for h in handles {
            assert!(h.join().unwrap(), "a concurrent save reported a write error");
        }
        let body = std::fs::read_to_string(&path).unwrap();
        let first = body.split(':').next().unwrap().to_string();
        assert_eq!(body, format!("{first}:").repeat(20_000), "torn file");
        let leftovers: Vec<_> = std::fs::read_dir(&dir).unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temporary files left: {leftovers:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn copy_into_project_unique_keeps_same_named_sources_apart() {
        let dir = make_scratch_dir("unique-copy");
        let (l, r, inbox) = (dir.join("L"), dir.join("R"), dir.join("inbox"));
        for d in [&l, &r, &inbox] { std::fs::create_dir_all(d).unwrap(); }
        std::fs::write(l.join("wfr.txt"), "left").unwrap();
        std::fs::write(r.join("wfr.txt"), "right").unwrap();
        let run = |src: &std::path::Path| tauri::async_runtime::block_on(copy_into_project_unique(
            src.to_string_lossy().to_string(), inbox.to_string_lossy().to_string(),
        )).unwrap();
        assert_eq!(run(&l.join("wfr.txt")), "wfr.txt");
        assert_eq!(run(&r.join("wfr.txt")), "wfr_2.txt");
        // The same source again → the same file, no third copy.
        assert_eq!(run(&l.join("wfr.txt")), "wfr.txt");
        assert_eq!(run(&r.join("wfr.txt")), "wfr_2.txt");
        // A file already inside inbox/ → itself.
        assert_eq!(run(&inbox.join("wfr_2.txt")), "wfr_2.txt");
        assert_eq!(std::fs::read_to_string(inbox.join("wfr.txt")).unwrap(), "left");
        assert_eq!(std::fs::read_to_string(inbox.join("wfr_2.txt")).unwrap(), "right");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn copy_dir_contents_handles_self_copy() {
        // When source_dir == dest_dir each top-level file would otherwise
        // truncate itself. The guard keeps file content intact.
        let dir = make_scratch_dir("dir-self-copy");
        let f1 = dir.join("a.txt");
        let f2 = dir.join("b.txt");
        {
            let mut a = std::fs::File::create(&f1).unwrap();
            writeln!(a, "alpha").unwrap();
            let mut b = std::fs::File::create(&f2).unwrap();
            writeln!(b, "beta beta beta").unwrap();
        }
        let s1 = std::fs::metadata(&f1).unwrap().len();
        let s2 = std::fs::metadata(&f2).unwrap().len();

        let same = dir.to_string_lossy().to_string();
        let result = tauri::async_runtime::block_on(copy_dir_contents(same.clone(), same.clone()));
        assert!(result.is_ok(), "dir self-copy must not fail: {:?}", result.err());

        assert_eq!(std::fs::metadata(&f1).unwrap().len(), s1, "a.txt zeroed");
        assert_eq!(std::fs::metadata(&f2).unwrap().len(), s2, "b.txt zeroed");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// b141.18 (audit, CRITICAL): the delay-convention marker written by the
    /// frontend had no field in `ProjectFile`, so `save_project` serialised it
    /// away. `restoreState` then saw an unmarked file, re-ran
    /// `migrateDelayConvention`, and the alignment delays flipped on every
    /// open — `[788, 60, 40, 0, 0] µs` became `[0, 728, 748, 788, 788]` and
    /// back again, without ever converging.
    /// A hand-edited `.pfproj` with a non-power-of-two tap count or a
    /// ragged measurement must be rejected at load, not panic inside the
    /// FFT later (2026-09-05 audit).
    #[test]
    fn validate_project_rejects_bad_taps_and_ragged_measurement() {
        let base = |extra: &str| format!(r#"{{
            "version": 2, "app_name": "PhaseForge", "bands": [{}],
            "active_band_id": "b1", "show_phase": true, "show_mag": true,
            "show_target": true, "next_band_num": 2, "export_taps": 1000
        }}"#, extra);
        let project: ProjectFile = serde_json::from_str(&base("")).expect("parse");
        let err = validate_project(&project).unwrap_err();
        assert!(err.contains("export_taps"), "{err}");

        let band = r#"{"id":"b1","name":"W","measurement":{"name":"m","source_path":null,
            "sample_rate":null,"freq":[20.0,30.0,40.0],"magnitude":[80.0,81.0],"phase":null,
            "metadata":{"date":null,"mic":null,"notes":null,"smoothing":null}},
            "settings":null,"target":{"reference_level_db":80.0,"tilt_db_per_octave":0.0,"tilt_ref_freq":1000.0,"high_pass":null,"low_pass":null,"low_shelf":null,"high_shelf":null},"target_enabled":true}"#;
        let src = base(band).replace("\"export_taps\": 1000", "\"export_taps\": 65536");
        let project: ProjectFile = serde_json::from_str(&src).expect("parse band");
        let err = validate_project(&project).unwrap_err();
        assert!(err.contains("length mismatch"), "{err}");
    }

    /// b141.46 (audit 2026-10-01 L2): filter order 0 must be rejected.
    #[test]
    fn validate_project_rejects_filter_order_zero() {
        let band = r#"{"id":"b1","name":"W","measurement":null,"settings":null,
            "target":{"reference_level_db":80.0,"tilt_db_per_octave":0.0,"tilt_ref_freq":1000.0,
            "high_pass":{"filter_type":"Bessel","order":0,"freq_hz":80.0,"shape":null},
            "low_pass":null,"low_shelf":null,"high_shelf":null},"target_enabled":true}"#;
        let src = format!(r#"{{"version": 2, "app_name": "PhaseForge", "bands": [{band}],
            "active_band_id": "b1", "show_phase": true, "show_mag": true,
            "show_target": true, "next_band_num": 2, "export_taps": 65536}}"#);
        let project: ProjectFile = serde_json::from_str(&src).expect("parse");
        let err = validate_project(&project).unwrap_err();
        assert!(err.contains("order"), "{err}");
        let ok: ProjectFile = serde_json::from_str(&src.replace("\"order\":0", "\"order\":4")).unwrap();
        assert!(validate_project(&ok).is_ok());
    }

    /// b141.101 (audit 2026-10-23 2.2, 2.17): garbage PEQ and an inverted
    /// floor/boost pair are rejected instead of reaching the DSP.
    #[test]
    fn validate_project_rejects_bad_peq_and_floor_above_boost() {
        let band = |peq: &str| format!(r#"{{"id":"b1","name":"W","measurement":null,"settings":null,
            "target":{{"reference_level_db":80.0,"tilt_db_per_octave":0.0,"tilt_ref_freq":1000.0,
            "high_pass":null,"low_pass":null,"low_shelf":null,"high_shelf":null}},
            "target_enabled":true,"peq_bands":[{peq}]}}"#);
        let proj = |band: String, extra: &str| format!(r#"{{"version": 2, "app_name": "PhaseForge",
            "bands": [{band}], "active_band_id": "b1", "show_phase": true, "show_mag": true,
            "show_target": true, "next_band_num": 2, "export_taps": 65536{extra}}}"#);
        let ok = r#"{"freq_hz":100.0,"gain_db":-3.0,"q":2.0}"#;
        let p: ProjectFile = serde_json::from_str(&proj(band(ok), "")).unwrap();
        assert!(validate_project(&p).is_ok());
        for bad in [r#"{"freq_hz":100.0,"gain_db":1e300,"q":2.0}"#,
                    r#"{"freq_hz":0.0,"gain_db":3.0,"q":2.0}"#,
                    r#"{"freq_hz":100.0,"gain_db":3.0,"q":0.0}"#] {
            let p: ProjectFile = serde_json::from_str(&proj(band(bad), "")).unwrap();
            let err = validate_project(&p).unwrap_err();
            assert!(err.contains("PEQ #1"), "{err}");
        }
        let extra = r#", "fir_max_boost_db": 6.0, "fir_noise_floor_db": 10.0"#;
        let p: ProjectFile = serde_json::from_str(&proj(band(ok), extra)).unwrap();
        assert!(validate_project(&p).unwrap_err().contains("fir_noise_floor_db"));

        // Target shelves are validated against garbage too (b142 audit).
        let bad_shelf = proj(band(ok), "").replace(
            "\"low_shelf\":null",
            r#"\"low_shelf\":{\"freq_hz\":0.0,\"gain_db\":3.0,\"q\":0.71}"#.replace("\\\"", "\"").as_str(),
        );
        let p: ProjectFile = serde_json::from_str(&bad_shelf).unwrap();
        assert!(validate_project(&p).unwrap_err().contains("low_shelf"));
    }

    #[test]
    fn passive_setup_draft_round_trip() {
        let mut project: ProjectFile = serde_json::from_value(serde_json::json!({
            "version": 2, "app_name":"PhaseForge", "bands": [],
            "active_band_id": "__sum__", "show_phase":true, "show_mag":true,
            "show_target":true, "next_band_num": 1
        })).unwrap();
        assert!(serde_json::to_value(&project).unwrap().get("setup_draft").is_none());
        let draft = serde_json::json!({"routing":{"outputs":8,"rows":[{"left":"5","right":"6"}]},"rate":176400});
        project.setup_draft = Some(draft.clone());
        let loaded: ProjectFile = serde_json::from_slice(&serde_json::to_vec(&project).unwrap()).unwrap();
        assert_eq!(loaded.setup_draft, Some(draft));
        assert!(loaded.hqp.is_none());
    }

    #[test]
    fn delay_convention_flag_survives_round_trip() {
        let src = r#"{
            "version": 2,
            "delay_positive_is_late": true,
            "app_name": "PhaseForge",
            "bands": [],
            "active_band_id": "b1",
            "show_phase": true,
            "show_mag": true,
            "show_target": true,
            "next_band_num": 2
        }"#;
        let project: ProjectFile = serde_json::from_str(src).expect("parse");
        assert_eq!(project.delay_positive_is_late, Some(true));

        let out = serde_json::to_string(&project).expect("serialise");
        assert!(out.contains("\"delay_positive_is_late\":true"),
            "flag must survive save — otherwise the migration re-fires on every load: {out}");

        // A legacy file (no marker) must still read as "needs migration".
        let legacy = src.replace("\"delay_positive_is_late\": true,", "");
        let legacy: ProjectFile = serde_json::from_str(&legacy).expect("parse legacy");
        assert_eq!(legacy.delay_positive_is_late, None);
        // ...and must not gain the key when written back untouched.
        let out = serde_json::to_string(&legacy).expect("serialise legacy");
        assert!(!out.contains("delay_positive_is_late"));
    }
}
