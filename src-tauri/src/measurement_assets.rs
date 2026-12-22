// Project-local immutable originals and separate active pointers. Never execute
// or follow paths from XML, REW metadata or the project manifest.
use crate::project::{validate_write_target, write_atomic};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, String>;
const LIMIT: u64 = 256 * 1024 * 1024;
const XML_LIMIT: u64 = 8 * 1024 * 1024;
#[derive(Serialize, Deserialize, Debug)]
pub struct Asset {
    name: String,
    sha: String,
    rate: Option<u32>,
    sweep: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    xml: Option<String>,
}
fn dir(project: &str) -> Result<PathBuf> {
    let path = crate::project_folders::project_plan(project)?.join("hqplayer");
    validate_write_target(&path.to_string_lossy())?;
    if fs::symlink_metadata(&path).is_ok_and(|s| !s.is_dir()) {
        return Err("Invalid plan/hqplayer".into());
    }
    Ok(path)
}
fn read_file(p: &Path, limit: u64) -> Result<Vec<u8>> {
    let m = fs::symlink_metadata(p).map_err(|e| e.to_string())?;
    if !m.is_file() || m.len() == 0 || m.len() > limit {
        return Err("Проверьте тип и размер файла.".into());
    }
    fs::read(p).map_err(|e| e.to_string())
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
struct Stereo<'a> {
    rate: u32,
    format: u16,
    width: usize,
    samples: &'a [u8],
}
fn wav(bytes: &[u8]) -> Result<u32> {
    Ok(stereo(bytes)?.rate)
}
fn stereo(bytes: &[u8]) -> Result<Stereo<'_>> {
    let err = "Нужен стерео WAV PCM или Float с опорой, до 256 МБ.";
    if bytes.len() < 44 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(err.into());
    }
    let u16at = |n| u16::from_le_bytes([bytes[n], bytes[n + 1]]);
    let u32at = |n| u32::from_le_bytes(bytes[n..n + 4].try_into().unwrap());
    let end = u32at(4) as usize + 8;
    if end > bytes.len() {
        return Err(err.into());
    }
    let (mut start, mut format) = (0usize, 0u16);
    let (mut rate, mut size, mut block, mut at) = (0, 0, 0, 12usize);
    while at + 8 <= end {
        let n = u32at(at + 4) as usize;
        let data = at + 8;
        if data + n > end {
            return Err(err.into());
        }
        match &bytes[at..at + 4] {
            b"fmt " if n >= 16 && rate == 0 => {
                let mut tag = u16at(data);
                if tag == 65534
                    && n >= 40
                    && bytes[data + 26..data + 40]
                        == [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]
                {
                    tag = u16at(data + 24)
                }
                format = tag;
                rate = u32at(data + 4);
                block = u16at(data + 12) as usize;
                let bits = u16at(data + 14);
                if u16at(data + 2) != 2
                    || !(8000..=1536000).contains(&rate)
                    || !matches!((tag, bits), (1, 16 | 24 | 32) | (3, 32 | 64))
                    || block != 2 * usize::from(bits / 8)
                    || u32at(data + 8) != rate * block as u32
                {
                    return Err(err.into());
                }
            }
            b"data" if n > 0 && size == 0 => {
                size = n;
                start = data;
            }
            b"fmt " | b"data" => return Err(err.into()),
            _ => {}
        }
        at = data + n + (n & 1);
    }
    if rate == 0 || size == 0 || size % block != 0 {
        return Err(err.into());
    }
    Ok(Stereo {
        rate,
        format,
        width: block / 2,
        samples: &bytes[start..start + size],
    })
}

// REW acoustic timing: a swept main burst between two isolated reference
// bursts on the other channel. Conservative detection: no filename fallback.
fn detect(data: &[u8]) -> Result<Option<String>> {
    let w = stereo(data)?;
    let window = (w.rate / 100) as usize;
    let stride = w.width * 2;
    let sample = |b: &[u8]| -> f64 {
        match (w.format, w.width) {
            (1, 2) => i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.,
            (1, 3) => i32::from_le_bytes([0, b[0], b[1], b[2]]) as f64 / 2147483648.,
            (1, 4) => i32::from_le_bytes(b[..4].try_into().unwrap()) as f64 / 2147483648.,
            (3, 4) => f32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
            (3, 8) => f64::from_le_bytes(b[..8].try_into().unwrap()),
            _ => unreachable!(),
        }
    };
    let mut windows = Vec::new();
    let mut peak = [0.0_f64; 2];
    for buf in w.samples.chunks(stride * window) {
        let mut top = [0.0_f64; 2];
        for frame in buf.chunks_exact(stride) {
            for (j, s) in top.iter_mut().enumerate() {
                let v = sample(&frame[j * w.width..]).abs();
                if !v.is_finite() {
                    return Err("Некорректное значение в WAV".into());
                }
                *s = s.max(v)
            }
        }
        for j in 0..2 {
            peak[j] = peak[j].max(top[j])
        }
        windows.push(top)
    }
    if peak.iter().any(|&p| p < 1e-5) {
        return Ok(None);
    }
    let spans = |ch: usize| {
        let mut segments: Vec<(usize, usize)> = Vec::new();
        for (i, top) in windows.iter().enumerate() {
            if top[ch] < peak[ch] * 0.002 {
                continue;
            }
            if let Some(last) = segments.last_mut() {
                if i <= last.1 + 2 {
                    last.1 = i + 1;
                    continue;
                }
            }
            segments.push((i, i + 1))
        }
        segments
    };
    let left = spans(0);
    let right = spans(1);
    for (ch, main, reference) in [(0usize, &left, &right), (1, &right, &left)] {
        let ([(a, b)], [(p, q), (r, t)]) = (main.as_slice(), reference.as_slice()) else {
            continue;
        };
        if q > a || r < b || b - a < 12 || q - p < 2 || t - r < 2 || (q - p).abs_diff(t - r) > 2 {
            continue;
        }
        // Reject single tones, broadband noise and plain gated stereo music.
        let frames = &w.samples[a * window * stride..(b * window * stride).min(w.samples.len())];
        let mut crossings = [0usize; 3];
        let mut sign = 0;
        for (i, frame) in frames.chunks_exact(stride).enumerate() {
            let x = sample(&frame[ch * w.width..]);
            if x.abs() < peak[ch] * 0.005 {
                continue;
            }
            let now = if x > 0. { 1 } else { -1 };
            if sign != 0 && sign != now {
                crossings[i * 3 / (frames.len() / stride)] += 1
            }
            sign = now
        }
        let [first, middle, last] = crossings;
        if first >= 2 && middle > first * 2 && last > middle * 2 {
            return Ok(Some(if ch == 0 { "L" } else { "R" }.into()));
        }
    }
    Ok(None)
}

pub(crate) fn confirm_sweep(project: &str, input: &str, rate: u32, sha: &str) -> Result<()> {
    let file = load(project, "sweep")?.ok_or("Выберите WAV свипа.")?;
    if file.sha != sha || file.sweep.as_deref() != Some(input) || file.rate != Some(rate) {
        return Err("Изменились WAV, частота или вход. Повторите проверку.".into());
    }
    Ok(())
}
fn ext(kind: &str) -> Result<&'static str> {
    match kind {
        "source" => Ok("xml"),
        "sweep" => Ok("wav"),
        _ => Err("Unknown asset".into()),
    }
}
fn store(
    project: &str,
    kind: &str,
    name: String,
    data: &[u8],
    sweep: Option<String>,
) -> Result<Asset> {
    let extension = ext(kind)?;
    if name.is_empty()
        || name.len() > 512
        || name.contains(['/', '\\'])
        || name.chars().any(char::is_control)
        || !name.to_lowercase().ends_with(&format!(".{extension}"))
    {
        return Err("Проверьте имя файла".into());
    }
    let rate = if kind == "sweep" {
        if !matches!(sweep.as_deref(), Some("L" | "R")) {
            return Err("Подтвердите канал свипа".into());
        }
        Some(wav(data)?)
    } else {
        let xml = std::str::from_utf8(data).map_err(|e| e.to_string())?;
        if data.len() > XML_LIMIT as usize
            || !xml.contains("<hqplayer")
            || xml.contains("<!DOCTYPE")
            || xml.contains("<!ENTITY")
        {
            return Err("Проверьте XML HQPlayer".into());
        }
        None
    };
    let asset = Asset {
        name,
        sha: hash(data),
        rate,
        sweep,
        xml: None,
    };
    let folder = dir(project)?;
    fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    let path = folder.join(format!("{kind}-{}.{extension}", asset.sha));
    let meta = folder.join(format!("{kind}.json"));
    for p in [&path, &meta] {
        validate_write_target(&p.to_string_lossy())?;
    }
    if !path.exists() {
        write_atomic(&path, data).map_err(|e| e.to_string())?;
    }
    if read_file(&path, LIMIT)? != data {
        return Err("Копия повреждена. Исходник сохранён без изменений.".into());
    }
    write_atomic(
        &meta,
        &serde_json::to_vec(&asset).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(asset)
}
fn load(project: &str, kind: &str) -> Result<Option<Asset>> {
    let extension = ext(kind)?;
    let folder = dir(project)?;
    let meta = folder.join(format!("{kind}.json"));
    if fs::symlink_metadata(&meta).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound) {
        return Ok(None);
    }
    let mut a: Asset =
        serde_json::from_slice(&read_file(&meta, 4096)?).map_err(|e| e.to_string())?;
    let bad = "Повреждена копия в plan/hqplayer. Выберите исходный файл повторно.";
    if a.sha.len() != 64 || !a.sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(bad.into());
    }
    let data = read_file(
        &folder.join(format!("{kind}-{}.{extension}", a.sha)),
        if kind == "source" { XML_LIMIT } else { LIMIT },
    )?;
    if hash(&data) != a.sha {
        return Err(bad.into());
    }
    if kind == "source" {
        a.xml = Some(String::from_utf8(data).map_err(|_| bad)?);
    } else if a.rate != Some(wav(&data)?) || !matches!(a.sweep.as_deref(), Some("L" | "R")) {
        return Err(bad.into());
    }
    Ok(Some(a))
}
#[tauri::command]
pub async fn measurement_asset(project_path: String, kind: String) -> Result<Option<Asset>> {
    tauri::async_runtime::spawn_blocking(move || load(&project_path, &kind))
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
pub async fn store_hqp_source(project_path: String, name: String, xml: String) -> Result<Asset> {
    store(&project_path, "source", name, xml.as_bytes(), None)
}
#[tauri::command]
pub async fn inspect_sweep(
    path: String,
    project_path: Option<String>,
    sweep: Option<String>,
    expected: Option<String>,
) -> Result<Asset> {
    tauri::async_runtime::spawn_blocking(move || {
        let p = Path::new(&path);
        if !p.is_absolute() || !path.to_lowercase().ends_with(".wav") {
            return Err("Выберите WAV свипа".into());
        }
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let data = read_file(p, LIMIT)?;
        let sha = hash(&data);
        if let Some(project) = project_path {
            if expected.as_ref() != Some(&sha) {
                return Err("Файл свипа изменился".into());
            }
            detect(&data)?; // also rejects non-finite samples on manual confirmation
            return store(&project, "sweep", name, &data, sweep);
        }
        Ok(Asset {
            name,
            sha,
            rate: Some(wav(&data)?),
            sweep: detect(&data)?,
            xml: None,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}
// Only locally confirmed automatic HQPlayer capture reaches this path.
// Repeat the checks at arming time and again immediately before Play.
#[derive(Deserialize)]
pub struct CaptureProof {
    project: String,
    band: String,
    routing: crate::hqp::Routing,
    sha: String,
    confirmed: bool,
    #[serde(default)]
    pub(crate) remote_profile: Option<String>,
}
impl CaptureProof {
    pub(crate) fn validate(&self, config: &serde_json::Value, sum: bool) -> Result<()> {
        let bad = "Повторно сохраните и проверьте схему, полосу и WAV перед запуском.";
        if !self.confirmed || !self.project.ends_with(".pfproj") {
            return Err(bad.into());
        }
        let source = read_file(Path::new(&self.project), LIMIT)?;
        let project: crate::project::ProjectFile =
            serde_json::from_slice(&source).map_err(|_| bad)?;
        crate::project::validate_project(&project)?;
        let q = project.hqp.as_ref().ok_or(bad)?;
        let file = load(&self.project, "sweep")?.ok_or(bad)?;
        let profile = config["player"]["matrix"].as_str().ok_or(bad)?;
        if serde_json::to_value(q).map_err(|_| bad)?
            != serde_json::to_value(&self.routing).map_err(|_| bad)?
            || if let Some(remote)=&self.remote_profile {
                sum || profile!=remote || !q.remote_matches(&self.band,profile,file.sweep.as_deref().ok_or(bad)?)
            } else { !q.capture_matches(
                &self.band,
                sum,
                project.project_name.as_deref().ok_or(bad)?,
                profile,
                file.sweep.as_deref().ok_or(bad)?,
            ) }
            || file.sha != self.sha
            || file.rate != Some(project.export_sample_rate)
            || config["rate"].as_f64() != Some(project.export_sample_rate as f64)
        {
            return Err(bad.into());
        }
        let path = Path::new(config["wav"].as_str().ok_or(bad)?);
        if !path.is_absolute()
            || !path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
            || hash(&read_file(path, LIMIT)?) != self.sha
        {
            return Err(bad.into());
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sweep_content_and_mirror() {
        let mut wav=b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0\x80\xbb\0\0\0\xee\x02\0\x04\0\x10\0data\0\0\0\0".to_vec();
        for n in 0..96000 {
            let t = n as f64 / 48000.;
            let a = if (0.4..1.6).contains(&t) {
                ((10. * (5. * (t - 0.4)).exp()).sin() * 30000.) as i16
            } else {
                0
            };
            let b = if (0.1..0.3).contains(&t) || (1.7..1.9).contains(&t) {
                ((7000. * t).sin() * 10000.) as i16
            } else {
                0
            };
            wav.extend_from_slice(&a.to_le_bytes());
            wav.extend_from_slice(&b.to_le_bytes());
        }
        let n = wav.len() as u32;
        wav[4..8].copy_from_slice(&(n - 8).to_le_bytes());
        wav[40..44].copy_from_slice(&(n - 44).to_le_bytes());
        assert_eq!(detect(&wav).unwrap().as_deref(), Some("L"));
        for frame in wav[44..].chunks_exact_mut(4) {
            frame.rotate_left(2)
        }
        assert_eq!(detect(&wav).unwrap().as_deref(), Some("R"));
        for frame in wav[44..].chunks_exact_mut(4) {
            frame.copy_within(..2, 2)
        }
        assert!(detect(&wav).unwrap().is_none());
        wav[44..].fill(0);
        assert!(detect(&wav).unwrap().is_none());
    }
    #[test]
    #[ignore = "Read a supplied WAV without opening the project"]
    fn inspect_fixture() {
        let file = std::env::var("STUDIO_SWEEP_FIXTURE").unwrap();
        let mut data = fs::read(file).unwrap();
        let width = stereo(&data).unwrap().width;
        let at = stereo(&data).unwrap().samples.as_ptr() as usize - data.as_ptr() as usize;
        let size = stereo(&data).unwrap().samples.len();
        assert_eq!(detect(&data).unwrap().as_deref(), Some("R"));
        for pair in data[at..at + size].chunks_exact_mut(width * 2) {
            pair.rotate_left(width);
        }
        assert_eq!(detect(&data).unwrap().as_deref(), Some("L"));
    }
    #[test]
    fn roundtrip_and_tamper() {
        let base = std::env::temp_dir().join(format!(
            "pf-assets-{}",
            chrono::Utc::now().timestamp_micros()
        ));
        fs::create_dir(&base).unwrap();
        let project = base.join("a.pfproj");
        fs::write(&project, "{}").unwrap();
        let p = project.to_str().unwrap();
        assert!(load(p, "source").unwrap().is_none());
        let s = store(p, "source", "my.xml".into(), b"<hqplayer/>", None).unwrap();
        assert_eq!(
            load(p, "source").unwrap().unwrap().xml.unwrap(),
            "<hqplayer/>"
        );
        let raw = dir(p).unwrap().join(format!("source-{}.xml", s.sha));
        fs::write(&raw, b"changed").unwrap();
        assert!(load(p, "source").is_err());
        assert!(store(p, "source", "x.xml".into(), b"<hqplayer/>", None).is_err());
        let mut bytes=b"RIFF\x28\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0\x80\xbb\0\0\0\xee\x02\0\x04\0\x10\0data\x04\0\0\0\0\0\0\0".to_vec();
        assert_eq!(wav(&bytes).unwrap(), 48000);
        store(p, "sweep", "a.wav".into(), &bytes, Some("R".into())).unwrap();
        assert_eq!(
            load(p, "sweep").unwrap().unwrap().sweep.as_deref(),
            Some("R")
        );
        bytes[22] = 1;
        assert!(wav(&bytes).is_err());
        assert!(wav(&bytes[..40]).is_err());
        fs::remove_dir_all(base).unwrap();
    }
}
