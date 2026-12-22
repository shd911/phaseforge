//! Files are resolved from the Studio-owned project, never a caller-provided path.
//! Only allowlisted project folders, single-link regular files and immutable reads.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
const MAX: usize = 4096;
fn safe_file(p: &Path, root: &Path) -> Result<File, String> {
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let f = opts.open(p).map_err(|_| "Project file unavailable")?;
    let meta = f.metadata().map_err(|_| "File unavailable")?;
    let canonical = p.canonicalize().map_err(|_| "Project file unavailable")?;
    if !meta.is_file() || !canonical.starts_with(root) || canonical != p {
        return Err("Invalid project file".into());
    }
    #[cfg(unix)]
    {
        let cur = fs::symlink_metadata(p).map_err(|_| "File changed")?;
        if meta.nlink() != 1 || cur.dev() != meta.dev() || cur.ino() != meta.ino() {
            return Err("File changed or linked".into());
        }
    }
    Ok(f)
}
fn visit(
    root: &Path,
    dir: &Path,
    files: &mut Vec<(String, PathBuf)>,
    depth: usize,
    budget: &mut usize,
) -> Result<(), String> {
    if depth > 10 || dir.canonicalize().ok().as_deref() != Some(dir) || !dir.starts_with(root) {
        return Err("Invalid project folder".into());
    }
    for entry in fs::read_dir(dir).map_err(|_| "Project folder unavailable")? {
        *budget = budget.checked_sub(1).ok_or("Project tree exceeds limit")?;
        let e = entry.map_err(|_| "Project file unavailable")?;
        let typ = e.file_type().map_err(|_| "Project file unavailable")?;
        if e.file_name().to_string_lossy().starts_with('.') || typ.is_symlink() {
            continue;
        }
        let path = e.path();
        if typ.is_dir() {
            visit(root, &path, files, depth + 1, budget)?;
            continue;
        }
        let ext = path
            .extension()
            .and_then(|v| v.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !typ.is_file()
            || !matches!(
                ext.as_str(),
                "wav"
                    | "mdat"
                    | "frd"
                    | "txt"
                    | "csv"
                    | "xml"
                    | "json"
                    | "step"
                    | "stp"
                    | "stl"
                    | "obj"
                    | "png"
                    | "jpg"
                    | "jpeg"
                    | "pdf"
                    | "sofa"
                    | "zip"
                    | "dat"
                    | "dxf"
            )
        {
            continue;
        }
        if let Some(rel) = path.strip_prefix(root).ok().and_then(Path::to_str) {
            if !rel.chars().any(char::is_control) && rel.len() <= 1024 {
                files.push((rel.to_owned(), path))
            }
        }
    }
    Ok(())
}
fn inspect(
    project: &str,
    id: Option<&str>,
    expected: Option<&str>,
    offset: u64,
    length: usize,
) -> Result<Value, String> {
    let root = super::project_folders::root(project)?
        .canonicalize()
        .map_err(|_| "Project unavailable")?;
    let mut files = Vec::new();
    let mut budget = MAX;
    for name in super::project_folders::names()
        .iter()
        .copied()
        .chain(["HQPlayer", "measurements"])
    {
        let dir = root.join(name);
        if fs::symlink_metadata(&dir).is_ok_and(|x| x.is_dir()) {
            visit(&root, &dir, &mut files, 1, &mut budget)?
        }
    }
    files.sort();
    let mut rows = vec![];
    let mut unavailable=vec![];
    for (rel, path) in files {
        let key = format!("{:x}", Sha256::digest(format!("{}\0{}", project, rel)));
        if id.is_some_and(|s| s != key) {
            continue;
        }
        let Ok(mut file) = safe_file(&path, &root) else {
            if id.is_some(){return Err("File unavailable or unsafe".into())}
            unavailable.push(json!({"relative":rel,"reason":"not readable as a single regular file"}));
            continue;
        };
        let meta = file.metadata().map_err(|_| "Metadata unavailable")?;
        let size = meta.len();
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64);
        let mut row = json!({"file_id":key,"relative":rel,"bytes":size,"modified_ms":mtime,"folder":rel.split('/').next()});
        if id.is_none() {
            rows.push(row);
            continue;
        }
        if length > 49152
            || offset > size
            || size > 1024 * 1024 * 1024
            || length > 0 && expected.is_none()
        {
            return Err("Invalid range, digest or file exceeds 1 GiB".into());
        }
        let mut hasher = Sha256::new();
        let mut part = vec![];
        let mut buf = [0u8; 65536];
        let mut pos = 0;
        while pos < size {
            let n = file.read(&mut buf).map_err(|_| "File read failed")?;
            if n == 0 {
                return Err("File shortened".into());
            }
            hasher.update(&buf[..n]);
            let from = offset.saturating_sub(pos).min(n as u64) as usize;
            let to = (offset + length as u64).saturating_sub(pos).min(n as u64) as usize;
            part.extend_from_slice(&buf[from..to]);
            pos += n as u64;
        }
        let sha = format!("{:x}", hasher.finalize());
        if expected.is_some_and(|s| s != sha) {
            return Err("File hash changed".into());
        }
        row["sha256"] = json!(sha);
        if length > 0 {
            row["base64"] = json!(STANDARD.encode(&part));
            row["next_offset"] = json!(offset + part.len() as u64);
        }
        if rel.to_ascii_lowercase().ends_with(".wav") {
            file.rewind().map_err(|_| "WAV seek")?;
            let mut header = [0u8; 12];
            if file.read_exact(&mut header).is_ok()
                && &header[..4] == b"RIFF"
                && &header[8..] == b"WAVE"
            {
                let mut fmt = None;
                let mut bytes = None;
                for _ in 0..128 {
                    let mut chunk = [0; 8];
                    if file.read_exact(&mut chunk).is_err() {
                        break;
                    }
                    let n = u32::from_le_bytes(chunk[4..].try_into().unwrap()) as u64;
                    let end = file.stream_position().map_err(|_| "WAV position")? + n;
                    if end > size {
                        break;
                    }
                    if &chunk[..4] == b"fmt " && n >= 16 {
                        let mut h = [0; 16];
                        file.read_exact(&mut h).map_err(|_| "WAV format")?;
                        fmt = Some((
                            u16::from_le_bytes([h[2], h[3]]),
                            u32::from_le_bytes(h[4..8].try_into().unwrap()),
                            u16::from_le_bytes([h[12], h[13]]),
                            u16::from_le_bytes([h[0], h[1]]),
                            u16::from_le_bytes([h[14], h[15]]),
                        ));
                    }
                    if &chunk[..4] == b"data" {
                        bytes = Some(n)
                    }
                    file.seek(SeekFrom::Start(end + n % 2))
                        .map_err(|_| "WAV seek")?;
                    if let (Some((channels, hz, align, encoding, bits)), Some(len)) = (fmt, bytes) {
                        if align > 0 && hz > 0 && channels > 0 && len % align as u64 == 0 {
                            row["wav"] = json!({"rate_hz":hz,"channels":channels,"encoding":encoding,"bits":bits,"duration_ms":1000.*len as f64/align as f64/hz as f64,"frames":len/align as u64});
                        }
                        break;
                    }
                }
            }
        }
        let after = file.metadata().map_err(|_| "Metadata unavailable")?;
        if pos != size || after.len() != size || after.modified().ok() != meta.modified().ok() {
            return Err("File changed".into());
        }
        return Ok(row);
    }
    if id.is_some() {
        Err("Unknown file ID".into())
    } else {
        Ok(json!({"files":rows,"unavailable":unavailable}))
    }
}
#[tauri::command]
pub fn project_image(project_path:String,file_id:String,sha:String)->Result<String,String>{
    let row=inspect(&project_path,Some(&file_id),Some(&sha),0,0)?;
    let rel=row["relative"].as_str().ok_or("Invalid file")?;
    if !rel.starts_with("plan/")||![".jpeg",".jpg",".png"].iter().any(|ext|rel.to_lowercase().ends_with(ext)){
        return Err("Choose a JPEG or PNG from plan/".into())
    }
    let root=super::project_folders::root(&project_path)?.canonicalize().map_err(|_|"Invalid folder")?;
    let mut data=Vec::new();
    const LIMIT:usize=20*1024*1024;
    safe_file(&root.join(rel),&root)?.take((LIMIT+1) as u64).read_to_end(&mut data).map_err(|_|"Photo read failed")?;
    if data.is_empty()||data.len()>LIMIT||format!("{:x}",Sha256::digest(&data))!=sha{
        return Err("Photo changed or too large".into())
    }
    Ok(STANDARD.encode(data))
}
#[tauri::command]
pub fn project_text(project_path: String, file_id: String, sha: String) -> Result<String, String> {
    let row = inspect(&project_path, Some(&file_id), Some(&sha), 0, 0)?;
    let rel = row["relative"].as_str().ok_or("Invalid path")?;
    if !(rel.starts_with("BEM/") && rel.to_lowercase().ends_with(".csv")
        || (rel.starts_with("plan/") || rel.starts_with("inbox/"))
            && rel.to_lowercase().ends_with(".xml"))
    {
        return Err("Select BEM CSV or HQPlayer XML".into());
    }
    let root = super::project_folders::root(&project_path)?
        .canonicalize()
        .map_err(|_| "Invalid folder")?;
    let mut data = Vec::new();
    safe_file(&root.join(rel), &root)?
        .take(16777217)
        .read_to_end(&mut data)
        .map_err(|_| "CSV read")?;
    if data.len() > 16777216 || format!("{:x}", Sha256::digest(&data)) != sha {
        return Err("CSV changed".into());
    }
    String::from_utf8(data).map_err(|_| "Expected UTF-8".into())
}
#[derive(serde::Deserialize)]
pub struct Input {
    file_id: String,
    sha256: String,
}
fn trace(project: &str, input: &Input) -> Result<crate::io::Measurement, String> {
    let entry = inspect(project, Some(&input.file_id), Some(&input.sha256), 0, 0)?;
    let rel = entry["relative"].as_str().ok_or("Missing file")?;
    if !rel.starts_with("inbox/") {
        return Err("Select a file in inbox".into());
    }
    let root = super::project_folders::root(project)?
        .canonicalize()
        .map_err(|_| "Project unavailable")?;
    let p = root.join(rel);
    let mut data = Vec::new();
    safe_file(&p, &root)?
        .take(16777217)
        .read_to_end(&mut data)
        .map_err(|_| "File read failed")?;
    if data.len() > 16777216 || format!("{:x}", Sha256::digest(&data)) != input.sha256 {
        return Err("File changed".into());
    }
    let text = crate::io::parser::decode_text(&data);
    let mut m = match p
        .extension()
        .and_then(|x| x.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "txt" | "csv" => crate::io::parse_rew_txt(&text),
        "frd" => crate::io::parse_frd(&text),
        _ => return Err("Select TXT, CSV or FRD".into()),
    }
    .map_err(|e| e.to_string())?;
    m.name = p.file_stem().unwrap().to_string_lossy().into_owned();
    m.source_path = None;
    Ok(m)
}
#[tauri::command]
pub fn project_measurement(
    project_path: String,
    first: Input,
    second: Option<Input>,
    config: Option<crate::dsp::merge::MergeConfig>,
) -> Result<Value, String> {
    let a = trace(&project_path, &first)?;
    if let Some(ff) = second {
        let b = trace(&project_path, &ff)?;
        let m = crate::dsp::merge::merge_nf_ff(&a, &b, &config.ok_or("Merge settings")?)
            .map_err(|e| e.to_string())?;
        return serde_json::to_value(m).map_err(|e| e.to_string());
    }
    Ok(json!({"measurement":a}))
}
#[tauri::command]
pub fn validate_room(room: crate::fdtd::Room, ids: Vec<String>) -> Result<(), String> {
    room.validate_project(11, &ids.iter().map(String::as_str).collect::<Vec<_>>())
}
#[tauri::command]
pub async fn project_files(
    project_path: String,
    file_id: Option<String>,
    sha: Option<String>,
    offset: u64,
    length: usize,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        inspect(
            &project_path,
            file_id.as_deref(),
            sha.as_deref(),
            offset,
            length,
        )
    })
    .await
    .map_err(|_| "Project read interrupted")?
}
#[cfg(all(test, unix))]
mod tests {
    use super::*;
    #[test]
    fn bound_file_read() {
        let root = std::env::temp_dir().join(format!(
            "pf-read-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let pf = root.join("test.pfproj");
        let p = pf.to_str().unwrap();
        fs::write(&pf, b"{}").unwrap();
        fs::create_dir(root.join("inbox")).unwrap();
        let f = root.join("inbox/a.mdat");
        fs::write(&f, b"abcd").unwrap();
        std::os::unix::fs::symlink(&pf, root.join("inbox/b.txt")).unwrap();
        fs::hard_link(&pf, root.join("inbox/c.txt")).unwrap();
        let list = inspect(p, None, None, 0, 0).unwrap();
        assert_eq!(list["files"].as_array().unwrap().len(), 1);
        assert!(list["unavailable"].as_array().unwrap().iter().any(|r| r["relative"]=="inbox/c.txt"));
        let id = list["files"][0]["file_id"].as_str();
        let detail = inspect(p, id, None, 0, 0).unwrap();
        let sha = detail["sha256"].as_str();
        assert_eq!(inspect(p, id, sha, 1, 2).unwrap()["base64"], "YmM=");
        fs::write(&f, b"ABCD").unwrap();
        assert!(inspect(p, id, sha, 1, 2).is_err());
        assert!(inspect(p, Some("../test.pfproj"), None, 0, 0).is_err());
        fs::create_dir(root.join("plan")).unwrap();
        fs::write(root.join("plan/face.jpg"),b"image").unwrap();
        let id=format!("{:x}",Sha256::digest(format!("{}\0plan/face.jpg",p)));
        let sha=format!("{:x}",Sha256::digest(b"image"));
        assert_eq!(project_image(p.into(),id.clone(),sha.clone()).unwrap(),"aW1hZ2U=");
        fs::write(root.join("plan/face.jpg"),b"other").unwrap();
        assert!(project_image(p.into(),id,sha).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
