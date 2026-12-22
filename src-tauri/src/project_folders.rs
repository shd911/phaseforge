// Local project storage. No MCP, external player, or audio device access.
use crate::project::validate_write_target;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

pub(crate) fn names() -> &'static [&'static str] {
    #[derive(serde::Deserialize)]
    struct Spec<'a> {
        dir: &'a str,
    }
    static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let entries: Vec<Spec<'static>> =
            serde_json::from_str(include_str!("../../src/lib/project-folders.json"))
                .expect("bundled project folders");
        entries.into_iter().map(|spec| spec.dir).collect()
    })
}

pub(crate) fn root(path: &str) -> Result<&Path, String> {
    let p = Path::new(path);
    if !p.is_absolute()
        || !p
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pfproj"))
        || !fs::symlink_metadata(p).is_ok_and(|m| m.is_file())
    {
        return Err("Open a saved .pfproj file first".into());
    }
    p.parent().ok_or_else(|| "Missing project directory".into())
}

fn subfolder(dir: &Path, name: &str) -> Result<PathBuf, String> {
    if !names().contains(&name) {
        return Err("Unknown project folder".into());
    }
    let path = dir.join(name);
    match fs::symlink_metadata(&path) {
        Ok(m) if !m.is_dir() => return Err(format!("{} is not a regular folder", path.display())),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.to_string()),
        _ => {}
    }
    Ok(path)
}

pub(crate) fn ensure(dir: &Path) -> Result<(), String> {
    for name in names() {
        let path = subfolder(dir, name)?;
        validate_write_target(&path.to_string_lossy())?;
        if !path.exists() {
            fs::create_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    Ok(())
}

#[tauri::command]
pub fn ensure_project_folders(project_path: String) -> Result<(), String> {
    ensure(root(&project_path)?)
}

#[tauri::command]
pub fn project_folder_status(
    project_path: String,
) -> Result<std::collections::BTreeMap<String, Option<usize>>, String> {
    let dir = root(&project_path)?;
    let mut stats = std::collections::BTreeMap::new();
    for name in names() {
        let path = subfolder(dir, name)?;
        let count = if path.is_dir() {
            let mut n = 0;
            for item in fs::read_dir(path).map_err(|e| e.to_string())? {
                let entry = item.map_err(|e| e.to_string())?;
                if !entry.file_name().to_string_lossy().starts_with('.')
                    && !entry.file_type().map_err(|e| e.to_string())?.is_symlink()
                {
                    n += 1;
                }
            }
            Some(n)
        } else {
            None
        };
        stats.insert(name.to_string(), count);
    }
    Ok(stats)
}

#[tauri::command]
pub fn reveal_project_folder(project_path: String, folder: String) -> Result<(), String> {
    let dir = root(&project_path)?;
    let path = if folder.is_empty() {
        dir.to_owned()
    } else {
        subfolder(dir, &folder)?
    };
    if !path.is_dir() {
        return Err("Folder missing".into());
    }
    #[cfg(target_os = "macos")]
    let opener = "/usr/bin/open";
    #[cfg(target_os = "windows")]
    let opener = "explorer.exe";
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let opener = "xdg-open";
    let mut cmd = std::process::Command::new(opener);
    cmd.arg(path);
    if cfg!(target_os = "windows") {
        return cmd.spawn().map(|_| ()).map_err(|e| e.to_string());
    }
    if cmd.status().map_err(|e| e.to_string())?.success() {
        Ok(())
    } else {
        Err("Cannot open folder".into())
    }
}

#[tauri::command]
pub async fn add_plan_file(project_path: String, source_path: String) -> Result<String, String> {
    let dest = subfolder(root(&project_path)?, "plan")?;
    validate_write_target(&dest.to_string_lossy())?;
    if !dest.exists() {
        fs::create_dir(&dest).map_err(|e| e.to_string())?;
    }
    crate::project::copy_unique(
        &source_path,
        &dest,
        &[
            ".step", ".stp", ".dxf", ".dwg", ".ifc", ".stl", ".obj", ".pdf", ".png", ".jpg",
            ".jpeg", ".heic", ".webp", ".tif", ".tiff", ".csv", ".json", ".md", ".txt", ".xlsx",
            ".ods", ".svg",
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{copy_dir_contents, create_project_folder};
    use tauri::async_runtime::block_on;
    #[test]
    fn local_project_tree_keeps_originals_and_nested_files() {
        let root = std::env::temp_dir().join(format!(
            "pf-tree-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_micros()
        ));
        fs::create_dir(&root).unwrap();
        let s = |p: &Path| p.to_str().unwrap().to_owned();
        let make = |name: &str| block_on(create_project_folder(s(&root), name.into()));
        let a = PathBuf::from(make("Акустика").unwrap());
        assert!(make("Акустика").is_err());
        let path = a.join("Акустика.pfproj");
        fs::write(&path, "{}").unwrap();
        for f in ["plan", "inbox", "target", "export", "BEM", "FDTD"] {
            assert!(a.join(f).is_dir())
        }
        fs::remove_dir(a.join("FDTD")).unwrap();
        assert!(project_folder_status(s(&path)).unwrap()["FDTD"].is_none());
        assert!(!a.join("FDTD").exists());
        ensure_project_folders(s(&path)).unwrap();
        assert!(a.join("FDTD").exists());
        let plan = root.join("зал.step");
        fs::write(&plan, "first").unwrap();
        let add = || block_on(add_plan_file(s(&path), s(&plan))).unwrap();
        assert_eq!(add(), "зал.step");
        assert_eq!(add(), "зал.step");
        fs::write(&plan, "second").unwrap();
        assert_eq!(add(), "зал_2.step");
        assert_eq!(
            fs::read_to_string(a.join("plan/зал.step")).unwrap(),
            "first"
        );
        assert_eq!(project_folder_status(s(&path)).unwrap()["plan"], Some(2));
        assert!(block_on(add_plan_file(s(&path), s(&path))).is_err());
        let b = PathBuf::from(make("Копия").unwrap());
        fs::create_dir(a.join("BEM/case")).unwrap();
        fs::write(a.join("BEM/case/p.csv"), "test").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&a, a.join("BEM/case/loop")).unwrap();
        let copy = |dst: &Path| block_on(copy_dir_contents(s(&a.join("BEM")), s(dst)));
        assert_eq!(copy(&b.join("BEM")).unwrap(), 1);
        assert!(!b.join("BEM/case/loop").exists());
        assert_eq!(
            fs::read_to_string(b.join("BEM/case/p.csv")).unwrap(),
            "test"
        );
        assert!(copy(&a.join("BEM/case")).is_err());
        assert!(subfolder(&a, "../escape").is_err());
        fs::remove_dir_all(root).unwrap();
    }
}

// A passive routing note is deliberately separate from validated, exportable HQP settings.
#[derive(serde::Deserialize, serde::Serialize, Debug)]
pub struct OutputPlan {
    outputs: u8,
    rows: Vec<PlanRow>,
}
#[derive(serde::Deserialize, serde::Serialize, Debug)]
struct PlanRow {
    id: String,
    label: String,
    left: Vec<u8>,
    right: Vec<u8>,
}
impl OutputPlan {
    fn validate(&self) -> Result<(), String> {
        let mut ids = std::collections::HashSet::new();
        let mut taken = std::collections::HashSet::new();
        if !(2..=128).contains(&self.outputs) || self.rows.is_empty() || self.rows.len() > 32 {
            return Err("Invalid DAC plan".into());
        }
        for row in &self.rows {
            if row.id.is_empty()
                || row.id.len() > 128
                || !ids.insert(&row.id)
                || row.label.trim().is_empty()
                || row.label.len() > 320
            {
                return Err("Invalid band in DAC plan".into());
            }
            for &ch in row.left.iter().chain(&row.right) {
                if ch == 0 || ch > self.outputs || !taken.insert(ch) {
                    return Err("Invalid DAC output".into());
                }
            }
        }
        if taken.is_empty() {
            return Err("No DAC outputs".into());
        }
        Ok(())
    }
}
fn plan_path(project: &str) -> Result<PathBuf, String> {
    Ok(subfolder(root(project)?, "plan")?.join("outputs.json"))
}
#[tauri::command]
pub fn save_output_plan(project_path: String, plan: OutputPlan) -> Result<(), String> {
    use std::io::Write;
    plan.validate()?;
    let path = plan_path(&project_path)?;
    validate_write_target(&path.to_string_lossy())?;
    let bytes = serde_json::to_vec_pretty(&plan).map_err(|e| e.to_string())?;
    publish_plan(&path, |file| file.write_all(&bytes))
}

// true means rename consumed our temporary name. A successful hard link
// leaves it behind and must be followed by identity-checked cleanup.
fn install_plan(tmp: &Path, path: &Path) -> std::io::Result<bool> {
    #[cfg(target_os = "macos")]
    {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let from = CString::new(tmp.as_os_str().as_bytes())?;
        let to = CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: both NUL-terminated strings stay alive for this synchronous call.
        if unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) } == 0 {
            return Ok(true);
        }
        let err = std::io::Error::last_os_error();
        if !matches!(err.raw_os_error(), Some(libc::ENOTSUP | libc::ENOSYS | libc::EOPNOTSUPP)) {
            return Err(err);
        }
    }
    fs::hard_link(tmp, path).map(|_| false)
}

fn cleanup_plan(tmp: &Path, file: &fs::File) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let owned = file.metadata()?;
        let current = fs::symlink_metadata(tmp)?;
        if (current.dev(), current.ino()) != (owned.dev(), owned.ino()) {
            return Err(std::io::Error::other("temporary name changed"));
        }
    }
    #[cfg(not(unix))]
    let _ = file;
    fs::remove_file(tmp)
}

// Publish only complete files. A concurrent creator (including a symlink) wins.
fn publish_plan(path: &Path, write: impl FnOnce(&mut fs::File) -> std::io::Result<()>) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Ok(_) => return Err("plan/outputs.json already exists".into()),
        Err(e) => return Err(e.to_string()),
    }
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
    let tmp = path.with_file_name(format!(".outputs-{}-{stamp}-{id}.tmp", std::process::id()));
    let mut file = fs::OpenOptions::new().create_new(true).write(true)
        .open(&tmp).map_err(|e| e.to_string())?;
    let result = write(&mut file).and_then(|_| file.sync_all()).and_then(|_| install_plan(&tmp, path));
    if !matches!(result, Ok(true)) {
        if let Err(e) = cleanup_plan(&tmp, &file) {
            return Err(format!("outputs.json published={}. Temporary file cleanup failed: {e}", result.is_ok()));
        }
    }
    result.map_err(|e| format!("Cannot publish outputs.json without replacement: {e}"))?;
    #[cfg(unix)]
    if let Some(dir) = path.parent() {
        if let Err(e) = fs::File::open(dir).and_then(|d| d.sync_all()) {
            tracing::warn!("outputs.json published, directory sync unavailable: {e}");
        }
    }
    Ok(())
}

#[test]
fn plan_publish_two_writers_have_one_winner() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("ff-race-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("outputs.json");
    let gate = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let run = |byte: u8| publish_plan(&path, |f| {
            f.write_all(&[byte; 128])?;
            gate.wait();
            Ok(())
        });
        let first = scope.spawn(move || run(1));
        let second = run(2);
        let won = first.join().unwrap().is_ok();
        assert_ne!(won, second.is_ok());
        assert_eq!(fs::read(&path).unwrap(), vec![if won {1} else {2}; 128]);
    });
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn plan_publish_never_exposes_partial_or_replaces_existing() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("ff-plan-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("outputs.json");
    assert!(publish_plan(&path, |f| {
        f.write_all(b"{")?;
        assert!(!path.exists());
        Err(std::io::Error::other("interrupted"))
    }).is_err());
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    publish_plan(&path, |f| f.write_all(b"{}")).unwrap();
    assert!(publish_plan(&path, |f| f.write_all(b"[]")).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"{}");
    fs::remove_dir_all(dir).unwrap();
}
#[tauri::command]
pub fn load_output_plan(project_path: String) -> Result<Option<OutputPlan>, String> {
    let path = plan_path(&project_path)?;
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Ok(m) if m.is_file() && m.len() <= 65536 => {}
        _ => return Err("Invalid plan/outputs.json".into()),
    }
    let plan: OutputPlan = serde_json::from_slice(&fs::read(&path).map_err(|e| e.to_string())?)
        .map_err(|_| "Invalid plan/outputs.json".to_string())?;
    plan.validate()?;
    Ok(Some(plan))
}

#[cfg(test)]
#[test]
fn output_plan_keeps_only_channels_and_never_overwrites() {
    let dir = std::env::temp_dir().join(format!(
        "pf-routing-note-{}-{}",
        std::process::id(),
        chrono::Utc::now().timestamp_micros()
    ));
    fs::create_dir_all(dir.join("plan")).unwrap();
    let project = dir.join("test.pfproj").to_string_lossy().to_string();
    fs::write(&project, "{}").unwrap();
    let plan = |ch| OutputPlan {
        outputs: 8,
        rows: vec![PlanRow {
            id: "a".into(),
            label: "one".into(),
            left: vec![1],
            right: vec![ch],
        }],
    };
    assert!(load_output_plan(project.clone()).unwrap().is_none());
    assert!(save_output_plan(project.clone(), plan(1)).is_err());
    save_output_plan(project.clone(), plan(2)).unwrap();
    assert!(save_output_plan(project.clone(), plan(3)).is_err());
    assert_eq!(
        load_output_plan(project).unwrap().unwrap().rows[0].right,
        vec![2]
    );
    fs::remove_dir_all(dir).unwrap();
}

pub(crate) fn project_plan(project: &str) -> Result<PathBuf, String> {
    subfolder(root(project)?, "plan")
}
