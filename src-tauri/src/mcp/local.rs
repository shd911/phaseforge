//! Per-user Unix socket. Only the running main webview owns project state.
//! No user-supplied filenames, JS expressions or Tauri commands cross this boundary.
use super::{json, AtomicBool, Mutex, Ordering, Value, MAX_LINE};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    os::unix::{
        fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt},
        io::AsRawFd,
        net::{UnixListener, UnixStream},
    },
    path::PathBuf,
    sync::{atomic::AtomicU64, mpsc},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{Emitter, Manager};
type Pending = Option<(u64, mpsc::Sender<Value>, u64, UnixStream)>;
#[derive(Default)]
pub struct Bridge {
    pending: Mutex<Pending>,
    serial: AtomicU64,
    error: Mutex<Option<String>>,
}
fn directory() -> Result<PathBuf, String> {
    let dir = dirs::config_dir()
        .ok_or("No local config directory")?
        .join("phaseforge-studio/mcp");
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)
        .map_err(|e| e.to_string())?;
    let m = fs::symlink_metadata(&dir).map_err(|e| e.to_string())?;
    // SAFETY: geteuid has no arguments or preconditions.
    if !m.is_dir() || m.uid() != unsafe { libc::geteuid() } || m.mode() & 0o077 != 0 {
        return Err("Studio MCP directory must be private (0700)".into());
    }
    Ok(dir)
}
fn bind() -> Result<(UnixListener, fs::File), String> {
    let dir = directory()?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(dir.join("owner"))
        .map_err(|e| e.to_string())?;
    // SAFETY: lock's fd stays open for the whole lifetime of the listener.
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err("Another Studio window owns the MCP bridge".into());
    }
    let path = dir.join("live.sock");
    if let Ok(m) = fs::symlink_metadata(&path) {
        if !m.file_type().is_socket() {
            return Err("Unexpected file at Studio socket path".into());
        }
        fs::remove_file(&path).map_err(|e| e.to_string())?;
    }
    let listener = UnixListener::bind(&path).map_err(|e| e.to_string())?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
    Ok((listener, lock))
}
pub fn start(app: tauri::AppHandle) {
    let state = app.state::<Bridge>();
    let (listener, lock) = match bind() {
        Ok(x) => x,
        Err(e) => {
            *state.error.lock().unwrap() = Some(e);
            return;
        }
    };
    std::thread::spawn(move || {
        let _owner = lock;
        for mut stream in listener.incoming().flatten() {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            let v = match serve(&app, &stream) {
                Ok(v) => v,
                Err(e) => json!({"error":e}),
            };
            let _ = writeln!(stream, "{v}");
        }
    });
}
fn disconnected(stream: &UnixStream) -> bool {
    let mut byte = 0u8;
    // SAFETY: one-byte peek into a live u8, never consumes request bytes.
    let n = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            (&mut byte as *mut u8).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    n == 0 || (n < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::WouldBlock)
}
fn serve(app: &tauri::AppHandle, stream: &UnixStream) -> Result<Value, String> {
    let mut line = Vec::new();
    BufReader::new(stream.take(MAX_LINE as u64))
        .read_until(b'\n', &mut line)
        .map_err(|e| e.to_string())?;
    if !line.ends_with(b"\n") {
        return Err("Invalid local request".into());
    }
    let mut req: Value = serde_json::from_slice(&line).map_err(|e| e.to_string())?;
    if !super::tools().iter().any(|t| t["name"] == req["name"]) || !req["args"].is_object() {
        return Err("Invalid tool".into());
    }
    let deadline = req["deadline"]
        .as_u64()
        .ok_or("Missing deadline")?
        .min(now() + 105_000);
    req["deadline"] = json!(deadline);
    let label = req["client"]
        .as_str()
        .unwrap_or("stdio")
        .chars()
        .filter(|ch| !ch.is_control())
        .take(64)
        .collect::<String>();
    req["client"] = json!(label);
    // macOS LOCAL_PEERTOKEN. The kernel supplies PID and PID version for every
    // new connection. No authority comes from the name or id in the request.
    #[cfg(target_os = "macos")]
    {
        let mut audit = [0_u32; 8];
        let mut len = std::mem::size_of_val(&audit) as libc::socklen_t;
        // SAFETY: live Unix stream, writable audit_token_t and its exact length.
        let rc = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                0,
                0x006,
                audit.as_mut_ptr().cast(),
                &mut len,
            )
        };
        if rc != 0 || len as usize != std::mem::size_of_val(&audit) || audit[5] == 0 {
            return Err("Client identity unavailable".into());
        }
        req["peer"] = json!(format!("{}-{}", audit[5], audit[7]));
    }
    #[cfg(not(target_os = "macos"))]
    {
        req["peer"] = json!("unidentified");
    }
    if deadline <= now() || disconnected(stream) {
        return Err("Request expired".into());
    }
    let state = app.state::<Bridge>();
    let ticket = state.serial.fetch_add(1, Ordering::Relaxed) + 1;
    req["ticket"] = json!(ticket);
    let (tx, rx) = mpsc::channel();
    *state.pending.lock().unwrap() = Some((ticket, tx, deadline, stream.try_clone().map_err(|e|e.to_string())?));
    let result = (|| {
        app.emit_to("main", "studio-mcp", req)
            .map_err(|e| e.to_string())?;
        loop {
            match rx.recv_timeout(Duration::from_millis(75)) {
                Ok(reply) => return Ok(reply),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("Studio stopped".to_string())
                }
                Err(_) => {}
            }
            if now() >= deadline || disconnected(stream) {
                return Err("Request cancelled or timed out".to_string());
            }
        }
    })();
    state.pending.lock().unwrap().take();
    result
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[tauri::command]
pub fn mcp_info(state: tauri::State<Bridge>) -> Value {
    json!({"command":std::env::current_exe().ok(),"error":state.error.lock().unwrap().clone()})
}
#[tauri::command]
pub fn mcp_pending(state: tauri::State<Bridge>, ticket: u64) -> bool {
    current(&state,ticket)
}
pub(crate) fn current(state:&Bridge,ticket:u64)->bool{
    state
        .pending
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|(id, _, deadline, stream)| *id == ticket && now()<*deadline && !disconnected(stream))
}
#[tauri::command]
pub fn mcp_reply(state: tauri::State<Bridge>, ticket: u64, reply: Value) {
    if let Some((id, sender, ..)) = state.pending.lock().unwrap().as_ref() {
        if *id == ticket {
            let _ = sender.send(reply);
        }
    }
}

pub fn call(mut payload: Value, cancel: &AtomicBool) -> Result<Value, String> {
    let path = directory()?.join("live.sock");
    let mut stream =
        match UnixStream::connect(&path) {
            Ok(s) => s,
            Err(_) if payload["name"] == "studio_status" => {
                return Ok(json!({"online":false,"hint":"Open PhaseForge Studio on this Mac."}))
            }
            Err(_) => return Err(
                "Studio offline. Open PhaseForge Studio on this Mac and load the intended project."
                    .into(),
            ),
        };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    payload["deadline"] = json!(now() + 105_000);
    writeln!(stream, "{payload}").map_err(|e| e.to_string())?;
    let started = Instant::now();
    let mut buf = Vec::new();
    let mut part = [0u8; 16384];
    loop {
        if cancel.load(Ordering::Relaxed) || started.elapsed() > Duration::from_secs(106) {
            return Err("Cancelled or timed out; inspect state before retrying".into());
        }
        match stream.read(&mut part) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&part[..n]);
                if buf.len() > 4 * MAX_LINE {
                    return Err("Response too large; request fewer points".into());
                }
                if buf.ends_with(b"\n") {
                    break;
                }
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    let reply: Value =
        serde_json::from_slice(&buf).map_err(|_| "Studio disconnected during request")?;
    if let Some(e) = reply["error"].as_str() {
        Err(e.to_string())
    } else {
        reply
            .get("data")
            .cloned()
            .ok_or("Missing Studio result".into())
    }
}

/// Allocate a new directory atomically. The client cannot choose a name.
/// The UI supplies the directory of the currently open project.
#[tauri::command]
pub fn mcp_export_dir(project_dir: String) -> Result<String, String> {
    let parent = PathBuf::from(project_dir).join("export");
    crate::project::validate_write_target(&parent.to_string_lossy())?;
    fs::create_dir_all(&parent).map_err(|e| e.to_string())?;
    let path = parent.join(format!("Studio-{}", now()));
    fs::create_dir(&path).map_err(|e| e.to_string())?;
    Ok(path.to_string_lossy().into_owned())
}

#[test]
fn live_ticket_requires_deadline_and_connected_request() {
    let b=Bridge::default();
    let (tx,_rx)=mpsc::channel();
    let (a,other)=UnixStream::pair().unwrap();
    *b.pending.lock().unwrap()=Some((4,tx,now()+60000,a));
    assert!(current(&b,4));
    assert!(!current(&b,5));
    drop(other);
    assert!(!current(&b,4));
    let (tx,_rx)=mpsc::channel();
    let (a,_other)=UnixStream::pair().unwrap();
    *b.pending.lock().unwrap()=Some((4,tx,now(),a));
    assert!(!current(&b,4));
}
