//! One explicitly confirmed SPL acquisition. The webview cannot send arbitrary REW/HQP commands.
use super::*;
use crate::measurement_assets::CaptureProof;
use std::{
    net::TcpListener,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
};

#[tauri::command]
pub async fn rew_launch() -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let status = std::process::Command::new("/usr/bin/open")
            .args(["-a", "/Applications/REW/REW.app", "--args", "-api"])
            .status()
            .map_err(|e| e.to_string())?;
        if status.success() {
            return Ok(());
        }
    }
    Err("REW · Preferences → API → Start API server".into())
}

pub fn check(port: u16, external: bool, automatic: bool) -> Result<Value, String> {
    let v = version(port)?;
    let read = |path: &str| get(port, path);
    let playback = read("/measure/playback-mode")?;
    let reference = read("/measure/timing/reference")?;
    let driver = read("/audio/driver")?;
    let java = driver["driver"] == "Java";
    let channel = |path: &str, key: &str| -> Result<Value, String> { Ok(read(path)?[key].clone()) };
    let (input, mic, output, target, ref_out, ref_in) = if java {
        (
            channel("/audio/java/input-device", "device")?,
            channel("/audio/java/input-channel", "channel")?,
            channel("/audio/java/output-device", "device")?,
            channel("/audio/java/output-channel", "channel")?,
            channel("/audio/java/ref-output-channel", "channel")?,
            channel("/audio/java/ref-input-channel", "channel")?,
        )
    } else {
        (
            Value::Null,
            Value::Null,
            Value::Null,
            Value::Null,
            Value::Null,
            Value::Null,
        )
    };
    let wav = if external && playback == "From file" {
        read("/measure/file-playback-stimulus")?
    } else {
        Value::Null
    };
    let player = if external && automatic {
        hqp::check(wav.as_str().unwrap_or(""))
            .unwrap_or_else(|_| json!({"matched":false,"offline":true}))
    } else {
        Value::Null
    };
    let commands = read("/measure/commands")?;
    Ok(json!({
        "version":v,"playback":playback,"reference":reference,"driver":driver["driver"],
        "input":input,"mic":mic,"output":output,"channel":target,"refOut":ref_out,"refIn":ref_in,
        "rate":read("/audio/samplerate")?["value"],"audio":read("/audio/status")?,
        "wav":wav,"player":player,"level":read("/measure/level")?,"sweep":read("/measure/sweep/configuration")?,
        "offset":read("/measure/timing/offset")?,"protection":read("/measure/protection-options")?,
        "single":read("/measure/measurement-mode")?=="Single" && read("/measure/sweep/repetitions")?==1,
        "delay":read("/measure/start-delay")?,"blocking":read("/application/blocking")?,
        "commands":commands.as_array().is_some_and(|l| l.contains(&json!("SPL")) && l.contains(&json!("Cancel")))
    }))
}

#[tauri::command]
pub async fn rew_capture_check(
    port: u16,
    external: bool,
    automatic: bool,
    local_player: Option<bool>,
) -> Result<Value, String> {
    let automatic = automatic && (!external || local_player == Some(true));
    tauri::async_runtime::spawn_blocking(move || check(port, external, automatic))
        .await
        .map_err(|e| e.to_string())?
}

// IPC passes through JavaScript, where 176400.0 becomes 176400.
fn matches_review(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|n| matches_review(v, n)))
        }
        _ => a == b,
    }
}
fn eligible(v: &Value, external: bool, sum: bool) -> bool {
    let valid = |key: &str| {
        v[key]
            .as_str()
            .is_some_and(|s| !s.is_empty() && !s.starts_with("Default"))
    };
    v["audio"]["enabled"] == true
        && v["audio"]["ready"] == true
        && v["single"] == true
        && v["commands"] == true
        && v["blocking"] == false
        && v["protection"]["clippingAbort"] == true
        && v["driver"] == "Java"
        && v["mic"].is_number()
        && if external {
            v["playback"] == "From file"
                && v["reference"] == "Acoustic"
                && v["player"]["matched"] == true
                && v["delay"] == 0
        } else {
            v["playback"] == "From REW"
                && valid("output")
                && valid("channel")
                && (sum || !v["channel"].as_str().unwrap_or("").contains('+'))
                && (v["reference"] == "Acoustic" && valid("refOut")
                    || v["reference"] == "Loopback"
                        && v["refIn"].is_number()
                        && v["refIn"] != v["mic"])
                && v["level"]["value"].is_number()
                && v["sweep"]["startFrequency"].is_number()
                && v["sweep"]["endFrequency"].is_number()
        }
}

// File playback must wait for an actual reference-listening event. If REW
// does not publish it (e.g. localized text), require visual confirmation.
struct Listener {
    socket: TcpListener,
    sub: Value,
    path: String,
    port: u16,
}
impl Listener {
    fn subscribe(port: u16) -> Result<Self, String> {
        let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(io_error)?;
        socket.set_nonblocking(true).map_err(io_error)?;
        let path = format!(
            "/studio/{:x}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let sub = json!({"url":format!("http://{}{}",socket.local_addr().map_err(io_error)?,path)});
        request(port, "/measure/subscribe", Some(&sub))?;
        Ok(Self {
            socket,
            sub,
            path,
            port,
        })
    }
    fn waiting(&self) -> bool {
        let mut waiting = false;
        for mut conn in self.socket.incoming().take(12).flatten() {
            let _ = conn.set_read_timeout(Some(Duration::from_millis(120)));
            let _ = conn.set_write_timeout(Some(Duration::from_millis(120)));
            let mut raw = Vec::new();
            let mut b = [0; 4096];
            while let Ok(n) = conn.read(&mut b) {
                if n == 0 || raw.len() + n > 8192 {
                    break;
                }
                raw.extend_from_slice(&b[..n]);
                let Ok(data) = std::str::from_utf8(&raw) else {
                    break;
                };
                let Some((head, body)) = data.split_once("\r\n\r\n") else {
                    continue;
                };
                if !head.starts_with(&format!("POST {} HTTP/", self.path)) {
                    break;
                }
                let len = head.lines().find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    if k.eq_ignore_ascii_case("content-length") {
                        v.trim().parse::<usize>().ok()
                    } else {
                        None
                    }
                });
                if len.is_some_and(|size| body.len() < size) {
                    continue;
                }
                let msg = serde_json::from_str::<String>(body)
                    .unwrap_or_else(|_| body.into())
                    .trim()
                    .to_lowercase();
                waiting = msg.starts_with("waiting for timing reference")
                    || msg.starts_with("waiting for acoustic timing reference");
                let _ = conn.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                break;
            }
        }
        waiting
    }
}
impl Drop for Listener {
    fn drop(&mut self) {
        let _ = request(self.port, "/measure/unsubscribe", Some(&self.sub));
    }
}
struct Run {
    id: u64,
    port: u16,
    external: bool,
    proof: Option<CaptureProof>,
    sum:bool,
    listener: Option<Listener>,
    armed: bool,
    ready: bool,
    played: bool,
    settings: Value,
    started: Instant,
}
static RUN: Mutex<Option<Run>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);
fn command(port: u16, spl: bool) -> Result<(), String> {
    let body = json!({"command":if spl{"SPL"}else{"Cancel"}});
    request(port, "/measure/command", Some(&body)).map(|_| ())
}
fn start(
    port: u16,
    external: bool,
    sum: bool,
    expected: Value,
    baseline: Vec<String>,
    proof:Option<CaptureProof>,
) -> Result<u64, String> {
    if external && proof.is_none() {return Err("Не подтверждена схема HQPlayer.".into())}
    let mut slot = RUN.try_lock().map_err(|_| "Studio · занято")?;
    if slot.is_some() {
        return Err("Studio · уже идёт замер".into());
    }
    let ids = list(port)?["measurements"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["uuid"].as_str().unwrap().to_string())
        .collect::<Vec<_>>();
    if ids != baseline {
        return Err("Список REW изменился. Повторите проверку.".into());
    }
    let remote=external && proof.as_ref().is_some_and(|p|p.remote_profile.is_some());
    let mut settings = check(port, external, !remote)?;
    if remote {
        // No local HQPlayer contact. The remote helper independently verifies
        // the package, master, active profile and single WAV just before Play.
        settings["player"]=expected["player"].clone();
    }
    if !matches_review(&settings, &expected) || !eligible(&settings, external, sum) {
        return Err("Изменились настройки REW или HQPlayer. Повторите проверку.".into());
    }
    if external {proof.as_ref().unwrap().validate(&settings,sum)?;}
    let listener = if external {
        if remote {Some(Listener::subscribe(port)?)} else {Listener::subscribe(port).ok()}
    } else {
        None
    };
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    *slot = Some(Run {
        id,
        port,
        external,
        listener,
        proof,
        sum,
        armed:false,ready:false,played: false,
        settings,
        started: Instant::now(),
    });
    Ok(id)
}
// Preparing the run and checking REW may take seconds. Return to the webview
// for a fresh permission check before committing either SPL or local Play.
fn commit(id:u64,play:bool,authorize:impl FnOnce()->bool)->Result<(),String>{
    let mut slot=RUN.lock().map_err(|_|"Studio busy")?;
    let r=slot.as_mut().filter(|r|r.id==id).ok_or("No capture")?;
    if !authorize(){return Err("Capture request expired".into())}
    if play {
        if !r.armed||!r.ready||r.played||!r.external||r.started.elapsed()>Duration::from_secs(60)||
           r.proof.as_ref().is_some_and(|p|p.remote_profile.is_some()){return Err("Player not ready".into())}
        r.played=true;
        hqp::transport(true)?;
    } else {
        if r.armed||r.started.elapsed()>Duration::from_secs(5){return Err("Invalid or expired capture".into())}
        r.armed=true;
        let port=r.port;
        command(port,true).map_err(|e|format!("{e} · Проверьте состояние REW и лицензию Pro. При необходимости нажмите Cancel в REW. Не повторяйте запуск вслепую."))?;
    }
    Ok(())
}
#[tauri::command]
pub async fn rew_capture_commit(app:tauri::AppHandle,id:u64,play:bool,ticket:Option<u64>)->Result<(),String>{
    tauri::async_runtime::spawn_blocking(move||commit(id,play,||{
        #[cfg(unix)] {
            use tauri::Manager;
            ticket.map_or(true,|t|crate::mcp::local::current(&app.state::<crate::mcp::Bridge>(),t))
        }
        #[cfg(not(unix))] {let _=app;ticket.is_none()}
    })).await.map_err(|e|e.to_string())?
}
#[tauri::command]
pub async fn rew_capture_start(
    local_player: Option<bool>,
    proof:Option<CaptureProof>,
    port: u16,
    external: bool,
    sum: bool,
    expected: Value,
    baseline: Vec<String>,
) -> Result<u64, String> {
    let remote=proof.as_ref().is_some_and(|p|p.remote_profile.is_some());
    if remote && (!external || local_player!=Some(false) || sum){return Err("Invalid remote capture".into())}
    if external && !remote
        && (local_player != Some(true)
            || expected["player"]["matrix"].as_str().map_or(true, |s| s.trim().is_empty()))
    {
        return Err("HQPlayer · выберите этот Mac и подтвердите профиль.".into());
    }
    tauri::async_runtime::spawn_blocking(move || start(port, external, sum, expected, baseline,proof))
        .await
        .map_err(|e| e.to_string())?
}
fn play_if_ready(id: u64, confirmed: bool) -> Result<bool, String> {
    let mut slot = RUN.lock().map_err(|_| "Studio · занято")?;
    let r = slot
        .as_mut()
        .filter(|r| r.id == id && r.external && r.armed && !r.ready && !r.played)
        .ok_or("HQPlayer · нет активного замера")?;
    if r.started.elapsed() > Duration::from_secs(60) {
        return Err("REW · время ожидания истекло".into());
    }
    let remote=r.proof.as_ref().is_some_and(|p|p.remote_profile.is_some());
    if (remote || !confirmed) && !r.listener.as_ref().is_some_and(Listener::waiting) {
        return Ok(false);
    }
    let path = get(r.port, "/measure/file-playback-stimulus")?;
    if path != r.settings["wav"]
        || get(r.port, "/measure/playback-mode")? != "From file"
        || get(r.port, "/measure/timing/reference")? != "Acoustic"
        || (!remote && hqp::check(path.as_str().unwrap_or(""))? != r.settings["player"])
    {
        return Err("Изменился тракт или WAV. Воспроизведение отменено.".into());
    }
    if get(r.port,"/audio/samplerate")?["value"].as_f64()!=r.settings["rate"].as_f64(){
        return Err("Изменилась частота REW. Воспроизведение отменено.".into())
    }
    r.proof.as_ref().ok_or("Нет подтверждения измерительной схемы.")?.validate(&r.settings,r.sum)?;
    if remote {
        let mut refreshed=check(r.port,true,false)?;
        refreshed["player"]=r.settings["player"].clone();
        if !matches_review(&refreshed,&r.settings){return Err("REW settings changed".into())}
    }
    r.ready = true;
    r.listener.take();
    Ok(true)
}
#[tauri::command]
pub async fn rew_capture_ready(id: u64, confirmed: bool) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || play_if_ready(id, confirmed))
        .await
        .map_err(|e| e.to_string())?
}
fn finish(id: u64, cancel: bool) -> Result<(), String> {
    let mut slot = RUN.lock().map_err(|_| "Studio · занято")?;
    if !slot.as_ref().is_some_and(|r| r.id == id) {
        return Err("REW · нет активного замера".into());
    }
    let r = slot.take().unwrap();
    if cancel && r.armed {
        let hq = if r.played && !r.proof.as_ref().is_some_and(|p|p.remote_profile.is_some()) {
            hqp::transport(false)
        } else {
            Ok(())
        };
        let rew = command(r.port, false);
        hq.and(rew)?;
    }
    Ok(())
}
#[tauri::command]
pub async fn rew_capture_finish(id: u64, cancel: bool) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || finish(id, cancel))
        .await
        .map_err(|e| e.to_string())?
}
#[cfg(test)]
mod tests {
    use super::*;
    fn direct() -> Value {
        json!({"driver":"Java","channel":"R","output":"DAC","mic":2,"refOut":"L","refIn":1,"reference":"Acoustic","playback":"From REW","level":{"value":-30.0},"sweep":{"startFrequency":300,"endFrequency":8000},"single":true,"commands":true,"protection":{"clippingAbort":true},"audio":{"ready":true,"enabled":true},"blocking":false})
    }
    #[test]
    fn direct_has_no_dependency_on_hqp_and_rejects_ambiguous_outputs() {
        let mut s = direct();
        assert!(eligible(&s, false, false));
        assert!(!eligible(&s, true, false));
        s["reference"] = json!("Loopback");
        assert!(eligible(&s, false, false));
        s["refIn"] = json!(2);
        assert!(!eligible(&s, false, false));
        s["refIn"] = json!(1);
        s["channel"] = json!("L+R");
        assert!(!eligible(&s, false, false));
        assert!(eligible(&s, false, true));
        s["output"] = json!("Default Device");
        assert!(!eligible(&s, false, true));
        s = direct();
        s["blocking"] = json!(true);
        assert!(!eligible(&s, false, false));
    }
    #[test]
    fn file_playback_requires_verified_player_and_acoustic_timing() {
        let mut s = direct();
        s["playback"] = json!("From file");
        s["delay"] = json!(0);
        assert!(!eligible(&s, true, false));
        s["player"] = json!({"matched":true});
        assert!(eligible(&s, true, false));
        assert!(!eligible(&s, false, false));
        s["reference"] = json!("Loopback");
        assert!(!eligible(&s, true, false));
    }
    #[test]
    fn changes_in_level_never_survive_review() {
        let mut s = direct();
        s["level"]["value"] = json!(-30);
        assert!(matches_review(&s, &direct()));
        s["level"]["value"] = json!(-29);
        assert!(!matches_review(&s, &direct()));
    }
    #[test]
    fn accepted_status_only_for_command_response() {
        let raw = b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n";
        assert!(parse_http(raw, true).is_ok());
        assert!(decode_http(raw).is_err());
        assert!(parse_http(b"HTTP/1.1 403 Forbidden\r\n\r\n", true).is_err());
    }
    /// The only POST receiver here is an isolated ephemeral loopback server.
    #[test]
    fn simulated_spl_posts_only_after_review_and_cancel_is_single_use() {
        use std::{
            io::{BufRead, BufReader},
            thread,
        };
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let mut sent = vec![];
            for conn in listener.incoming() {
                let mut socket = conn.unwrap();
                let mut reader = BufReader::new(&socket);
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                let path = first.split_whitespace().nth(1).unwrap();
                let mut len = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = line.strip_prefix("Content-Length: ") {
                        len = v.trim().parse().unwrap()
                    }
                }
                let mut status = "200 OK";
                let response = match path {
                    "/version" => json!({"message":"mock API 0.8.7"}),
                    "/measurements" => json!({}),
                    "/measure/commands" => json!(["SPL", "Cancel"]),
                    "/measure/measurement-mode" => json!("Single"),
                    "/measure/sweep/repetitions" => json!(1),
                    "/measure/playback-mode" => json!("From REW"),
                    "/measure/timing/reference" => json!("Acoustic"),
                    "/audio/driver" => json!({"driver":"Java"}),
                    "/audio/status" => json!({"ready":true,"enabled":true}),
                    "/audio/java/output-device" => json!({"device":"Fake DAC"}),
                    "/audio/java/input-device" => json!({"device":"Fake Mic"}),
                    "/audio/java/input-channel" => json!({"channel":1}),
                    "/audio/java/ref-input-channel" => json!({"channel":2}),
                    "/audio/java/output-channel" => json!({"channel":"R"}),
                    "/audio/java/ref-output-channel" => json!({"channel":"L"}),
                    "/audio/samplerate" => json!({"value":48000.0}),
                    "/measure/sweep/configuration" => {
                        json!({"startFrequency":1000,"endFrequency":9000})
                    }
                    "/measure/timing/offset" | "/measure/start-delay" => json!(0),
                    "/measure/level" => json!({"value":-35.0,"unit":"dBFS"}),
                    "/measure/protection-options" => json!({"clippingAbort":true}),
                    "/application/blocking" => json!(false),
                    "/measure/command" => {
                        assert!(first.starts_with("POST "));
                        let mut buf = vec![0; len];
                        reader.read_exact(&mut buf).unwrap();
                        sent.push(serde_json::from_slice::<Value>(&buf).unwrap());
                        status = "202 Accepted";
                        json!({"message":"Accepted"})
                    }
                    _ => panic!("unexpected {path}"),
                }
                .to_string();
                write!(
                    socket,
                    "HTTP/1.0 {status}\r\nContent-Length: {}\r\n\r\n{response}",
                    response.len()
                )
                .unwrap();
                if sent.len() == 2 {
                    break;
                }
            }
            sent
        });
        let config = check(port, false, true).unwrap();
        let mut stale = config.clone();
        stale["channel"] = json!("L");
        assert!(start(port, true, false, config.clone(), vec![],None).is_err());
        assert!(start(port, false, false, stale, vec![],None).is_err());
        let id = start(port, false, false, config.clone(), vec![],None).unwrap();
        assert!(start(port, false, false, config, vec![],None).is_err());
        assert!(commit(id,false,||false).is_err());
        assert!(commit(id,true,||true).is_err());
        commit(id,false,||true).unwrap();
        assert!(commit(id,false,||true).is_err());
        assert!(play_if_ready(id, true).is_err());
        assert!(finish(id + 1, true).is_err());
        finish(id, true).unwrap();
        assert!(finish(id, true).is_err());
        assert_eq!(
            server.join().unwrap(),
            vec![json!({"command":"SPL"}), json!({"command":"Cancel"})]
        );
    }
}
