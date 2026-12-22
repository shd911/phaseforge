//! No listener. The UI can inspect a named SSH destination and explicitly install
//! this signed build there. Send typed measurement requests over stdin only.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    process::{Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

const AGENT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hqp-agent"));
static BUSY: Mutex<()> = Mutex::new(());

fn valid_host(host: &str) -> bool {
    let valid = |s: &str| {
        !s.is_empty()
            && s.as_bytes()[0].is_ascii_alphanumeric()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    host.len() <= 180
        && match host.split_once('@') {
            Some((u, h)) => valid(u) && valid(h),
            None => valid(host),
        }
}

// Only the expected digest (hex) and flags generated here enter the script.
// SSH always verifies the host key. Also bind install/refresh to the previewed
// computer name, account and CPU, before accepting any bytes on the remote Mac.
const SCRIPT: &str = r#"
set -eu
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
umask 077
[ "$(uname -s)" = Darwin ] || exit 41
name=$(scutil --get LocalHostName) || exit 41
user=$(id -un)
arch=$(uname -m)
mac=$(sw_vers -productVersion)
identity=$(printf '%s\t%s\t%s' "$name" "$user" "$arch" | shasum -a 256 | cut -c1-64)
[ -z "$expected" ] || [ "$identity" = "$expected" ] || exit 42
[ "$arch" = "$cpu" ] || exit 43
[ "$(echo "$mac" | cut -d. -f1)" -ge 12 ] || exit 43
base="$HOME/Library/Application Support/PhaseForge Studio"
dir="$base/Agent"
file="$dir/hqp-b173"
[ ! -L "$base" ] && [ ! -L "$dir" ] && [ ! -L "$file" ] || exit 44
digest() { shasum -a 256 "$1" | cut -c1-64; }
if [ "$install" = yes ] && [ ! -e "$file" ]; then
    mkdir -p "$dir" || exit 45
    tmp=$(mktemp "$dir/.hqp.XXXXXXXX") || exit 45
    trap 'rm -f "$tmp"' EXIT
    cat > "$tmp" || exit 45
    [ "$(digest "$tmp")" = "$hash" ] || exit 46
    chmod 700 "$tmp"
    codesign --verify --strict "$tmp" 2>/dev/null || exit 46
    ln "$tmp" "$file" || exit 45
    rm -f "$tmp"
    trap - EXIT
fi
printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$user" "$arch" "$mac" "$identity"
if [ -e "$file" ]; then
    [ -f "$file" ] && [ -x "$file" ] && [ "$(digest "$file")" = "$hash" ] || exit 46
    if [ "$install" = yes ]; then exec </dev/null; fi
    "$file" || exit 47
fi
"#;

fn script(expected: Option<&str>, install: bool) -> Result<String, String> {
    if install && expected.is_none()
        || expected.is_some_and(|t| t.len() != 64 || !t.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err("Повторите проверку Mac.".into());
    }
    let cpu = if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x86_64"
    };
    let hash = format!("{:x}", Sha256::digest(AGENT));
    Ok(format!(
        "expected={}\ninstall={}\ncpu={cpu}\nhash={hash}\n{SCRIPT}",
        expected.unwrap_or(""),
        if install { "yes" } else { "no" }
    ))
}

fn error(code: Option<i32>, detail: &str) -> String {
    match code {
        Some(41) => "Требуется Mac с доступным локальным именем.",
        Some(42) => "Изменился Mac или пользователь. Снова проверьте адрес.",
        Some(43) => "Нужна macOS 12+ и та же архитектура процессора, что у сборки Studio.",
        Some(44) => "Папка или файл агента является символьной ссылкой.",
        Some(45) => "Не удалось установить агент в домашнюю папку пользователя.",
        Some(46) => "Файл агента отличается от сборки или подпись неверна. Запуск отменён.",
        Some(47) => "Агент не вернул отчёт. Проверьте доступ на Mac.",
        _ if detail.contains("Host key verification")
            || detail.contains("IDENTIFICATION HAS CHANGED") =>
        {
            "SSH не подтвердил ключ компьютера. Проверьте его в Терминале."
        }
        _ if detail.contains("Permission denied") => {
            "SSH отклонил вход по ключу. Проверьте пользователя и имя подключения."
        }
        _ => "Нет связи с выбранным Mac. Проверьте адрес и подключение SSH по ключу.",
    }
    .to_string()
}

fn parse(output: &str, expected: Option<&str>, install: bool) -> Result<Value, String> {
    let bad = "Некорректный ответ агента HQPlayer.";
    let (head, body) = output.split_once('\n').ok_or(bad)?;
    let fields = head.split('\t').collect::<Vec<_>>();
    let [name, user, cpu, os, token] = fields.as_slice() else {
        return Err(bad.into());
    };
    if fields
        .iter()
        .any(|s| s.is_empty() || s.len() > 255 || s.chars().any(char::is_control))
        || format!("{:x}", Sha256::digest(format!("{name}\t{user}\t{cpu}"))) != *token
        || expected.is_some_and(|e| e != *token)
    {
        return Err(bad.into());
    }
    let report = if body.trim().is_empty() && !install {
        Value::Null
    } else {
        let r: Value = serde_json::from_str(body).map_err(|_| bad)?;
        if r["schema"] != 1 || r["build"] != "b173" {
            return Err(bad.into());
        }
        r
    };
    Ok(json!({"name":name,"user":user,"cpu":cpu,"os":os,"token":token,"report":report}))
}

fn contact(
    host: &str,
    expected: Option<&str>,
    install: bool,
    request: Option<Value>,
) -> Result<Value, String> {
    if !valid_host(host) {
        return Err("Укажите имя SSH или пользователь@компьютер.".into());
    }
    let payload = if let Some(r) = request {
        if install
            || expected.is_none()
            || r["receipt"]["token"].as_str().or_else(|| {
                r["token"]
                    .as_str()
                    .filter(|_| r["restore"].is_string() && r.get("receipt").is_none())
            }) != expected
        {
            return Err("Пакет привязан к другому Mac.".into());
        }
        let data = serde_json::to_vec(&r).map_err(|e| e.to_string())?;
        if data.len() > 32768 {
            return Err("Размер запроса к агенту.".into());
        }
        Some(data)
    } else {
        None
    };
    let script = script(expected, install)?;
    let shell = format!("/bin/sh -c '{}'", script.replace('\'', "'\\''"));
    let mut child = Command::new("/usr/bin/ssh")
        .args([
            "-T",
            "-S",
            "none",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oUpdateHostKeys=no",
            "-oClearAllForwardings=yes",
            "-oForwardAgent=no",
            "-oForwardX11=no",
            "-oPermitLocalCommand=no",
            "-oRemoteCommand=none",
            "-oConnectTimeout=6",
            "-oConnectionAttempts=1",
            "-oServerAliveInterval=4",
            "-oServerAliveCountMax=2",
            "--",
            host,
            &shell,
        ])
        .stdin(if install || payload.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| "Не удалось запустить системный SSH.")?;
    // Drain both bounded pipes while waiting. A slow remote must not hang the UI.
    let read = |stream: Box<dyn Read + Send>| {
        thread::spawn(move || {
            let mut b = Vec::new();
            stream.take(131073).read_to_end(&mut b).ok()?;
            if b.len() > 131072 {
                return None;
            }
            String::from_utf8(b).ok()
        })
    };
    let out = read(Box::new(child.stdout.take().unwrap()));
    let err = read(Box::new(child.stderr.take().unwrap()));
    let input = child
        .stdin
        .take()
        .map(|mut s| thread::spawn(move || s.write_all(payload.as_deref().unwrap_or(AGENT))));
    let deadline = Instant::now() + Duration::from_secs(65);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(40)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("SSH не ответил вовремя. Проверьте Mac повторно.".into());
            }
        }
    };
    let detail = err.join().ok().flatten().unwrap_or_default();
    if !status.success() {
        return Err(error(status.code(), &detail));
    }
    if let Some(w) = input {
        let _ = w.join();
    }
    let stdout = out.join().ok().flatten().ok_or("Нет ответа агента.")?;
    parse(&stdout, expected, install)
}

#[tauri::command]
pub async fn hqp_agent(
    host: String,
    expected: Option<String>,
    install: bool,
    request: Option<Value>,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let _lock = BUSY.try_lock().map_err(|_| "Дождитесь проверки Mac.")?;
        contact(&host, expected.as_deref(), install, request)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn destination_is_data_only() {
        for addr in ["my-player", "user@player.local", "10.1.2.3"] {
            assert!(valid_host(addr));
        }
        for addr in [
            "-oPort=80",
            "a@-x",
            "name;id",
            "a b",
            "$(cmd)",
            "t@a@b",
            "/path",
            "a\n",
            "",
        ] {
            assert!(!valid_host(addr));
        }
        assert!(script(None, true).is_err());
        assert!(script(Some("x;cmd"), true).is_err());
        assert!(!script(None, false).unwrap().contains("install=yes"));
    }
    #[test]
    fn identity_and_agent_must_match() {
        let line = "mini\tuser\tarm64";
        let token = format!("{:x}", Sha256::digest(line));
        let head = format!("{line}\t26.1\t{token}\n");
        assert!(parse(&head, None, false).unwrap()["report"].is_null());
        assert!(parse(&head, Some(&token), true).is_err());
        assert!(parse(&head, Some(&"a".repeat(64)), false).is_err());
        assert!(parse(
            &format!("{head}{{\"schema\":1,\"build\":\"b160\"}}"),
            Some(&token),
            true
        )
        .is_err());
        assert!(parse(
            &format!("{head}{{\"schema\":1,\"build\":\"b173\"}}"),
            Some(&token),
            true
        )
        .is_ok());
    }
    #[test]
    #[ignore = "manual verification against an explicitly selected existing SSH alias, read only"]
    fn read_only_preview() {
        let host = std::env::var("FF_TEST_SSH_ALIAS").unwrap();
        let r = contact(&host, None, false, None).unwrap();
        println!(
            "{} {} {} installed={}",
            r["name"],
            r["user"],
            r["cpu"],
            !r["report"].is_null()
        );
    }
    #[test]
    fn preview_then_install_in_isolated_home() {
        // Use the production script in an isolated home, substituting only
        // the hostname lookup and the final call (no audio access in tests).
        use std::fs;
        let home = std::env::temp_dir().join(format!(
            "ff-agent-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&home).unwrap();
        let file = home.join("Library/Application Support/PhaseForge Studio/Agent/hqp-b173");
        let run = |token: Option<&str>, put: bool, data: &[u8]| {
            let command = script(token, put)
                .unwrap()
                .replace("name=$(scutil --get LocalHostName)", "name=test")
                .replace(
                    "    \"$file\" || exit 47",
                    "    echo '{\"schema\":1,\"build\":\"b173\"}'",
                );
            assert!(!command.contains("exit 47"));
            let mut child = Command::new("/bin/sh")
                .arg("-c")
                .arg(command)
                .env("HOME", &home)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            if !data.is_empty() {
                child.stdin.take().unwrap().write_all(data).unwrap();
            }
            child.wait_with_output().unwrap()
        };
        let probe = run(None, false, &[]);
        let snapshot = parse(std::str::from_utf8(&probe.stdout).unwrap(), None, false).unwrap();
        let token = snapshot["token"].as_str();
        assert!(!file.exists());
        assert_eq!(
            run(Some(&"0".repeat(64)), true, &[]).status.code(),
            Some(42)
        );
        assert_eq!(run(token, true, b"incomplete").status.code(), Some(46));
        assert!(!file.exists());
        assert!(run(token, true, AGENT).status.success());
        assert_eq!(fs::read(&file).unwrap(), AGENT);
        assert!(run(token, false, &[]).status.success());
        fs::write(&file, b"changed").unwrap();
        assert_eq!(run(token, false, &[]).status.code(), Some(46));
        fs::remove_dir_all(home).unwrap();
    }
}
