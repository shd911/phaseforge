//! Local, passive inventory. No webview, DNS, SSH, network request or registry scripts.
use serde::{Deserialize, Serialize};
use std::{fs, net::IpAddr, path::Path};

#[derive(Deserialize)]
struct Inventory {
    stamp: String,
    rows: Vec<Row>,
}
#[derive(Deserialize)]
struct Row {
    host: String,
    name: String,
    ip: String,
    user: String,
    #[serde(default)]
    ssh: String,
}
#[derive(Serialize)]
pub struct Choice {
    name: String,
    host: String,
    ip: String,
    user: String,
    alias: Option<String>,
    reason: Option<String>,
}
#[derive(Serialize)]
pub struct Registry {
    stamp: String,
    rows: Vec<Choice>,
}

fn safe(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 160
        && v.as_bytes()[0].is_ascii_alphanumeric()
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

// Only explicit Host blocks with an exact HostName + User pair qualify.
// Leave wildcards, includes and dynamic SSH configuration to manual entry.
fn profiles(conf: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut current = None;
    for line in conf.lines() {
        let text = line.split('#').next().unwrap_or("").trim();
        let mut fields = text
            .split(|c: char| c.is_whitespace() || c == '=')
            .filter(|s| !s.is_empty());
        let Some(key) = fields.next() else { continue };
        let value = fields.next().unwrap_or("").trim_matches('"');
        match key.to_ascii_lowercase().as_str() {
            "match" | "host" => {
                if let Some(p) = current.take() {
                    out.push(p)
                }
                if key.eq_ignore_ascii_case("host") && safe(value) {
                    current = Some((value.to_owned(), String::new(), String::new()));
                }
            }
            "hostname" => {
                if let Some((_, h, _)) = &mut current {
                    if h.is_empty() {
                        *h = value.to_owned()
                    }
                }
            }
            "user" => {
                if let Some((_, _, u)) = &mut current {
                    if u.is_empty() {
                        *u = value.to_owned()
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(p) = current {
        out.push(p)
    }
    out
}
fn parse(html: &str, config: &str) -> Result<Registry, String> {
    let error = "Не удалось прочитать список Mac. Введите SSH вручную.";
    let raw = html
        .split_once(r#"<script id="data" type="application/json">"#)
        .and_then(|(_, s)| s.split_once("</script>"))
        .ok_or(error)?
        .0;
    let inv: Inventory = serde_json::from_str(raw).map_err(|_| error)?;
    let aliases = profiles(config);
    let mut rows = Vec::new();
    for r in inv.rows {
        if !safe(&r.host)
            || r.ip.parse::<IpAddr>().is_err()
            || r.name.len() > 160
            || r.name.chars().any(char::is_control)
        {
            continue;
        }
        let matches = aliases
            .iter()
            .filter(|(_, h, u)| (h == &r.ip || h.eq_ignore_ascii_case(&r.host)) && u == &r.user)
            .collect::<Vec<_>>();
        let (alias, reason) = if !safe(&r.user) {
            (None, Some("Логин не задан"))
        } else if matches.len() == 1 && aliases.iter().filter(|a| a.0 == matches[0].0).count() == 1
        {
            (Some(matches[0].0.clone()), None)
        } else if !matches.is_empty() {
            (None, Some("Несколько профилей SSH"))
        } else if r.ssh == "Ключ" && r.ip.parse::<std::net::Ipv4Addr>().is_ok() {
            (Some(format!("{}@{}", r.user, r.ip)), None)
        } else {
            (None, Some("Укажите профиль SSH вручную"))
        };
        rows.push(Choice {
            name: r.name,
            host: r.host,
            ip: r.ip,
            user: r.user,
            alias,
            reason: reason.map(str::to_string),
        })
    }
    if rows.is_empty() {
        return Err(error.into());
    }
    Ok(Registry {
        stamp: inv.stamp,
        rows,
    })
}
fn text(p: &Path) -> Option<String> {
    let m = fs::symlink_metadata(p).ok()?;
    if !m.is_file() || m.len() > 4 * 1024 * 1024 {
        return None;
    }
    fs::read_to_string(p).ok()
}
#[tauri::command]
pub async fn player_registry() -> Result<Registry, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let home = dirs::home_dir().ok_or("Нет домашнего каталога")?;
        let registry = std::env::var_os("PHASEFORGE_MAC_REGISTRY")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                let standard = home.join("Documents/PhaseForge Studio/Mac.html");
                if standard.exists() { standard } else {
                    // Existing local installations before b174.
                    home.join("Documents/ChatGPT/настройки маков/Реестр Mac.html")
                }
            });
        if !registry.is_absolute() { return Err("Укажите абсолютный путь к реестру".into()); }
        let html = text(&registry)
            .ok_or("Локальный реестр Mac недоступен. Введите SSH вручную.")?;
        let conf = text(&home.join(".ssh/config")).unwrap_or_default();
        parse(&html, &conf)
    })
    .await
    .map_err(|e| e.to_string())?
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aliases_are_matched_by_exact_address_and_user() {
        let html = r#"<script id="data" type="application/json">{"stamp":"today","rows":[{"host":"mini-4-1","name":"home","ip":"192.0.2.1","user":"music"},{"host":"mini-4","name":"other","ip":"192.0.2.2","user":"—"}]}</script>"#;
        let conf = "Host alias mini-4-1\n HostName 192.0.2.1\n User music\n IdentityFile SECRET\n";
        let r = parse(html, conf).unwrap();
        assert_eq!(r.rows[0].alias.as_deref(), Some("alias"));
        assert!(r.rows[1].alias.is_none());
        assert!(!serde_json::to_string(&r).unwrap().contains("SECRET"));
        assert!(parse(html, &conf.repeat(2)).unwrap().rows[0]
            .alias
            .is_none());
        assert!(parse(html, "").unwrap().rows[0].alias.is_none());
        assert!(parse("invalid", "").is_err());
    }
    #[test]
    #[ignore = "Local inventory smoke test, never contacts any device"]
    fn local_inventory() {
        let home = dirs::home_dir().unwrap();
        let r = parse(
            &text(&home.join("Documents/ChatGPT/настройки маков/Реестр Mac.html")).unwrap(),
            &text(&home.join(".ssh/config")).unwrap(),
        )
        .unwrap();
        let alias = std::env::var("FF_REGISTRY_TEST_ALIAS").unwrap();
        assert_eq!(
            r.rows
                .iter()
                .filter(|item| item.alias.as_ref() == Some(&alias))
                .count(),
            1
        );
        println!("{} local registry rows, one matched alias", r.rows.len());
    }
}
