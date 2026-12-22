// Local HQPlayer Desktop. Never replace the playlist or change the matrix, gain or repeat mode.
use super::*;
use quick_xml::{events::Event, Reader};
use std::{collections::BTreeMap, path::Path};
type Attrs = BTreeMap<String, String>;

fn xml(bytes: &[u8], tag: &str) -> Result<(Attrs, Vec<String>), String> {
    let mut r = Reader::from_reader(bytes);
    let mut root = None;
    let mut uris = Vec::new();
    loop {
        match r.read_event().map_err(|e| e.to_string())? {
            Event::Empty(e) | Event::Start(e) => {
                let mut attrs = Attrs::new();
                for a in e.attributes() {
                    let a = a.map_err(|e| e.to_string())?;
                    let k = std::str::from_utf8(a.key.as_ref())
                        .map_err(|_| "HQPlayer XML")?
                        .to_owned();
                    let v = a.unescape_value().map_err(|e| e.to_string())?.into_owned();
                    if k == "uri" || k == "path" {
                        uris.push(v.clone())
                    }
                    attrs.insert(k, v);
                }
                if tag == "PlaylistGet" {
                    if root.is_none() {
                        if attrs.get("result").is_some_and(|v| v != "OK") || !uris.is_empty() {
                            return Err("HQPlayer PlaylistGet".into());
                        }
                    } else if !matches!(e.name().as_ref(), b"PlaylistItem" | b"Item")
                        || attrs.contains_key("uri") == attrs.contains_key("path")
                    {
                        return Err("Invalid HQPlayer playlist item".into());
                    }
                }
                if root.is_none() {
                    if e.name().as_ref() != tag.as_bytes() {
                        return Err("HQPlayer XML tag".into());
                    }
                    root = Some(attrs);
                }
            }
            Event::Eof => break,
            _ => (),
        }
    }
    Ok((root.ok_or("HQPlayer XML")?, uris))
}
fn call(tag: &str) -> Result<(Attrs, Vec<String>), String> {
    let wait = Duration::from_secs(2);
    let mut s = TcpStream::connect_timeout(&SocketAddr::from((Ipv4Addr::LOCALHOST, 4321)), wait)
        .map_err(|_| "HQPlayer · 127.0.0.1:4321")?;
    s.set_write_timeout(Some(wait)).map_err(|e| e.to_string())?;
    let arg = if tag == "PlaylistGet" {
        r#" picture="0""#
    } else {
        ""
    };
    writeln!(s, "<?xml version=\"1.0\" encoding=\"utf-8\"?><{tag}{arg}/>")
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    let mut b = [0; 4096];
    let deadline = Instant::now() + wait;
    while bytes.len() < 262144 {
        s.set_read_timeout(Some(deadline.saturating_duration_since(Instant::now())))
            .map_err(|e| e.to_string())?;
        let n = s.read(&mut b).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        bytes.extend_from_slice(&b[..n]);
        if bytes.contains(&b'\n') {
            break;
        }
    }
    if bytes.len() >= 262144
        || !bytes.ends_with(b">\n") && !bytes.ends_with(b">\r\n") && !bytes.ends_with(b">")
    {
        return Err("HQPlayer XML size".into());
    }
    xml(&bytes, tag)
}
fn same_wav(file: &str, uris: &[String]) -> bool {
    let [uri] = uris else { return false };
    let p = Path::new(file);
    p.is_absolute()
        && file.to_lowercase().ends_with(".wav")
        && (uri == file
            || url::Url::parse(uri)
                .ok()
                .and_then(|u| u.to_file_path().ok())
                .as_deref()
                == Some(p))
}
pub(super) fn check(file: &str) -> Result<Value, String> {
    let (s, _) = call("Status")?;
    let (state, _) = call("State")?;
    let has = |k: &str, v: &str| s.get(k).is_some_and(|x| x == v);
    let items = call("PlaylistGet")?.1;
    let matched = has("state", "0")
        && has("repeat", "0")
        && has("random", "0")
        && has("queued", "0")
        && state.get("state").is_some_and(|v| v == "0")
        && same_wav(file, &items)
        && Path::new(file).is_file();
    Ok(
        json!({"matched":matched,"tracks":items.len().to_string(),"volume":state.get("volume"),
        "matrix":state.get("matrix_profile"),"serial":s.get("transport_serial"),"track":s.get("track_serial")}),
    )
}
pub(super) fn transport(play: bool) -> Result<(), String> {
    let (m, _) = call(if play { "Play" } else { "Stop" })?;
    if m.get("result").is_some_and(|v| v == "OK") {
        Ok(())
    } else {
        Err("HQPlayer · проверьте воспроизведение".into())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_one_identical_local_wav() {
        let b = br#"<PlaylistGet album=""><Item uri="file:///tmp/a%20%26%20b.wav"/></PlaylistGet>"#;
        let (_, mut uris) = xml(b, "PlaylistGet").unwrap();
        assert!(same_wav("/tmp/a & b.wav", &uris));
        assert!(!same_wav("/other/a & b.wav", &uris));
        uris.push("malformed".into());
        assert!(!same_wav("/tmp/a & b.wav", &uris));
        assert!(!same_wav(
            "/tmp/a.wav",
            &["https://example.org/tmp/a.wav".into()]
        ));
        assert!(xml(b, "Status").is_err());
        assert!(xml(
            br#"<PlaylistGet><PlaylistItem uri="/test.wav"/><PlaylistItem/></PlaylistGet>"#,
            "PlaylistGet"
        )
        .is_err());
    }
}
