//! Loopback-only REW integration. IPC exposes named operations, never URLs or raw commands.
pub mod capture;
mod hqp;
use crate::io::{Measurement, MeasurementMetadata};
use base64::{engine::general_purpose::STANDARD, Engine};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpStream},
    time::{Duration, Instant},
};

const MAX_BYTES: usize = 32 * 1024 * 1024;
const MAX_POINTS: usize = 262144;
fn uuid_ok(s: &str) -> bool {
    s.len() == 36
        && s.bytes().enumerate().all(|(i, c)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                c == b'-'
            } else {
                c.is_ascii_hexdigit()
            }
        })
}
fn io_error(e: std::io::Error) -> String {
    format!("REW API · {e}")
}
fn decode_http(raw: &[u8]) -> Result<Value, String> {
    parse_http(raw, false)
}
fn parse_http(raw: &[u8], post: bool) -> Result<Value, String> {
    let i = raw
        .windows(4)
        .position(|x| x == b"\r\n\r\n")
        .ok_or("REW: invalid HTTP reply")?;
    let head = std::str::from_utf8(&raw[..i]).map_err(|_| "REW: invalid HTTP header")?;
    let status = head
        .lines()
        .next()
        .and_then(|s| s.split_whitespace().nth(1))
        .unwrap_or("");
    if status != "200" && !(post && status == "202") {
        return Err(format!("REW API · HTTP {status}"));
    }
    let body = &raw[i + 4..];
    let mut gzip = false;
    for line in head.lines().skip(1) {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        match k.to_ascii_lowercase().as_str() {
            "content-encoding" if v.trim().eq_ignore_ascii_case("gzip") => gzip = true,
            "content-encoding" if !v.trim().eq_ignore_ascii_case("identity") => {
                return Err("Unsupported REW HTTP encoding".into())
            }
            "transfer-encoding" => {
                return Err("Unexpected transfer encoding in REW HTTP/1.0 reply".into())
            }
            "content-length" if v.trim().parse::<usize>().ok() != Some(body.len()) => {
                return Err("Incomplete REW reply".into())
            }
            _ => (),
        }
    }
    let mut decoded = vec![];
    let bytes = if gzip {
        GzDecoder::new(body)
            .take((MAX_BYTES + 1) as u64)
            .read_to_end(&mut decoded)
            .map_err(io_error)?;
        if decoded.len() > MAX_BYTES {
            return Err("REW data too large".into());
        }
        &decoded[..]
    } else {
        body
    };
    if post && bytes.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(bytes).map_err(|_| "REW: expected a JSON response".into())
}

// REW's Jetty supports HTTP/1.0 with close-delimited bodies and gzip.
// No proxy resolution, redirects or authentication.
fn get(port: u16, path: &str) -> Result<Value, String> {
    request(port, path, None)
}
fn request(port: u16, path: &str, body: Option<&Value>) -> Result<Value, String> {
    if port < 1024 {
        return Err("REW port 1024–65535".into());
    }
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut conn = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
        .map_err(|_| format!("REW 127.0.0.1:{port} · Preferences → API → Start API server"))?;
    conn.set_write_timeout(Some(Duration::from_secs(2)))
        .map_err(io_error)?;
    let (method, extra, payload) = match body {
        Some(data) => {
            let text = data.to_string();
            (
                "POST",
                format!(
                    "Content-Type: application/json\r\nContent-Length: {}\r\n",
                    text.len()
                ),
                text,
            )
        }
        None => ("GET", String::new(), String::new()),
    };
    write!(conn,"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json\r\nAccept-Encoding: gzip\r\n{extra}Connection: close\r\n\r\n{payload}").map_err(io_error)?;
    let deadline = Instant::now() + Duration::from_secs(12);
    let mut raw = vec![];
    let mut buf = [0; 32768];
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("REW timeout".into());
        }
        conn.set_read_timeout(Some(left)).map_err(io_error)?;
        let n = conn.read(&mut buf).map_err(io_error)?;
        if n == 0 {
            break;
        }
        if raw.len() + n > MAX_BYTES {
            return Err("REW reply too large".into());
        }
        raw.extend_from_slice(&buf[..n]);
    }
    if body.is_some() {
        parse_http(&raw, true)
    } else {
        decode_http(&raw)
    }
}
fn extract(x: &Value, keys: &[&str]) -> Value {
    let mut out = json!({});
    for &k in keys {
        if let Some(v) = x.get(k) {
            if v.is_number() || v.is_boolean() || v.as_str().is_some_and(|s| s.len() <= 1024) {
                out[k] = v.clone()
            }
        }
    }
    out
}
fn info(x: &Value) -> Result<Value, String> {
    if !uuid_ok(x["uuid"].as_str().unwrap_or("")) {
        return Err("Missing REW measurement UUID".into());
    }
    let mut obj = extract(
        x,
        &[
            "uuid",
            "title",
            "date",
            "groupName",
            "groupID",
            "startFreq",
            "endFreq",
            "inverted",
            "isImpedance",
            "sampleRate",
            "rewVersion",
            "timingReference",
            "delay",
            "timingOffset",
            "timingRefTime",
            "splOffsetdB",
            "alignSPLOffsetdB",
            "cumulativeIRShiftSeconds",
            "clockAdjustmentPPM",
            "timeOfIRStartSeconds",
            "timeOfIRPeakSeconds",
        ],
    );
    if obj["title"].as_str().is_none_or(|s| s.trim().is_empty()) {
        obj["title"] = obj["uuid"].clone()
    }
    Ok(obj)
}
fn version(port: u16) -> Result<String, String> {
    let v = get(port, "/version")?;
    let s = v["message"]
        .as_str()
        .filter(|s| s.contains("API") && s.len() < 160)
        .ok_or("Not a REW API endpoint")?;
    Ok(s.into())
}
pub fn list(port: u16) -> Result<Value, String> {
    let version = version(port)?;
    let data = get(port, "/measurements")?;
    let rows = data.as_object().ok_or("Invalid REW measurement list")?;
    if rows.len() > 1000 {
        return Err("Too many REW measurements".into());
    }
    let mut items = rows
        .iter()
        .map(|(i, x)| {
            let mut o = info(x)?;
            o["index"] = json!(i.parse::<usize>().unwrap_or(0));
            Ok(o)
        })
        .collect::<Result<Vec<Value>, String>>()?;
    items.sort_by_key(|v| v["index"].as_u64());
    Ok(json!({"version":version,"port":port,"measurements":items}))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trace {
    pub uuid: String,
    pub role: String,
    pub distance_cm: Option<f64>,
    pub low: Option<f64>,
    pub high: Option<f64>,
    pub info: Value,
    pub ir: Value,
    pub measurement: Measurement,
}
fn floats(s: &str) -> Result<Vec<f64>, String> {
    let bytes = STANDARD.decode(s).map_err(|_| "Invalid REW base64")?;
    if bytes.len() % 4 != 0 || bytes.len() < 32 || bytes.len() > 4 * MAX_POINTS {
        return Err("REW: expected 8–262144 samples".into());
    }
    bytes
        .chunks_exact(4)
        .map(|v| {
            let f = f32::from_be_bytes(v.try_into().unwrap()) as f64;
            if f.is_finite() {
                Ok(f)
            } else {
                Err("REW: non-finite response data".into())
            }
        })
        .collect()
}
fn response(x: &Value, meta: &Value, ir: &Value) -> Result<Measurement, String> {
    let unit = x["unit"].as_str().unwrap_or("");
    if !matches!(unit, "SPL" | "dB SPL" | "dBSPL") || meta["isImpedance"] == true {
        return Err("REW: select an acoustic SPL measurement".into());
    }
    let start = x["startFreq"].as_f64().ok_or("REW: missing startFreq")?;
    let step = x["freqStep"].as_f64().unwrap_or(0.);
    let ppo = x["ppo"].as_f64().unwrap_or(0.);
    let mut magnitude = floats(x["magnitude"].as_str().ok_or("Missing REW magnitude")?)?;
    let mut phase = x["phase"]
        .as_str()
        .filter(|x| !x.is_empty())
        .map(floats)
        .transpose()?;
    if phase.as_ref().is_some_and(|p| p.len() != magnitude.len()) {
        return Err("REW phase length mismatch".into());
    }
    let mut freq: Vec<_> = (0..magnitude.len())
        .map(|i| {
            if ppo > 0. {
                start * 2f64.powf(i as f64 / ppo)
            } else {
                start + i as f64 * step
            }
        })
        .collect();
    if start == 0. && ppo <= 0. {
        freq.remove(0);
        magnitude.remove(0);
        if let Some(p) = phase.as_mut() {
            p.remove(0);
        }
    }
    let sample_rate = ir["sampleRate"]
        .as_f64()
        .or_else(|| meta["sampleRate"].as_f64())
        .filter(|v| *v > 0.);
    let name = meta["title"]
        .as_str()
        .unwrap_or("REW")
        .chars()
        .take(120)
        .collect();
    Ok(Measurement {
        name,
        source_path: None,
        sample_rate,
        freq,
        magnitude,
        phase,
        metadata: MeasurementMetadata {
            date: meta["date"].as_str().map(String::from),
            ..Default::default()
        },
    })
}
impl Trace {
    fn validate(&self) -> Result<(), String> {
        let m = &self.measurement;
        let n = m.freq.len();
        if !uuid_ok(&self.uuid)
            || self.info["uuid"] != self.uuid
            || !self.ir.is_object()
            || !matches!(self.role.as_str(), "primary" | "support" | "stored")
            || m.source_path.is_some()
            || !(8..=MAX_POINTS).contains(&n)
            || m.magnitude.len() != n
            || m.phase.as_ref().is_some_and(|p| p.len() != n)
            || m.freq[0] <= 0.
            || m.freq.windows(2).any(|x| x[0] >= x[1])
            || !m
                .freq
                .iter()
                .chain(&m.magnitude)
                .chain(m.phase.iter().flatten())
                .all(|f| f.is_finite())
            || self.distance_cm.is_some_and(|d| !(d > 0. && d <= 10000.))
            || self.low.unwrap_or(m.freq[0]).max(m.freq[0])
                >= self.high.unwrap_or(m.freq[n - 1]).min(m.freq[n - 1])
        {
            return Err("Invalid REW trace or usable range".into());
        }
        Ok(())
    }
}
pub fn validate_band(b: &crate::project::BandData, version: u32) -> Result<(), String> {
    if b.rew.is_empty() {
        return Ok(());
    }
    let primary = b.rew.iter().filter(|x| x.role == "primary").count();
    if !(4..=11).contains(&version)
        || b.rew.len() > 9
        || primary > 1
        || b.rew.iter().filter(|x| x.role == "support").count() > 8
        || (primary == 1 && (b.measurement_file.is_some() || b.settings.is_none()))
        || (primary == 0 && b.measurement_file.is_none() && b.measurement.is_none())
    {
        return Err("Invalid REW band / Studio v4–v11".into());
    }
    for (i, t) in b.rew.iter().enumerate() {
        t.validate()?;
        if b.rew[..i].iter().any(|x| x.uuid == t.uuid) {
            return Err("Duplicate REW UUID".into());
        }
        if t.role == "primary" {
            let removed = b.settings.as_ref().is_some_and(|s| s.delay_removed);
            if removed != b.measurement.is_some()
                || b.measurement.as_ref().is_some_and(|m| {
                    m.freq != t.measurement.freq
                        || m.magnitude != t.measurement.magnitude
                        || m.phase.is_none()
                })
            {
                return Err("REW primary does not match project data".into());
            }
        }
    }
    Ok(())
}
pub fn fetch(port: u16, uuid: &str) -> Result<Trace, String> {
    if !uuid_ok(uuid) {
        return Err("Invalid REW UUID".into());
    }
    version(port)?;
    let path = format!("/measurements/{uuid}");
    let before = info(&get(port, &path)?)?;
    if before["uuid"] != uuid {
        return Err("REW UUID changed".into());
    }
    let x = get(port, &format!("{path}/frequency-response?smoothing=None"))?;
    let mut ir = match get(port, &format!("{path}/impulse-response?windowed=false")) {
        Ok(v) => extract(
            &v,
            &[
                "sampleRate",
                "startTime",
                "sampleInterval",
                "timingReference",
                "timingRefTime",
                "timingOffset",
                "delay",
            ],
        ),
        Err(e) if e.starts_with("REW API · HTTP 4") => json!({}),
        Err(e) => return Err(e),
    };
    let mut meta = info(&get(port, &path)?)?;
    if meta != before {
        return Err("REW measurement changed during import".into());
    }
    ir["available"] = json!(ir.get("startTime").is_some());
    meta["smoothing"] = x["smoothing"].clone();
    let measurement = response(&x, &meta, &ir)?;
    let t = Trace {
        uuid: uuid.into(),
        role: "stored".into(),
        distance_cm: None,
        low: None,
        high: None,
        info: meta,
        ir,
        measurement,
    };
    t.validate()?;
    Ok(t)
}
#[tauri::command]
pub async fn rew_list(port: u16) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || list(port))
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
pub async fn rew_trace(port: u16, uuid: String) -> Result<Trace, String> {
    tauri::async_runtime::spawn_blocking(move || fetch(port, &uuid))
        .await
        .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    fn encoded(xs: &[f32]) -> String {
        STANDARD.encode(xs.iter().flat_map(|f| f.to_be_bytes()).collect::<Vec<_>>())
    }
    fn response_fixture() -> Value {
        json!({"unit":"SPL","freqStep":1.25,"startFreq":0.0,"magnitude":encoded(&[82.;9]),
   "phase":encoded(&[0.,-90.,-179.,179.,1.,0.,2.,3.,4.])})
    }
    #[test]
    fn native_phase_grid_and_time_are_preserved() {
        let meta =
            json!({"title":"HF","timeOfIRPeakSeconds":0.0012,"cumulativeIRShiftSeconds":-0.004});
        let ir = json!({"sampleRate":48000,"startTime":-0.08,"timingReference":"Acoustic"});
        let mut x = response_fixture();
        let m = response(&x, &meta, &ir).unwrap();
        assert_eq!(m.freq[0], 1.25);
        assert_eq!(m.freq.len(), 8);
        assert_eq!(m.sample_rate, Some(48000.));
        assert_eq!(m.phase.unwrap()[..3], [-90., -179., 179.]);
        x["startFreq"] = json!(20);
        x["ppo"] = json!(4);
        x["phase"] = Value::Null;
        let m = response(&x, &meta, &json!({})).unwrap();
        assert_eq!(m.freq[4], 40.);
        assert!(m.phase.is_none() && m.sample_rate.is_none());
    }
    #[test]
    fn rejects_bad_responses_and_path_injection() {
        assert!(!uuid_ok("../../measurements/3?frequency-response"));
        assert!(uuid_ok("00112233-4455-6677-8899-aabbccddeeff"));
        assert!(floats(&encoded(&[f32::NAN; 8])).is_err());
        let mut x = response_fixture();
        x["unit"] = json!("Ohms");
        assert!(response(&x, &json!({}), &json!({})).is_err());
        x["unit"] = json!("SPL");
        x["phase"] = json!(encoded(&[1.; 8]));
        assert!(response(&x, &json!({}), &json!({})).is_err());
    }
    #[test]
    fn read_gzip_and_reject_redirects_and_truncation() {
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        z.write_all(br#"{"version":5}"#).unwrap();
        let mut b = b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n".to_vec();
        b.extend(z.finish().unwrap());
        assert_eq!(decode_http(&b).unwrap()["version"], 5);
        b.pop();
        assert!(decode_http(&b).is_err());
        assert!(decode_http(b"HTTP/1.1 302 Found\r\n\r\n{}").is_err());
        assert!(decode_http(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n{}").is_err());
    }
    #[test]
    fn v4_roundtrip_does_not_depend_on_rew() {
        let mut p: Value =
            serde_json::from_str(include_str!("../tests/fixtures/ts_project_contract.json"))
                .unwrap();
        let uuid = "00112233-4455-6677-8899-aabbccddeeff";
        let m = response(&response_fixture(), &json!({"title":"A"}), &json!({})).unwrap();
        let tr = json!({"role":"primary","uuid":uuid,"info":{"uuid":uuid,"title":"A","timeOfIRPeakSeconds":0.001},"ir":{"startTime":-0.08,"timingReference":"Acoustic"},"measurement":m});
        let mut aux = tr.clone();
        aux["uuid"] = json!("10112233-4455-6677-8899-aabbccddeeff");
        aux["info"]["uuid"] = aux["uuid"].clone();
        aux["role"] = json!("support");
        let row = &mut p["bands"][0];
        row["measurement"] = Value::Null;
        row["measurement_file"] = Value::Null;
        row["settings"] = json!({"smoothing":"off","delay_removed":false});
        row["rew"] = json!([tr, aux]);
        p["version"] = json!(4);
        let file: crate::project::ProjectFile = serde_json::from_value(p).unwrap();
        crate::project::validate_project(&file).unwrap();
        let mut reread: crate::project::ProjectFile =
            serde_json::from_slice(&serde_json::to_vec(&file).unwrap()).unwrap();
        crate::project::validate_project(&reread).unwrap();
        assert_eq!(reread.bands[0].rew.len(), 2);
        assert_eq!(reread.bands[0].rew[0].measurement.phase, m.phase);
        assert_eq!(reread.bands[0].rew[1].ir["startTime"], -0.08);
        reread.version = 5;
        crate::project::validate_project(&reread).unwrap();
        reread.version = 3;
        assert!(crate::project::validate_project(&reread).is_err());
        reread.version = 4;
        reread.bands[0].rew[1].role = "primary".into();
        assert!(crate::project::validate_project(&reread).is_err());
    }
}
