//! Offline project attachments. Photo and simulated directivity are never
//! promoted to an acoustic measurement or passed to the DSP pipeline.
use crate::project::ProjectFile;
use base64::{engine::general_purpose::STANDARD, Engine};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Photo {
    jpeg: String,
    // Normalized image coordinates, top left first, clockwise.
    corners: [[f64; 2]; 4],
}
pub(crate) fn validate_jpeg(jpeg: &str) -> Result<(), String> {
    if jpeg.len() > 3_000_000 {
        return Err("Photo too large".into());
    }
    let data = STANDARD.decode(jpeg).map_err(|_| "Invalid photo data")?;
    if !data.starts_with(&[0xff, 0xd8, 0xff]) || !data.ends_with(&[0xff, 0xd9]) {
        return Err("Expected JPEG".into());
    }
    Ok(())
}
impl Photo {
    pub fn validate(&self) -> Result<(), String> {
        validate_jpeg(&self.jpeg)?;
        let p = self.corners;
        for i in 0..4 {
            let [a, b, c] = [p[i], p[(i + 1) % 4], p[(i + 2) % 4]];
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if !a.iter().all(|v| (0.0..=1.0).contains(v)) || cross <= 0.0001 {
                return Err("Invalid front baffle corners".into());
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Bem {
    name: String,
    series: String,
    plane: String,
    reference: String,
    frequencies_hz: Vec<f64>,
    angles_deg: Vec<f64>,
    // Angle-major blocks, with frequency increasing within each block.
    db: Vec<f64>,
    phase_deg: Vec<f64>,
}
fn ordered(values: &[f64], min: f64, max: f64) -> bool {
    values.iter().all(|v| (min..=max).contains(v)) && values.windows(2).all(|p| p[1] > p[0])
}
fn safe_label(s: &str) -> bool {
    !s.trim().is_empty()
        && s.chars().count() <= 160
        && !s.contains(['/', '\\'])
        && !s.chars().any(char::is_control)
}
pub fn validate(p: &ProjectFile) -> Result<(), String> {
    for b in &p.bands {
        let Some(m) = &b.bem else { continue };
        let n = m.frequencies_hz.len().saturating_mul(m.angles_deg.len());
        if p.version < 6
            || !safe_label(&m.name)
            || !safe_label(&m.series)
            || !matches!(
                m.plane.as_str(),
                "unknown" | "horizontal" | "vertical" | "axisymmetric"
            )
            || !matches!(
                m.reference.as_str(),
                "unknown" | "relative_axis" | "absolute"
            )
            || !(2..=262144).contains(&n)
            || m.frequencies_hz.len() < 2
            || m.angles_deg.len() > 1441
            || !ordered(&m.frequencies_hz, 0.000001, 10000000.)
            || !ordered(&m.angles_deg, -180., 180.)
            || m.db.len() != n
            || m.phase_deg.len() != n
            || !m.db.iter().all(|v| v.abs() <= 1000.)
            || !m.phase_deg.iter().all(|v| v.abs() <= 1e9)
        {
            return Err("Invalid BEM data or project version".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    fn fixture() -> Value {
        let mut v: Value =
            serde_json::from_str(include_str!("../tests/fixtures/ts_project_contract.json"))
                .unwrap();
        v["version"] = json!(6);
        v["geometry"] = json!({"width_mm":300,"height_mm":500,"drivers":[],"photo":{
            "jpeg":STANDARD.encode([255u8,216,255,224,255,217]),
            "corners":[[0,0],[1,0],[1,1],[0,1]]}});
        v["bands"][0]["bem"] = json!({"name":"example.csv","series":"P","plane":"vertical",
            "reference":"relative_axis","angles_deg":[0,30],"frequencies_hz":[400,600],
            "db":[0,0,-1,-2],"phase_deg":[0,0,-20,-40]});
        v
    }
    #[test]
    fn attachments_survive_a_roundtrip() {
        let p: ProjectFile = serde_json::from_value(fixture()).unwrap();
        crate::project::validate_project(&p).unwrap();
        let r = serde_json::to_value(p).unwrap();
        assert_eq!(r["bands"][0]["bem"]["phase_deg"][3], -40.);
        assert_eq!(r["geometry"]["photo"]["corners"][2][0], 1.);
    }
    #[test]
    fn rejects_ragged_or_invalid_attachments() {
        for (path, bad) in [
            ("/version", json!(5)),
            ("/geometry/photo/corners/2", json!([0, 0])),
            ("/geometry/photo/jpeg", json!("not data")),
            ("/bands/0/bem/db", json!([0])),
            ("/bands/0/bem/angles_deg", json!([0, 0])),
            ("/bands/0/bem/series", json!("../bad")),
        ] {
            let mut v = fixture();
            *v.pointer_mut(path).unwrap() = bad;
            let p: ProjectFile = serde_json::from_value(v).unwrap();
            assert!(crate::project::validate_project(&p).is_err(), "{path}");
        }
    }
}
