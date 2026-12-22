//! Physical cabinet and placement in millimetres. Never a DSP delay.
use crate::project::ProjectFile;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    #[serde(skip_serializing_if = "Option::is_none")]
    side: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    in_wall: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    datum: Option<Datum>,
    #[serde(skip_serializing_if = "Option::is_none")]
    other: Option<Box<Geometry>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    photo: Option<crate::project_inputs::Photo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_jpeg: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    width_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    height_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mic: Option<Mic>,
    drivers: Vec<Driver>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Datum {
    #[serde(skip_serializing_if = "Option::is_none")]
    row: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    floor_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    corner_mm: Option<Mic>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Mic {
    x_mm: f64,
    y_mm: f64,
    z_mm: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Recommendation {
    hp: f64,
    slope: u8,
    source: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    maker: String,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    variant: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diameter_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    protection: Option<Recommendation>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Driver {
    #[serde(skip_serializing_if = "Option::is_none")]
    unit: Option<Model>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diameter_custom: Option<bool>,
    band_id: String,
    x_mm: f64,
    y_mm: f64,
    z_mm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    diameter_mm: Option<f64>,
}

pub fn validate(p: &ProjectFile) -> Result<(), String> {
    let Some(g) = &p.geometry else { return Ok(()) };
    if let Some(other) = &g.other {
        if g.side.is_none() || other.side.is_none() || g.side == other.side || other.other.is_some()
        {
            return Err("Invalid second speaker".into());
        }
        validate_side(other, p)?;
    }
    validate_side(g, p)
}

fn validate_side(g: &Geometry, p: &ProjectFile) -> Result<(), String> {
    let max = 100000.;
    let positive = |n: f64| n > 0. && n <= max;
    let dims = [g.width_mm, g.height_mm, g.depth_mm];
    if let Some(photo) = &g.photo {
        if p.version < 6 || g.width_mm.is_none() || g.height_mm.is_none() {
            return Err("A calibrated photo needs width, height and Studio v6".into());
        }
        photo.validate()?;
    }
    if let Some(image) = &g.reference_jpeg {
        if p.version < 11 {
            return Err("Reference photo requires v11".into());
        }
        crate::project_inputs::validate_jpeg(image)?;
    }
    let wall = g.in_wall.unwrap_or(false);
    let relative = g.datum.is_some();
    let datum = g.datum.as_ref();
    let floor = datum.and_then(|a| a.floor_mm);
    let corner = datum.and_then(|a| a.corner_mm.as_ref());
    let framed = !wall && (!relative || corner.is_some());
    let valid_xy = |x: f64, y: f64| {
        if framed {
            (0. ..=g.width_mm.unwrap_or(max)).contains(&x)
                && (0. ..=g.height_mm.unwrap_or(max)).contains(&y)
        } else {
            x.abs() <= max && y.abs() <= max
        }
    };
    if (p.version < 10
        && (g.in_wall.is_some() || relative || g.side.is_some() || g.other.is_some()))
        || !matches!(g.side.as_deref(), None | Some("L" | "R"))
        || (relative && g.photo.is_some() && corner.is_none())
        || corner.is_some_and(|c| !valid_xy(c.x_mm, c.y_mm) || c.z_mm.abs() > max)
        || floor.is_some_and(|v| !positive(v))
    {
        return Err("Invalid speaker origin, floor or version".into());
    }
    if let Some(i) = datum.and_then(|a| a.row) {
        if !g
            .drivers
            .get(i)
            .is_some_and(|d| [d.x_mm, d.y_mm, d.z_mm] == [0.; 3])
        {
            return Err("Reference driver must be at the origin".into());
        }
    }
    if !(5..=11).contains(&p.version)
        || g.drivers.len() > 64
        || (!wall
            && !relative
            && g.reference_jpeg.is_none()
            && g.drivers.is_empty()
            && g.mic.is_none()
            && dims.iter().all(Option::is_none))
        || dims.into_iter().flatten().any(|v| !positive(v))
    {
        return Err("Invalid cabinet dimensions or project format (Studio v5–v11)".into());
    }
    if let Some(m) = &g.mic {
        if !(m.x_mm.abs() <= max
            && m.y_mm.abs() <= max
            && positive(m.z_mm)
            && floor.is_none_or(|h| m.y_mm <= h))
        {
            return Err("Invalid microphone position".into());
        }
    }
    for d in &g.drivers {
        if let Some(u) = &d.unit {
            let text = |s: &str, n: usize| {
                !s.trim().is_empty() && s.chars().count() <= n && !s.chars().any(char::is_control)
            };
            if p.version < 11
                || !text(&u.maker, 120)
                || !text(&u.model, 120)
                || u.variant.as_ref().is_some_and(|s| !text(s, 120))
                || !u.diameter_mm.is_none_or(positive)
                || (!d.diameter_custom.unwrap_or(false) && d.diameter_mm != u.diameter_mm)
                || u.protection.as_ref().is_some_and(|r| {
                    !(5.0..=40000.0).contains(&r.hp)
                        || !matches!(r.slope, 12 | 24 | 48)
                        || !text(&r.source, 240)
                })
            {
                return Err("Invalid driver model or protection recommendation".into());
            }
        } else if d.diameter_custom.is_some() {
            return Err("Missing driver model".into());
        }

        if !(p.bands.iter().filter(|b| b.id == d.band_id).count() == 1
            && d.x_mm.abs() <= max
            && d.y_mm.abs() <= max
            && valid_xy(
                d.x_mm + corner.map_or(0., |c| c.x_mm),
                d.y_mm + corner.map_or(0., |c| c.y_mm),
            )
            && (d.z_mm + corner.map_or(0., |c| c.z_mm)).abs() <= max
            && floor.is_none_or(|h| d.y_mm <= h)
            && d.z_mm.abs() <= max
            && d.diameter_mm.is_none_or(positive))
        {
            return Err("Invalid driver centre or band ID".into());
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
        let id = &v["bands"][0]["id"];
        let geometry = json!({"width_mm":400,"height_mm":900,"depth_mm":220,
            "mic":{"x_mm":200,"y_mm":200,"z_mm":1000},
            "drivers":[{"band_id":id,"x_mm":200,"y_mm":420,"z_mm":0,"diameter_mm":180},
                       {"band_id":id,"x_mm":200,"y_mm":730,"z_mm":-10}]});
        v["geometry"] = geometry;
        v["version"] = json!(5);
        v
    }
    #[test]
    fn two_drivers_in_one_band_round_trip() {
        let p: ProjectFile = serde_json::from_value(fixture()).unwrap();
        crate::project::validate_project(&p).unwrap();
        let saved = serde_json::to_value(p).unwrap();
        assert_eq!(saved["geometry"]["drivers"][1]["z_mm"], -10.);
        assert_eq!(saved["geometry"]["mic"]["z_mm"], 1000.);
        let p: ProjectFile = serde_json::from_value(saved).unwrap();
        validate(&p).unwrap();
    }
    #[test]
    fn wall_both_sides_and_floor_round_trip() {
        let mut v = fixture();
        v["version"] = json!(10);
        let id = v["bands"][0]["id"].clone();
        let side = json!({"in_wall":true,"side":"R","datum":{"row":0,"floor_mm":1060},
            "drivers":[{"band_id":id,"x_mm":0,"y_mm":0,"z_mm":0},
                       {"band_id":id,"x_mm":-120,"y_mm":-250,"z_mm":-8}],
            "mic":{"x_mm":-200,"y_mm":100,"z_mm":1330}});
        v["geometry"] = side.clone();
        v["geometry"]["other"] = side;
        v["geometry"]["other"]["side"] = json!("L");
        let p: ProjectFile = serde_json::from_value(v.clone()).unwrap();
        crate::project::validate_project(&p).unwrap();
        let out = serde_json::to_value(&p).unwrap();
        assert_eq!(out["geometry"]["other"]["drivers"][1]["x_mm"], -120.);
        assert_eq!(out["geometry"]["datum"]["floor_mm"], 1060.);
        for (ptr, bad) in [
            ("/version", json!(9)),
            ("/geometry/other/side", json!("R")),
            ("/geometry/datum/row", json!(1)),
            ("/geometry/other/datum/row", json!(8)),
            ("/geometry/datum/floor_mm", json!(-1)),
            ("/geometry/mic/y_mm", json!(1061)),
        ] {
            let mut trial = v.clone();
            *trial.pointer_mut(ptr).unwrap() = bad;
            let p: ProjectFile = serde_json::from_value(trial).unwrap();
            assert!(validate(&p).is_err(), "{ptr}");
        }
    }
    #[test]
    fn wall_model_roundtrip() {
        let mut v = fixture();
        v["version"] = json!(11);
        let id = v["bands"][0]["id"].clone();
        v["geometry"] = json!({"in_wall":true,"side":"L","datum":{"row":0,"floor_mm":1110},
           "reference_jpeg":"/9j/2Q==","drivers":[{"band_id":id,"x_mm":0,"y_mm":0,"z_mm":0,"diameter_mm":105,
            "unit":{"maker":"Test","model":"T","variant":"8","diameter_mm":105,"protection":{"hp":3000,"slope":24,"source":"fixture"}}}]});
        let p: ProjectFile = serde_json::from_value(v.clone()).unwrap();
        crate::project::validate_project(&p).unwrap();
        let data = serde_json::to_value(&p).unwrap();
        assert_eq!(data["geometry"]["drivers"][0]["unit"]["model"], "T");
        assert_eq!(data["geometry"]["reference_jpeg"], "/9j/2Q==");
        v["geometry"]["drivers"][0]["unit"]["protection"]["source"] = json!("");
        let p: ProjectFile = serde_json::from_value(v).unwrap();
        assert!(validate(&p).is_err());
    }
    #[test]
    fn malformed_layout_is_rejected() {
        for (ptr, bad) in [
            ("/version", json!(4)),
            ("/geometry/width_mm", json!(0)),
            ("/geometry/drivers/0/band_id", json!("wrong")),
            ("/geometry/drivers/0/x_mm", json!(401)),
            ("/geometry/drivers/0/diameter_mm", json!(-1)),
            ("/geometry/mic/z_mm", json!(0)),
        ] {
            let mut v = fixture();
            *v.pointer_mut(ptr).unwrap() = bad;
            let p: ProjectFile = serde_json::from_value(v).unwrap();
            assert!(crate::project::validate_project(&p).is_err(), "{ptr}");
        }
    }
}
