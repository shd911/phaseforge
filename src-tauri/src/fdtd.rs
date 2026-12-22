//! Low frequency rectangular-room diagnostic. No audio I/O or filter edits.
//! Nodal pressure, centred differences (7-point Laplacian). Each face has a
//! locally reacting, frequency-independent admittance. Coordinates are metres.
use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

const C: f64 = 343.;
const SECONDS: f64 = 0.64;
type Point = [f64; 3];
type Result<T> = std::result::Result<T, String>;
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Room {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    links: Vec<BandSetup>,
    size: Point,
    source: Point,
    mic: Point,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    second: Option<Point>,
    // x-, x+, y-, y+, z-, z+; energy absorption at normal incidence.
    alpha: [f64; 6],
    limit_hz: u32,
}
#[derive(Serialize)]
pub struct Prediction {
    grid: [usize; 3],
    step_m: Point,
    dt_us: f64,
    seconds: f64,
    freq: Vec<f64>,
    a: Vec<f64>,
    b: Option<Vec<f64>>,
}
/// The enclosure is shared. Source and microphone coordinates are per band.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BandSetup {
    band_id: String,
    source: Point,
    mic: Point,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    second: Option<Point>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    a: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    b: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    repeat: Option<String>,
    threshold_db: f64,
}
struct Grid {
    n: [usize; 3],
    h: Point,
    dt: f64,
    steps: usize,
}
fn distance(a: Point, b: Point) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}
impl Room {
    pub fn validate(&self) -> Result<()> {
        self.grid().map(|_| ())
    }
    pub fn validate_project(&self, version: u32, ids: &[&str]) -> Result<()> {
        self.validate()?;
        if self.links.is_empty() {
            return Ok(());
        }
        if !(9..=11).contains(&version) || self.links.len() > ids.len() {
            return Err("Room trace links require Studio v9".into());
        }
        let mut seen = std::collections::HashSet::new();
        for link in &self.links {
            if !ids.contains(&link.band_id.as_str())
                || !seen.insert(&link.band_id)
                || ![0.5, 1., 2., 3.].contains(&link.threshold_db)
                || (link.b.is_some() && link.second.is_none())
                || ((link.b.is_some() || link.repeat.is_some()) && link.a.is_none())
            {
                return Err("Invalid room trace assignment".into());
            }
            let mut keys = std::collections::HashSet::new();
            for key in [&link.a, &link.b, &link.repeat].into_iter().flatten() {
                if key.trim().is_empty()
                    || key.len() > 160
                    || key.chars().any(char::is_control)
                    || !keys.insert(key)
                {
                    return Err("Invalid or duplicate room measurement ID".into());
                }
            }
            Room {
                source: link.source,
                mic: link.mic,
                second: link.second,
                links: vec![],
                ..self.clone()
            }
            .validate()?;
        }
        Ok(())
    }
    fn grid(&self) -> Result<Grid> {
        if !matches!(self.limit_hz, 120 | 200 | 300 | 400)
            || !self.size.iter().all(|x| (1.0..=30.).contains(x))
            || !self.alpha.iter().all(|x| (0.0..=1.).contains(x))
        {
            return Err("Проверьте размеры комнаты (1–30 м), поглощение (0–1) и частоту".into());
        }
        let n = self
            .size
            .map(|x| (x * 12. * self.limit_hz as f64 / C).ceil() as usize + 1);
        let h: Point = std::array::from_fn(|j| self.size[j] / (n[j] - 1) as f64);
        let dt = 0.98 / (C * h.iter().map(|x| 1. / (x * x)).sum::<f64>().sqrt());
        let steps = (SECONDS / dt).ceil() as usize;
        if n.iter().product::<usize>() > 2_400_000_000 / steps {
            return Err(
                "Слишком большая сетка для этого диапазона. Снизьте верхнюю частоту.".into(),
            );
        }
        let min_r = 2. * h.into_iter().fold(0., f64::max);
        for p in [Some(self.source), Some(self.mic), self.second]
            .into_iter()
            .flatten()
        {
            if !(0..3).all(|i| (0.0..=self.size[i]).contains(&p[i])) {
                return Err("Источник и микрофоны должны находиться внутри комнаты".into());
            }
        }
        if distance(self.source, self.mic) < min_r
            || self
                .second
                .is_some_and(|p| distance(self.source, p) < min_r)
        {
            return Err(format!("От источника до микрофона нужно минимум {min_r:.3} м. Для меньшей дистанции повысьте частоту сетки."));
        }
        if self.second.is_some_and(|p| distance(p, self.mic) < 0.001) {
            return Err("Для сравнения укажите две разные позиции микрофона".into());
        }
        Ok(Grid { n, h, dt, steps })
    }
}
impl Grid {
    // Adjoint trilinear injection / sampling. Boundary nodes represent half
    // a cell along each incident face. Weight the source by inverse volume.
    fn taps(&self, p: Point, source: bool) -> [(usize, f64); 8] {
        let stride = [1, self.n[0], self.n[0] * self.n[1]];
        std::array::from_fn(|k| {
            let (mut ix, mut w) = (0, 1.);
            for j in 0..3 {
                let u = (p[j] / self.h[j]).min((self.n[j] - 1) as f64);
                let lo = (u.floor() as usize).min(self.n[j] - 2);
                let bit = (k >> j) & 1;
                let delta = u - lo as f64;
                ix += (lo + bit) * stride[j];
                w *= if bit == 1 { delta } else { 1. - delta };
                if source && (lo + bit == 0 || lo + bit == self.n[j] - 1) {
                    w *= 2.;
                }
            }
            (ix, w)
        })
    }
}
fn response(room: &Room, g: &Grid) -> (Vec<f64>, Vec<f64>) {
    let [nx, ny, nz] = g.n;
    let xy = nx * ny;
    let count = xy * nz;
    let mut old = vec![0.; count];
    let mut now = old.clone();
    let lambda = g.h.map(|h| C * g.dt / h);
    let [x, y, z] = lambda.map(|q| q * q);
    let centre = 2. - 2. * (x + y + z);
    let adm = room.alpha.map(|a| {
        let r = (1. - a).sqrt();
        (1. - r) / (1. + r)
    });
    let src = g.taps(room.source, true);
    let a = g.taps(room.mic, false);
    let b = room.second.map(|p| g.taps(p, false));
    let sample = |v: &[f64], t: &[(usize, f64); 8]| t.iter().map(|&(i, w)| v[i] * w).sum::<f64>();
    let mut va = Vec::with_capacity(g.steps);
    let mut vb = Vec::with_capacity(g.steps);
    // Eliminate ghost nodes with d_n p = -beta/c d_t p. Each incident
    // surface doubles the inward neighbour and adds lambda*beta to damping.
    let mut faces = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if i > 0 && i + 1 < nx && j > 0 && j + 1 < ny && k > 0 && k + 1 < nz {
                    continue;
                }
                let c = i + j * nx + k * xy;
                let mut d = 0.;
                let mut nb = [0; 6];
                for t in 0..3 {
                    let s = [1, nx, xy][t];
                    let pos = [i, j, k][t];
                    nb[2 * t] = if pos == 0 {
                        d += lambda[t] * adm[2 * t];
                        c + s
                    } else {
                        c - s
                    };
                    nb[2 * t + 1] = if pos + 1 == g.n[t] {
                        d += lambda[t] * adm[2 * t + 1];
                        c - s
                    } else {
                        c + s
                    };
                }
                faces.push((c, nb, d));
            }
        }
    }
    for t in 0..g.steps {
        for k in 1..nz - 1 {
            for j in 1..ny - 1 {
                let base = k * xy + j * nx;
                for i in base + 1..base + nx - 1 {
                    old[i] = centre * now[i] - old[i]
                        + x * (now[i - 1] + now[i + 1])
                        + y * (now[i - nx] + now[i + nx])
                        + z * (now[i - xy] + now[i + xy]);
                }
            }
        }
        for &(i, [l, r, f, h, u, v], d) in &faces {
            old[i] = (centre * now[i] - (1. - d) * old[i]
                + x * (now[l] + now[r])
                + y * (now[f] + now[h])
                + z * (now[u] + now[v]))
                / (1. + d);
        }
        // Differenced unit pulse avoids exciting a drifting DC solution.
        if t < 2 {
            for &(i, w) in &src {
                let d = faces.iter().find(|f| f.0 == i).map_or(0., |f| f.2);
                old[i] += (if t == 0 { w } else { -w }) / (1. + d);
            }
        }
        va.push(sample(&old, &a));
        if let Some(ref taps) = b {
            vb.push(sample(&old, taps));
        }
        std::mem::swap(&mut now, &mut old);
    }
    (va, vb)
}
fn simulate(room: &Room) -> Result<Prediction> {
    let g = room.grid()?;
    let (a, b) = response(room, &g);
    let n = (4 * g.steps).next_power_of_two();
    let fft = FftPlanner::<f64>::new().plan_fft_forward(n);
    let df = 1. / (n as f64 * g.dt);
    let first = (20. / df).ceil() as usize;
    let last = (room.limit_hz as f64 / df).floor() as usize;
    let freq = (first..=last).map(|i| i as f64 * df).collect();
    let db = |v: Vec<f64>| {
        let mut buf = vec![Complex::default(); n];
        for (i, p) in v.into_iter().enumerate() {
            let tail = (2. * i as f64 / (g.steps - 1) as f64 - 1.).max(0.);
            buf[i].re = p * (0.5 + 0.5 * (tail * std::f64::consts::PI).cos());
        }
        fft.process(&mut buf);
        (first..=last)
            .map(|i| {
                let src = 2. * (std::f64::consts::PI * i as f64 / n as f64).sin();
                20. * (buf[i].norm() / src).max(1e-14).log10()
            })
            .collect::<Vec<_>>()
    };
    let a = db(a);
    let b = room.second.map(|_| db(b));
    if !a.iter().chain(b.iter().flatten()).all(|v| v.is_finite()) {
        return Err("FDTD · non-finite pressure".into());
    }
    Ok(Prediction {
        grid: g.n,
        step_m: g.h,
        dt_us: 1e6 * g.dt,
        seconds: g.steps as f64 * g.dt,
        freq,
        a,
        b,
    })
}
static BUSY: AtomicBool = AtomicBool::new(false);
#[tauri::command]
pub async fn fdtd_simulate(room: Room) -> Result<Prediction> {
    room.validate()?;
    for link in &room.links {
        let mut other = room.clone();
        other.source = link.source;
        other.mic = link.mic;
        other.second = link.second;
        other.validate().map_err(|e| format!("Сохранённые координаты другой полосы ({}) · {e}", link.band_id))?;
    }
    if BUSY.swap(true, Ordering::AcqRel) {
        return Err("FDTD · расчёт уже выполняется".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                BUSY.store(false, Ordering::Release);
            }
        }
        let _guard = Guard;
        simulate(&room)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    fn room() -> Room {
        Room {
            links: vec![],
            size: [5., 3., 2.5],
            source: [0.4, 1.5, 1.25],
            mic: [4.5, 1.5, 1.25],
            second: Some([2.5, 1.5, 1.25]),
            alpha: [0.06; 6],
            limit_hz: 120,
        }
    }
    #[test]
    fn mode_and_nodal_plane() {
        let r = simulate(&room()).unwrap();
        let i = (0..r.a.len())
            .filter(|&i| (27.0..=44.).contains(&r.freq[i]))
            .max_by(|&i, &j| r.a[i].total_cmp(&r.a[j]))
            .unwrap();
        eprintln!(
            "first axial peak {} Hz, centre attenuation {} dB",
            r.freq[i],
            r.a[i] - r.b.as_ref().unwrap()[i]
        );
        assert!((r.freq[i] - 343. / 10.).abs() < 0.65);
        assert!(r.a[i] - r.b.unwrap()[i] > 12.);
    }
    #[test]
    fn reciprocity_at_edges_and_interior() {
        let mut s = room();
        s.mic = [5., 0., 1.12];
        s.source = [0.18, 1.03, 0.92];
        s.alpha = [0.1, 0.25, 0.13, 0.7, 0.3, 0.33];
        s.second = None;
        let a = simulate(&s).unwrap();
        std::mem::swap(&mut s.source, &mut s.mic);
        let b = simulate(&s).unwrap();
        assert!(a.b.is_none());
        assert!(a.a.iter().zip(&b.a).all(|(a, b)| (a - b).abs() < 1e-7));
    }
    #[test]
    fn room_is_optional_and_versioned() {
        let mut p: crate::project::ProjectFile =
            serde_json::from_str(include_str!("../tests/fixtures/ts_project_contract.json"))
                .unwrap();
        assert!(p.room.is_none());
        p.room = Some(room());
        assert!(crate::project::validate_project(&p).is_err());
        p.version = 8;
        let q: crate::project::ProjectFile =
            serde_json::from_slice(&serde_json::to_vec(&p).unwrap()).unwrap();
        crate::project::validate_project(&q).unwrap();
        assert_eq!(q.room.unwrap().mic, room().mic);
        p.room.as_mut().unwrap().source = [99.; 3];
        assert!(crate::project::validate_project(&p).is_err());
    }
    #[test]
    fn flush_mount_and_versioned_links() {
        let mut r = room();
        r.source[1] = 0.;
        r.links.push(BandSetup {
            band_id: "lf".into(), source: r.source, mic: r.mic, second: r.second,
            a: Some("file".into()), b: Some("other".into()), repeat: Some("again".into()), threshold_db: 1.,
        });
        let mut q: Room = serde_json::from_slice(&serde_json::to_vec(&r).unwrap()).unwrap();
        q.validate_project(9, &["lf"]).unwrap();
        assert!(q.validate_project(8, &["lf"]).is_err());
        assert!(q.validate_project(9, &["mid"]).is_err());
        q.links[0].threshold_db = 1.5;
        assert!(q.validate_project(9, &["lf"]).is_err());
        q.links[0].threshold_db = 0.5;
        q.links[0].repeat = Some("file".into());
        assert!(q.validate_project(9, &["lf"]).is_err());
        q.links[0].repeat = None;
        q.links[0].mic = [0., 9., 0.];
        assert!(q.validate_project(9, &["lf"]).is_err());
        let a = simulate(&r).unwrap();
        std::mem::swap(&mut r.source, &mut r.mic);
        let b = simulate(&r).unwrap();
        assert!(a.a.iter().zip(&b.a).all(|(x,y)| x.is_finite() && (x-y).abs() < 1e-7));
    }
    #[test]
    fn limits_and_cfl() {
        let mut s = room();
        let g = s.grid().unwrap();
        assert!(
            (g.h.map(|h| (C * g.dt / h).powi(2)).iter().sum::<f64>() - 0.98_f64.powi(2)).abs()
                < 1e-12
        );
        for bad in [
            Room {
                size: [30.; 3],
                limit_hz: 400,
                ..s.clone()
            },
            Room {
                source: s.mic,
                ..s.clone()
            },
            Room {
                second: Some(s.mic),
                ..s.clone()
            },
            Room {
                alpha: [1.1; 6],
                ..s.clone()
            },
            Room {
                mic: [f64::NAN; 3],
                ..s.clone()
            },
        ] {
            assert!(bad.validate().is_err())
        }
        s.limit_hz = 300;
        assert!(s.grid().unwrap().h.iter().all(|v| *v <= 343. / 3600.));
    }
}
