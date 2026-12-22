//! Local all-pass phase trims. Delay stays in the host. Empty trims take
//! the original production path, including its normalization and WAV latency.
use super::{band::BandFirResult, helpers::compute_causality};
use num_complex::Complex64 as C;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trim {
    pub edge: String,
    pub hz: f64,
    pub offset: f64,
    pub slope: f64,
}

pub fn validate(ts: &[Trim]) -> Result<(), String> {
    if ts.len() > 8
        || ts.iter().enumerate().any(|(i, t)| {
            t.edge.is_empty()
                || t.edge.len() > 512
                || ts[..i].iter().any(|p| p.edge == t.edge)
                || !(5.0..=40000.0).contains(&t.hz)
                || !(0.0..=75.0).contains(&t.offset.abs())
                || !(0.0..=120.0).contains(&t.slope.abs())
        })
    {
        return Err("Invalid phase trim".into());
    }
    Ok(())
}

fn deg(ts: &[Trim], f: f64) -> f64 {
    ts.iter()
        .map(|t| {
            let x = (f / t.hz).log2();
            if x.abs() >= 1.0 {
                0.0
            } else {
                (t.offset + x * t.slope) * (x * std::f64::consts::FRAC_PI_2).cos().powi(4)
            }
        })
        .sum()
}

// Pad on both sides in a circular buffer. Reject a phase edit if any
// significant added pre/post tail would be lost at the WAV boundaries.
fn rotate(h: &mut [f64], sr: f64, ts: &[Trim]) -> Result<(), String> {
    validate(ts)?;
    if ts.is_empty() {
        return Ok(());
    }
    let m = 2 * h.len();
    if ts
        .iter()
        .any(|t| 2.0 * t.hz >= sr / 2.0 || t.hz * m as f64 / sr < 32.0)
    {
        return Err("Phase trim needs a longer FIR or a higher sample rate".into());
    }
    let mut buf = vec![C::default(); m];
    for (z, &v) in buf.iter_mut().zip(h.iter()) {
        z.re = v;
    }
    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(m).process(&mut buf);
    for k in 1..m / 2 {
        let p = deg(ts, k as f64 * sr / m as f64).to_radians();
        buf[k] *= C::from_polar(1.0, p);
        buf[m - k] = buf[k].conj();
    }
    planner.plan_fft_inverse(m).process(&mut buf);
    let peak = h.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let outside: f64 = buf[h.len()..].iter().map(|z| z.re.abs() / m as f64).sum();
    // L1 bounds the absolute spectral error introduced by truncation.
    if !outside.is_finite() || outside > 1e-5 || peak == 0.0 {
        return Err("Phase correction exceeds WAV support. Increase FIR length.".into());
    }
    for (v, z) in h.iter_mut().zip(buf.iter()) {
        *v = z.re / m as f64;
    }
    Ok(())
}

/// Complex response with the *actual* file latency removed before interpolation.
pub fn response(h: &[f64], delay: usize, sr: f64, freq: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let m = 2 * h.len();
    let mut buf = vec![C::default(); m];
    for (j, &v) in h.iter().enumerate() {
        buf[(m + j - delay) % m].re = v;
    }
    FftPlanner::<f64>::new()
        .plan_fft_forward(m)
        .process(&mut buf);
    freq.iter()
        .map(|f| {
            let p = (f * m as f64 / sr).clamp(0., (m / 2) as f64);
            let k = p as usize;
            let a = buf[k] + (buf[k + 1] - buf[k]) * (p - k as f64);
            (20. * a.norm().max(1e-12).log10(), a.arg().to_degrees())
        })
        .unzip()
}

pub fn apply(r: &mut BandFirResult, ts: &[Trim]) -> Result<(), String> {
    if ts.is_empty() {
        return Ok(());
    }
    let b = &mut r.fir;
    rotate(&mut b.impulse, b.sample_rate, ts)?;
    let (mag, phase) = response(&b.impulse, b.wav_delay_samples, b.sample_rate, &r.freq);
    b.causality = compute_causality(&b.impulse);
    for (i, f) in r.freq.iter().enumerate() {
        r.dev_mag[i] += mag[i] - b.realized_mag[i];
        r.dev_phase[i] = (r.dev_phase[i] + phase[i] - b.realized_phase[i] - deg(ts, *f) + 180.)
            .rem_euclid(360.)
            - 180.;
    }
    b.realized_mag = mag;
    b.realized_phase = phase;
    Ok(())
}
/// Joint search must use the same truncation, phase rotation, file
/// normalization and latency as the export. Never ship the whole IR to JS.
#[derive(Serialize)]
pub struct Inspection {
    magnitude: Vec<f64>,
    phase: Vec<f64>,
    pre_ms: f64,
    floor_db: f64,
    pre_energy_db: f64,
    peak_boost_db: f64,
    post_ms: f64,
    delay_samples: usize,
}
pub fn inspect(
    target: &crate::target::TargetCurve,
    peq: &[crate::peq::PeqBand],
    cfg: &super::band::BandFirSettings,
    trims: &[Trim],
    freq: &[f64],
    zone_ms: f64,
) -> Result<Inspection, String> {
    let sr = cfg.sample_rate;
    if !(zone_ms.is_finite() && zone_ms > 0.)
        || !(8..=16384).contains(&freq.len())
        || freq
            .iter()
            .any(|f| !f.is_finite() || *f <= 0. || *f >= sr / 2.)
        || peq.len() > 64
    {
        return Err("Invalid joint inspection parameters".into());
    }
    let mut r =
        super::band::generate_band_fir(target, peq, cfg, false).map_err(|e| e.to_string())?;
    if !r.warnings.is_empty() {
        return Err(r.warnings.join(" · "));
    }
    apply(&mut r, trims)?;
    let x = &r.fir.impulse;
    let peak = (0..x.len())
        .max_by(|&a, &b| x[a].abs().total_cmp(&x[b].abs()))
        .ok_or("Missing impulse")?;
    let amp = x[peak].abs();
    if !(amp.is_finite() && amp > 0.) {
        return Err("Invalid impulse".into());
    }
    let edge = peak
        .checked_sub((zone_ms * sr / 1000.).round() as usize)
        .filter(|&e| e > 0)
        .ok_or("FIR too short to evaluate the pre-ringing window")?;
    let floor_db = 20.
        * (x[..edge].iter().map(|v| v.abs()).fold(0., f64::max) / amp)
            .max(1e-12)
            .log10();
    let energy = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    let pre_energy_db = 10. * (energy(&x[..edge]) / energy(x)).max(1e-24).log10();
    let first = x.iter().position(|v| v.abs() > amp * 0.001).unwrap();
    let last = x.iter().rposition(|v| v.abs() > amp * 0.001).unwrap();
    let (magnitude, phase) = response(x, r.fir.wav_delay_samples, sr, freq);
    Ok(Inspection {
        magnitude,
        phase,
        pre_ms: (peak - first) as f64 * 1000. / sr,
        post_ms: (last - peak) as f64 * 1000. / sr,
        floor_db,
        pre_energy_db,
        peak_boost_db: r.peak_boost_db,
        delay_samples: r.fir.wav_delay_samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn trim() -> Trim {
        Trim {
            edge: "mid".into(),
            hz: 1500.,
            offset: 28.,
            slope: 18.,
        }
    }
    #[test]
    fn phase_only_at_export_and_zero_elsewhere() {
        let mut h = vec![0.; 32768];
        h[16384] = 1.;
        rotate(&mut h, 48000., &[trim()]).unwrap();
        let (mag, phase) = response(&h, 16384, 48000., &[50., 1500., 3000., 11000.]);
        assert!(mag.iter().all(|m| m.abs() < 0.0001));
        assert!((phase[1] - 28.).abs() < 0.0001);
        for i in [0, 2, 3] {
            assert!(phase[i].abs() < 0.0001);
        }
        // Independent DTFT between FFT bins, with latency removed.
        let f = 1837.27;
        let z: C = h
            .iter()
            .enumerate()
            .map(|(j, &v)| {
                C::from_polar(v, -std::f64::consts::TAU * f * (j as f64 - 16384.) / 48000.)
            })
            .sum();
        assert!((z.norm() - 1.).abs() < 1e-5);
        assert!((z.arg().to_degrees() - deg(&[trim()], f)).abs() < 0.001);
    }
    #[test]
    fn rejects_duplicate_and_insufficient_support() {
        assert!(validate(&[trim(), trim()]).is_err());
        let mut h = vec![0.; 4096];
        h[0] = 1.;
        assert!(rotate(&mut h, 48000., &[trim()]).is_err());
        assert!(rotate(&mut h, 48000., &[]).is_ok());
        assert_eq!(h[0], 1.);
    }
}
