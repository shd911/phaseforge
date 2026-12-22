//! Optional PEQ selection. The original LMA produces candidate sets, including
//! the unchanged reference fit. Neither this module nor the IPC command writes
//! project state. All scores use a fixed reference for fair ablations.
use super::{
    auto_peq_lma,
    net_decay::{net_decay, NetDecay},
    peq_band_response, q_envelope, ExclusionZone, PeqBand, PeqConfig, PeqFilterType, PeqResult,
};
use crate::dsp::{reflection_free_smoothing, variable_smoothing, SmoothingConfig};
use serde::{Deserialize, Serialize};

#[derive(Clone, Deserialize)]
pub struct Reference {
    pub name: String,
    pub kind: String,
    pub distance_cm: Option<f64>,
    pub low: f64,
    pub high: f64,
    pub freq: Vec<f64>,
    pub magnitude: Vec<f64>,
}
#[derive(Deserialize)]
pub struct Request {
    pub freq: Vec<f64>,
    pub magnitude: Vec<f64>,
    pub phase: Option<Vec<f64>>,
    // Modelled measurement including enabled LT; raw measurement remains
    // separate for evaluating the actual decay of the combined response.
    pub fit: Vec<f64>,
    pub target: Vec<f64>,
    pub config: PeqConfig,
    pub hp: f64,
    pub lp: f64,
    pub zones: Vec<ExclusionZone>,
    pub smooth: bool,
    pub current: Vec<PeqBand>,
    pub classic: Vec<PeqBand>,
    pub references: Vec<Reference>,
}
#[derive(Serialize)]
pub struct Point {
    pub band: PeqBand,
    pub fixed: bool,
    pub delta_rms_db: Option<f64>,
    pub delta_min_db: Option<f64>,
    pub delta_max_db: Option<f64>,
    pub measured_delta_db: Option<f64>,
    pub penalty_db: Option<f64>,
    pub ear_ratio: f64,
    pub ms60: f64,
    pub ms100: f64,
    pub over_budget: bool,
    pub decay: Option<NetDecay>,
    pub net_ratio: Option<f64>,
}
#[derive(Serialize)]
pub struct Audit {
    pub points: Vec<Point>,
    pub sigma_db: f64,
    pub rms_db: f64,
    pub max_db: f64,
    pub score_db: f64,
}
#[derive(Serialize)]
pub struct Aligned {
    pub name: String,
    pub kind: String,
    pub distance_cm: Option<f64>,
    pub offset_db: f64,
    pub low: f64,
    pub high: f64,
    pub disagreement_db: f64,
}
#[derive(Serialize)]
pub struct Assessment {
    pub current: Audit,
    pub classic: Audit,
    pub selected: Audit,
    pub rejected: Vec<Point>,
    pub result: PeqResult,
    pub passband: [f64; 2],
    pub budget_ms: f64,
    pub phase_available: bool,
    pub references: Vec<Aligned>,
    pub estimates: Vec<[f64; 4]>,
    pub trials: usize,
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    (xs[(n - 1) / 2] + xs[n / 2]) * 0.5
}
fn valid(f: &[f64], m: &[f64]) -> bool {
    f.len() == m.len()
        && f.len() >= 8
        && f.len() <= 262144
        && f[0] > 0.
        && f.iter().all(|x| x.is_finite())
        && f.windows(2).all(|p| p[0] < p[1])
        && m.iter().all(|v| v.is_finite() && v.abs() < 2000.)
}
fn usable(q: &Request, x: f64) -> bool {
    x >= q.config.freq_range.0
        && x <= q.config.freq_range.1
        && !q.zones.iter().any(|z| x >= z.start_hz && x <= z.end_hz)
}
fn sample(f: &[f64], v: &[f64], x: f64) -> Option<f64> {
    if x < f[0] || x > f[f.len() - 1] {
        return None;
    }
    let i = f.partition_point(|a| *a < x).clamp(1, f.len() - 1);
    let t = (x / f[i - 1]).ln() / (f[i] / f[i - 1]).ln();
    Some(v[i - 1] + t * (v[i] - v[i - 1]))
}
fn fixed(p: &PeqBand) -> bool {
    p.filter_type == PeqFilterType::LinkwitzTransform
}
fn smooth(f: &[f64], m: &[f64], width: f64) -> Vec<f64> {
    variable_smoothing(
        f,
        m,
        &SmoothingConfig {
            variable: false,
            fixed_fraction: Some(width),
        },
    )
}
struct Evidence {
    response: Vec<f64>,
    low: f64,
    high: f64,
}
struct Field {
    evidence: Vec<Evidence>,
    estimate: Vec<f64>,
    spread: Vec<f64>,
    sources: Vec<Aligned>,
}
/// Match by a robust offset over shared measured support, not by 1/r.
/// References adjust only magnitude. Never infer phase, never extrapolate
/// through a missing range. A sheet is a weak prior, not a second vote.
fn field(q: &Request, lo: f64, hi: f64) -> Result<Field, String> {
    if q.references.is_empty() {
        return Ok(Field {
            evidence: vec![],
            estimate: q.fit.clone(),
            spread: vec![0.; q.freq.len()],
            sources: vec![],
        });
    }
    let base = reflection_free_smoothing(&q.freq, &q.magnitude);
    let mut evidence = vec![];
    let mut sources = vec![];
    let mut aligned = vec![];
    for (j, r) in q.references.iter().enumerate() {
        if !valid(&r.freq, &r.magnitude)
            || !(r.low > 0. && r.high > r.low)
            || r.name.len() > 512
            || !(r.kind == "manufacturer"
                || r.kind == "repeat" && r.distance_cm.is_none()
                || r.kind == "axis" && r.distance_cm.is_some_and(|d| d > 0. && d <= 10000.))
        {
            return Err("Invalid measurement or usable frequency range".into());
        }
        if (q.freq == r.freq && q.magnitude == r.magnitude)
            || q.references[..j]
                .iter()
                .any(|s| s.freq == r.freq && s.magnitude == r.magnitude)
        {
            return Err("Duplicate response cannot serve as independent evidence".into());
        }
        let a = r.low.max(r.freq[0]).max(q.freq[0]);
        let b = r
            .high
            .min(*r.freq.last().unwrap())
            .min(*q.freq.last().unwrap());
        let vals = reflection_free_smoothing(&r.freq, &r.magnitude);
        let rows: Vec<_> = q
            .freq
            .iter()
            .enumerate()
            .filter(|(_, x)| **x >= a.max(lo) && **x <= b.min(hi) && usable(q, **x))
            .filter_map(|(i, &x)| sample(&r.freq, &vals, x).map(|v| base[i] - v))
            .collect();
        if rows.len() < 8
            || b.min(hi) < a.max(lo) * 2f64.powf(0.25)
            || r.freq
                .iter()
                .filter(|&&x| x >= a.max(lo) && x <= b.min(hi))
                .count()
                < 4
        {
            return Err(format!("{}: insufficient overlap in the passband", r.name));
        }
        let offset = median(rows.clone());
        let disagreement = median(rows.iter().map(|x| (x - offset).abs()).collect());
        if r.kind == "axis" || r.kind == "repeat" {
            // Test the sign of the benefit on independent responses. A
            // manufacturer's sheet must never count as measured support.
            let response = q
                .freq
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    sample(&r.freq, &vals, x).unwrap_or(base[i] - offset) + offset + q.fit[i]
                        - q.magnitude[i]
                })
                .collect();
            evidence.push(Evidence {
                response,
                low: a,
                high: b,
            });
        }
        aligned.push((vals, offset, a, b));
        sources.push(Aligned {
            name: r.name.clone(),
            kind: r.kind.clone(),
            distance_cm: r.distance_cm,
            offset_db: offset,
            low: a,
            high: b,
            disagreement_db: disagreement,
        });
    }
    let mut estimate = q.fit.clone();
    let mut spread = vec![0.; q.freq.len()];
    for (i, &x) in q.freq.iter().enumerate() {
        // The sealed-box model below the LT corner is intentional.
        if q.current
            .iter()
            .any(|p| p.enabled && fixed(p) && x < p.freq_hz)
        {
            continue;
        }
        let mut points = vec![0.];
        let mut prior = None;
        for (r, (vals, offset, a, b)) in q.references.iter().zip(&aligned) {
            if x < *a || x > *b {
                continue;
            }
            let Some(v) = sample(&r.freq, vals, x) else {
                continue;
            };
            let w = ((x / a).log2().min((b / x).log2()) * 4.).clamp(0., 1.);
            let d = (v + offset - base[i]) * w;
            if r.kind == "axis" || r.kind == "repeat" {
                points.push(d)
            } else {
                prior = Some(d)
            }
        }
        let mut delta = median(points.clone());
        let dev = points.iter().map(|d| (d - delta).abs()).fold(0., f64::max);
        if let Some(d) = prior {
            // No more than 20% weight, +/-0.6 dB. Do not fit sheet-only features.
            let diff = (d - delta).clamp(-3., 3.);
            delta += 0.2 * diff;
            spread[i] = 0.2 * diff.abs();
        }
        spread[i] += dev.min(12.);
        estimate[i] += delta.clamp(-6., 6.);
    }
    Ok(Field {
        evidence,
        estimate,
        spread,
        sources,
    })
}

struct Model<'a> {
    q: &'a Request,
    evidence: Vec<Evidence>,
    baseline: Vec<f64>,
    views: [Vec<f64>; 3],
    weights: Vec<f64>,
    goal: f64,
    pass: Vec<usize>,
    check: Vec<usize>,
    sr: f64,
    budget: f64,
}
fn cost(p: &PeqBand, sr: f64, db: f64) -> f64 {
    q_envelope::ring_ms(p.freq_hz, p.gain_db, p.q, &p.filter_type, sr, db)
}
fn ratio(d: &NetDecay) -> f64 {
    (0..2)
        .map(|i| (d.with_ms[i] - d.without_ms[i]) / d.ear_ms[i].max(1e-6))
        .fold(f64::NEG_INFINITY, f64::max)
}
struct Term {
    p: PeqBand,
    curve: Vec<f64>,
    penalty: f64,
}
impl Model<'_> {
    fn terms(&self, ps: &[PeqBand]) -> Vec<Term> {
        ps.iter()
            .filter(|p| p.enabled && !fixed(p))
            .map(|p| {
                let outside = p.freq_hz < self.q.hp || p.freq_hz > self.q.lp;
                let ring = (cost(p, self.sr, 100.) / self.budget).min(2.);
                // A complexity cost in dB per section. A long decay or a boost outside
                // the crossover must earn a larger measurable reduction of residual.
                let penalty = 0.04 * self.q.config.tolerance_db.clamp(0.5, 2.)
                    + 0.055 * ring * ring
                    + if outside {
                        0.02 + p.gain_db.max(0.) * 0.012
                    } else {
                        0.
                    };
                Term {
                    p: p.clone(),
                    curve: peq_band_response(&self.q.freq, p, self.sr),
                    penalty,
                }
            })
            .collect()
    }
    fn sum(&self, ts: &[Term]) -> Vec<f64> {
        let mut y = vec![0.; self.q.freq.len()];
        for t in ts {
            for (v, a) in y.iter_mut().zip(&t.curve) {
                *v += a
            }
        }
        y
    }
    fn errors(&self, y: &[f64], remove: Option<&Term>) -> [f64; 3] {
        let mut sq = [0.; 3];
        let mut w = 0.;
        for &i in &self.check {
            let v = y[i] - remove.map_or(0., |t| t.curve[i]) - self.goal;
            let a = self.weights[i];
            w += a;
            for (s, view) in sq.iter_mut().zip(&self.views) {
                *s += a * (v + view[i]).powi(2)
            }
        }
        sq.map(|s| (s / w).sqrt())
    }
    fn score(e: [f64; 3]) -> f64 {
        0.50 * e[0] + 0.25 * (e[1] + e[2])
    }
    // Require a positive contribution on a strict majority of measured
    // traces covering the filter. Use the lower median for an even count.
    fn support(&self, y: &[f64], term: &Term) -> Option<f64> {
        if self.q.references.is_empty() {
            return None;
        }
        let delta = |view: &[f64], lo: f64, hi: f64| {
            let (mut keep, mut drop, mut sum) = (0., 0., 0.);
            for &i in &self.check {
                let f = self.q.freq[i];
                if f < lo || f > hi {
                    continue;
                }
                let e = view[i] + y[i] - self.goal;
                keep += self.weights[i] * e * e;
                drop += self.weights[i] * (e - term.curve[i]).powi(2);
                sum += self.weights[i];
            }
            (drop / sum).sqrt() - (keep / sum).sqrt()
        };
        let mut values = vec![delta(&self.baseline, 0., f64::INFINITY)];
        for r in &self.evidence {
            if term.p.freq_hz >= r.low && term.p.freq_hz <= r.high {
                values.push(delta(&r.response, r.low, r.high))
            }
        }
        values.sort_by(f64::total_cmp);
        Some(values[(values.len() - 1) / 2])
    }
    fn prune(&self, ts: &mut Vec<Term>) -> f64 {
        loop {
            let y = self.sum(ts);
            let keep = Self::score(self.errors(&y, None));
            let mut best = (0., None);
            for (i, t) in ts.iter().enumerate() {
                let diff = Self::score(self.errors(&y, Some(t))) - keep - t.penalty;
                let diff = diff.min(self.support(&y, t).map_or(f64::INFINITY, |v| v - t.penalty));
                if diff < best.0 {
                    best = (diff, Some(i))
                }
            }
            if let Some(i) = best.1 {
                ts.remove(i);
            } else {
                // A broad boost covered by nearby cuts makes every single
                // deletion look important. Penalise the common cancelled
                // amplitude when comparing independently refitted sets.
                let overlap = self
                    .check
                    .iter()
                    .map(|&i| {
                        let absolute = ts.iter().map(|t| t.curve[i].abs()).sum::<f64>();
                        ((absolute - y[i].abs()) * 0.5 - 1.5).max(0.)
                    })
                    .fold(0., f64::max);
                return keep + ts.iter().map(|t| t.penalty).sum::<f64>() + 0.06 * overlap;
            }
        }
    }
    fn audit(&self, ps: &[PeqBand]) -> Result<Audit, String> {
        let ts = self.terms(ps);
        let y = self.sum(&ts);
        let e = self.errors(&y, None);
        let active: Vec<_> = ps.iter().filter(|p| p.enabled).cloned().collect();
        let decays = if let Some(phase) = &self.q.phase {
            net_decay(&self.q.freq, &self.q.magnitude, phase, &active, self.sr)?
        } else {
            vec![None; active.len()]
        };
        let mut terms = ts.iter();
        let mut points = Vec::new();
        for (p, d) in active.iter().zip(decays) {
            let term = if fixed(p) { None } else { terms.next() };
            let delta = if fixed(p) {
                None
            } else {
                let alt = self.errors(&y, term);
                Some((
                    Self::score(alt) - Self::score(e),
                    (0..3).map(|j| alt[j] - e[j]).fold(f64::INFINITY, f64::min),
                    (0..3)
                        .map(|j| alt[j] - e[j])
                        .fold(f64::NEG_INFINITY, f64::max),
                ))
            };
            let ms100 = cost(p, self.sr, 100.);
            points.push(Point {
                band: p.clone(),
                fixed: fixed(p),
                delta_rms_db: delta.map(|x| x.0),
                delta_min_db: delta.map(|x| x.1),
                delta_max_db: delta.map(|x| x.2),
                measured_delta_db: term.and_then(|t| self.support(&y, t)),
                penalty_db: term.map(|t| t.penalty),
                ear_ratio: ear_ratio(p, self.sr),
                ms60: cost(p, self.sr, 60.),
                ms100,
                over_budget: !ms100.is_finite() || ms100 > self.budget + 1e-6,
                net_ratio: d.as_ref().map(ratio),
                decay: d,
            });
        }
        let error = |i: usize| self.baseline[i] + y[i] - self.goal;
        let n = self.pass.len() as f64;
        let mean = self.pass.iter().map(|&i| error(i)).sum::<f64>() / n;
        let sigma_db = (self
            .pass
            .iter()
            .map(|&i| (error(i) - mean).powi(2))
            .sum::<f64>()
            / n)
            .sqrt();
        let max_db = self
            .q
            .freq
            .iter()
            .enumerate()
            .filter(|(_, x)| usable(self.q, **x))
            .map(|(i, _)| error(i).abs())
            .fold(0., f64::max);
        Ok(Audit {
            points,
            sigma_db,
            rms_db: sigma_db.hypot(mean),
            max_db,
            score_db: Self::score(e),
        })
    }
}

fn ear_ratio(p: &PeqBand, sr: f64) -> f64 {
    let f = if fixed(p) {
        p.freq_hz / 10f64.powf(p.gain_db / 40.)
    } else {
        p.freq_hz
    };
    let erb = 24.7 * (4.37 * f / 1000. + 1.);
    cost(p, sr, 60.) * 20. * std::f64::consts::LOG10_E * std::f64::consts::TAU * 1.019 * erb
        / 60000.
}
fn violation(p: &Point, phase: bool) -> f64 {
    if p.fixed {
        return 0.;
    }
    if p.over_budget {
        return f64::INFINITY;
    }
    if phase {
        p.net_ratio.unwrap_or(0.)
    } else {
        p.ear_ratio / 2.
    }
}

#[derive(Serialize)]
pub struct JointPool {
    pub assessment: Assessment,
    pub alternatives: Vec<Audit>,
    pub confidence: Vec<f64>,
}

pub fn assess(q: Request) -> Result<Assessment, String> {
    Ok(assess_pool(q, false)?.assessment)
}

pub fn assess_pool(q: Request, joint: bool) -> Result<JointPool, String> {
    let c = &q.config;
    let sr = c.sample_rate;
    let budget = c.max_ring_ms.ok_or("Missing FIR ringing budget")?;
    let lo = q.hp.max(c.freq_range.0);
    let hi = q.lp.min(c.freq_range.1);
    let n = q.freq.len();
    if !valid(&q.freq, &q.magnitude)
        || !valid(&q.freq, &q.fit)
        || !valid(&q.freq, &q.target)
        || q.phase
            .as_ref()
            .is_some_and(|v| v.len() != n || v.iter().any(|x| !x.is_finite()))
        || !(8000. ..=768000.).contains(&sr)
        || !(c.max_cut_db >= 0. && c.max_boost_db >= 0.)
        || !(budget > 0. && budget.is_finite() && lo > 0. && lo < hi && c.tolerance_db > 0.)
        || !(1..=64).contains(&c.max_bands)
        || q.current.len() > 64
        || q.classic.len() > c.max_bands
        || q.references.len() > 8
        || q.references
            .iter()
            .filter(|r| r.kind == "manufacturer")
            .count()
            > 1
        || q.current.iter().chain(&q.classic).any(|p| {
            p.enabled
                && !(p.freq_hz > 0. && p.freq_hz < sr / 2. && p.q > 0. && p.gain_db.abs() <= 120.)
        })
    {
        return Err("Invalid PEQ input, frequency range, or reference count".into());
    }
    let pass: Vec<_> = (0..n)
        .filter(|&i| q.freq[i] >= lo && q.freq[i] <= hi && usable(&q, q.freq[i]))
        .collect();
    if pass.len() < 8 {
        return Err("Too few usable samples in the passband".into());
    }
    let prep = |y: &[f64]| {
        if q.smooth {
            reflection_free_smoothing(&q.freq, y)
        } else {
            y.to_vec()
        }
    };
    let baseline = prep(&q.fit);
    let goal = if c.hybrid {
        super::passband_median(&q.freq, &baseline, lo, hi).ok_or("Missing reference")?
    } else {
        (0..n)
            .filter(|&i| q.freq[i] >= q.hp && q.freq[i] <= q.lp)
            .map(|i| q.target[i])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let field = field(&q, lo, hi)?;
    let views = [
        prep(&field.estimate),
        smooth(&q.freq, &field.estimate, 1. / 6.),
        smooth(&q.freq, &field.estimate, 0.5),
    ];
    let mut confidence = vec![0.; n];
    let mut weights = vec![0.; n];
    let mut check = vec![];
    for (i, &x) in q.freq.iter().enumerate() {
        if !usable(&q, x) {
            continue;
        }
        let dist = (lo / x).max(x / hi).log2().max(0.);
        if dist >= 0.5 {
            continue;
        }
        // Frequency density should not decide which filter wins. Disagreement
        // across scales or independent measurements decreases confidence.
        let width = (q.freq[(i + 1).min(n - 1)] / q.freq[i.saturating_sub(1)])
            .ln()
            .min(0.15);
        let scatter = (views[1][i] - views[2][i]).abs().hypot(field.spread[i]);
        confidence[i] = 1. / (1. + (scatter / 1.5).powi(2));
        weights[i] = width
            * if dist == 0. {
                1.
            } else {
                0.2 * (1. - 2. * dist)
            }
            / (1. + (scatter / 1.5).powi(2));
        check.push(i);
    }
    let estimates = if q.references.is_empty() {
        vec![]
    } else {
        let base = reflection_free_smoothing(&q.freq, &q.magnitude);
        pass.iter()
            .step_by(pass.len().div_ceil(96))
            .map(|&i| {
                [
                    q.freq[i],
                    base[i],
                    base[i] + field.estimate[i] - q.fit[i],
                    field.spread[i],
                ]
            })
            .collect()
    };
    let model = Model {
        q: &q,
        evidence: field.evidence,
        baseline,
        views,
        weights,
        goal,
        pass,
        check,
        sr,
        budget,
    };
    let complete = |auto: &[PeqBand]| {
        let mut ps: Vec<_> = q
            .current
            .iter()
            .filter(|p| p.enabled && fixed(p))
            .cloned()
            .collect();
        ps.extend(auto.iter().filter(|p| p.enabled && !fixed(p)).cloned());
        ps.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        ps
    };
    let classic = model.audit(&complete(&q.classic))?;
    let current = model.audit(&q.current)?;
    let mut sets = vec![vec![], q.classic.clone()];
    let mut iterations = 0;
    let half = 2f64.sqrt();
    let mut tried = vec![];
    // A narrow refit avoids spending the budget on stop-band roll-off.
    for range in [
        c.freq_range,
        (
            (lo / half).max(c.freq_range.0),
            (hi * half).min(c.freq_range.1),
        ),
        (lo, hi),
    ] {
        for cap in [1, 2, 3, 4, 5, c.max_bands] {
            if cap > c.max_bands || tried.contains(&(range, cap)) {
                continue;
            }
            tried.push((range, cap));
            if range == c.freq_range && cap == c.max_bands && q.references.is_empty() {
                continue;
            }
            let cfg = PeqConfig {
                max_bands: cap,
                freq_range: range,
                ..c.clone()
            };
            let fit = auto_peq_lma(
                &model.views[0],
                Some(&q.target),
                &q.freq,
                &cfg,
                q.hp,
                q.lp,
                &q.zones,
            )
            .map_err(|e| e.to_string())?;
            iterations += fit.iterations;
            sets.push(fit.bands);
        }
    }
    // Also grow a fit directly on the reliability-weighted, multi-scale
    // response. Re-fit all surviving filters after each added section.
    let centre: Vec<_> = (0..n)
        .map(|i| 0.5 * model.views[0][i] + 0.25 * (model.views[1][i] + model.views[2][i]))
        .collect();
    let line = vec![goal; n];
    let range = (
        (lo / half).max(c.freq_range.0),
        (hi * half).min(c.freq_range.1),
    );
    let count = q
        .freq
        .iter()
        .filter(|&&x| x >= range.0 && x <= range.1)
        .count();
    let scale = count as f64 / model.weights.iter().sum::<f64>();
    let w: Vec<_> = model.weights.iter().map(|v| v * scale).collect();
    let cfg = PeqConfig {
        freq_range: range,
        gain_regularization: c.gain_regularization.max(0.001),
        ..c.clone()
    };
    let solver = super::LmaSolver::new(&q.freq, &centre, &line, &w, q.lp, &cfg);
    let min_sep = c
        .min_band_distance_oct
        .unwrap_or(super::MIN_BAND_DISTANCE_OCT);
    let mut seed = vec![];
    for _ in 0..c.max_bands.min(10) {
        let curve = super::apply_peq(&q.freq, &seed, sr);
        let trial = model
            .check
            .iter()
            .copied()
            .filter(|&i| {
                seed.iter()
                    .all(|p| (p.freq_hz / q.freq[i]).log2().abs() >= min_sep)
            })
            .map(|i| {
                let gain =
                    (goal - centre[i] - curve[i]).clamp(-c.max_cut_db, c.max_boost_at(q.freq[i]));
                (i, gain, gain.abs() * w[i].sqrt())
            })
            .max_by(|a, b| a.2.total_cmp(&b.2));
        let Some((i, gain, v)) = trial else { break };
        if v < 0.2 {
            break;
        }
        seed.push(PeqBand {
            freq_hz: q.freq[i],
            gain_db: gain,
            q: 1.5,
            enabled: true,
            filter_type: PeqFilterType::Peaking,
        });
        let (mut next, it) = solver.optimize(&seed);
        iterations += it;
        next.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        if next
            .windows(2)
            .any(|p| (p[1].freq_hz / p[0].freq_hz).log2() < min_sep)
        {
            let (locked, it) = solver.optimize_gain_q(&seed);
            iterations += it;
            next = locked;
            next.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        }
        if next
            .iter()
            .any(|p| !usable(&q, p.freq_hz) || p.gain_db.abs() < 0.2)
        {
            break;
        }
        seed = next;
        sets.push(seed.clone());
    }
    let trials = sets.len();
    let mut ranked = vec![];
    for ps in sets {
        let mut ts = model.terms(&ps);
        ts.retain(|t| {
            let p = &t.p;
            usable(&q, p.freq_hz)
                && p.freq_hz < sr / 2.
                && p.q > 0.
                && p.q <= q_envelope::q_cap(p.freq_hz, p.gain_db) + 1e-6
                && p.gain_db <= c.max_boost_at(p.freq_hz) + 1e-6
                && p.gain_db >= -c.max_cut_db - 1e-6
                && cost(p, sr, 100.) <= budget + 1e-6
        });
        let score = model.prune(&mut ts);
        ranked.push((score, ts));
    }
    let phase_available = q.phase.is_some();
    let mut rejected = vec![];
    // Re-evaluate after every removal. Other fits may overtake a candidate
    // once its most problematic filter has been dropped.
    let (bands, selected) = loop {
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (score, ts) = &mut ranked[0];
        let bands: Vec<_> = ts.iter().map(|t| t.p.clone()).collect();
        let mut audit = model.audit(&complete(&bands))?;
        let worst = audit
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| violation(p, phase_available) > 1.)
            .max_by(|(_, a), (_, b)| {
                violation(a, phase_available).total_cmp(&violation(b, phase_available))
            });
        let Some((idx, _)) = worst else {
            break (bands, audit);
        };
        let bad = audit.points.remove(idx);
        let i = ts
            .iter()
            .position(|t| {
                t.p.freq_hz == bad.band.freq_hz
                    && t.p.gain_db == bad.band.gain_db
                    && t.p.q == bad.band.q
                    && t.p.filter_type == bad.band.filter_type
            })
            .ok_or("Missing candidate")?;
        ts.remove(i);
        if !rejected.iter().any(|p: &Point| {
            p.band.freq_hz == bad.band.freq_hz
                && p.band.gain_db == bad.band.gain_db
                && p.band.q == bad.band.q
        }) {
            rejected.push(bad)
        }
        *score = model.prune(ts);
    };
    let mut alternatives = Vec::new();
    if joint {
        // Keep b146 as the reference. Explore nearby PEQ gains on both
        // sides of the passband, plus different LMA starting solutions.
        // A new gain changes the PEQ phase and the decay of every point.
        let mut seeds = vec![];
        let mut indices = vec![];
        for edge in [q.hp, q.lp] {
            if let Some((i, _)) = bands.iter().enumerate().min_by(|(_, a), (_, b)| {
                (a.freq_hz / edge)
                    .log2()
                    .abs()
                    .total_cmp(&(b.freq_hz / edge).log2().abs())
            }) {
                if !indices.contains(&i) {
                    indices.push(i);
                }
            }
        }
        for idx in indices {
            for delta in [-0.25, 0.25] {
                let mut next = bands.clone();
                let p = &mut next[idx];
                p.gain_db += delta;
                if p.gain_db.abs() < 0.2
                    || p.gain_db.signum() != bands[idx].gain_db.signum()
                    || p.gain_db > c.max_boost_at(p.freq_hz)
                    || p.gain_db < -c.max_cut_db
                    || p.q > q_envelope::q_cap(p.freq_hz, p.gain_db) + 1e-6
                    || cost(p, sr, 100.) > budget + 1e-6
                {
                    continue;
                }
                seeds.push(next);
            }
        }
        let mut seen = vec![serde_json::to_string(&bands).unwrap()];
        for (_, ts) in ranked.iter().skip(1) {
            let ps: Vec<_> = ts.iter().map(|t| t.p.clone()).collect();
            let key = serde_json::to_string(&ps).unwrap();
            if !seen.contains(&key) {
                seeds.push(ps);
                seen.push(key);
            }
            if seen.len() > 4 {
                break;
            }
        }
        for ps in seeds {
            let ts = model.terms(&ps);
            let y = model.sum(&ts);
            let e = Model::score(model.errors(&y, None));
            if e > selected.score_db + 0.09
                || ts.iter().any(|t| {
                    Model::score(model.errors(&y, Some(t))) - e < t.penalty
                        || model.support(&y, t).is_some_and(|s| s < t.penalty)
                })
            {
                continue;
            }
            let a = model.audit(&complete(&ps))?;
            if a.sigma_db > selected.sigma_db + 0.06
                || a.points.iter().any(|p| violation(p, phase_available) > 1.)
            {
                continue;
            }
            alternatives.push(a);
            if alternatives.len() == 6 {
                break;
            }
        }
    }
    let result = PeqResult {
        bands,
        max_error_db: selected.max_db,
        iterations,
    };
    Ok(JointPool {
        alternatives,
        confidence,
        assessment: Assessment {
            classic,
            current,
            selected,
            result,
            rejected,
            passband: [lo, hi],
            budget_ms: budget,
            phase_available,
            references: field.sources,
            estimates,
            trials,
        },
    })
}
