use phaseforge_lib::peq::{
    assess::{assess, Reference, Request},
    peq_band_response, ExclusionZone, PeqBand, PeqConfig, PeqFilterType,
};
fn pk(f: f64, g: f64, q: f64) -> PeqBand {
    PeqBand {
        freq_hz: f,
        gain_db: g,
        q,
        enabled: true,
        filter_type: PeqFilterType::Peaking,
    }
}
fn input() -> Request {
    let f: Vec<_> = (0..481).map(|i| 20. * 2f64.powf(i as f64 / 48.)).collect();
    let flat = vec![80.; f.len()];
    Request {
        freq: f,
        magnitude: flat.clone(),
        fit: flat.clone(),
        phase: None,
        target: flat,
        config: PeqConfig {
            max_bands: 4,
            tolerance_db: 1.,
            peak_bias: 1.,
            max_boost_db: 6.,
            max_cut_db: 18.,
            freq_range: (120., 3400.),
            boost_range: Some((120., 3400.)),
            max_ring_ms: Some(100.),
            smoothing_fraction: None,
            min_band_distance_oct: None,
            hybrid: true,
            gain_regularization: 0.,
            sample_rate: 48000.,
        },
        hp: 120.,
        lp: 3400.,
        zones: vec![],
        smooth: true,
        current: vec![],
        classic: vec![],
        references: vec![],
    }
}
fn reference(q: &Request, kind: &str, cm: f64, offset: f64) -> Reference {
    Reference {
        name: format!("{kind} {cm}"),
        kind: kind.into(),
        distance_cm: (kind == "axis").then_some(cm),
        low: 120.,
        high: 3400.,
        freq: q.freq.clone(),
        magnitude: q.magnitude.iter().map(|x| x + offset).collect(),
    }
}
#[test]
fn one_trace_drops_unneeded_and_keeps_transform() {
    let mut q = input();
    let mut lt = pk(55., 4., 0.7);
    lt.filter_type = PeqFilterType::LinkwitzTransform;
    let mut off = pk(650., 2., 2.);
    off.enabled = false;
    q.current = vec![lt, off];
    q.classic = vec![pk(520., -4., 1.)];
    let a = assess(q).unwrap();
    assert!(a.result.bands.is_empty() && !a.phase_available && a.selected.points.len() == 1);
    assert!(a.selected.points[0].fixed && a.selected.points[0].delta_rms_db.is_none());
    let p = &a.classic.points[1];
    assert!(p.delta_rms_db.unwrap() < 0. && p.decay.is_none());
}
#[test]
fn one_trace_keeps_a_clear_resonance_and_obeys_ringing_and_exclusions() {
    let mut q = input();
    let m = peq_band_response(&q.freq, &pk(700., 6., 2.), 48000.);
    for (v, d) in q.magnitude.iter_mut().zip(m) {
        *v += d;
    }
    q.fit = q.magnitude.clone();
    q.classic = vec![pk(700., -6., 2.), pk(500., -2., 3.), pk(149., 5., 8.)];
    q.config.max_ring_ms = Some(20.);
    q.zones = vec![ExclusionZone {
        start_hz: 480.,
        end_hz: 520.,
    }];
    let a = assess(q).unwrap();
    assert!(!a.result.bands.is_empty() && a.selected.rms_db < a.current.rms_db);
    assert!(a.classic.points.iter().any(|p| p.over_budget));
    for p in a.selected.points {
        assert!(
            !p.over_budget
                && p.ear_ratio <= 2.
                && p.delta_rms_db >= p.penalty_db
                && !(480. ..=520.).contains(&p.band.freq_hz)
        );
    }
}
#[test]
fn simulated_distances_and_sheet_have_bounded_effect_and_no_extrapolation() {
    let mut q = input();
    let mut far = reference(&q, "axis", 100., -10.);
    let mut near = reference(&q, "axis", 30., 3.);
    let mut sheet = reference(&q, "manufacturer", 0., 5.);
    sheet.low = 1000.;
    for (i, &x) in q.freq.iter().enumerate() {
        if (310. ..440.).contains(&x) {
            far.magnitude[i] += 8.;
        }
        if (540. ..700.).contains(&x) {
            near.magnitude[i] -= 6.;
        }
        if (1850. ..2300.).contains(&x) {
            sheet.magnitude[i] += 12.;
        }
    }
    q.references = vec![far, near, sheet];
    let a = assess(q).unwrap();
    assert!((a.references[0].offset_db - 10.).abs() < 0.01);
    assert!((a.references[1].offset_db + 3.).abs() < 0.01);
    assert!(a.estimates.iter().any(|r| r[0] < 900. && r[3] > 4.));
    assert!(a
        .estimates
        .iter()
        .all(|r| (r[2] - r[1]).abs() <= if r[0] < 1000. { 0.001 } else { 0.601 }));
    assert!(a.estimates.iter().any(|r| r[2] - r[1] > 0.5));
    assert!(a.result.bands.is_empty());
}
#[test]
fn rejects_invalid_inputs_and_duplicate_evidence() {
    let mut q = input();
    q.references.push(reference(&q, "axis", 100., 0.));
    assert!(assess(q).is_err());
    let mut q = input();
    q.references.push(reference(&q, "axis", 30., 3.));
    q.references[0].low = 3390.;
    assert!(assess(q).is_err());
    let mut q = input();
    q.phase = Some(vec![1.]);
    assert!(assess(q).is_err());
    let mut q = input();
    q.config.max_ring_ms = Some(0.);
    assert!(assess(q).is_err());
}
#[test]
fn net_decay_is_a_real_veto_for_a_long_boost() {
    let mut q = input();
    q.hp = 30.;
    q.lp = 120.;
    q.config.freq_range = (30., 120.);
    q.config.boost_range = None;
    q.config.max_boost_db = 12.;
    q.config.max_ring_ms = Some(500.);
    q.smooth = false;
    let boost = pk(50., 12., 2.);
    let m = peq_band_response(&q.freq, &boost, 48000.);
    for (v, d) in q.magnitude.iter_mut().zip(m) {
        *v -= d;
    }
    q.fit = q.magnitude.clone();
    q.classic = vec![boost];
    q.phase = Some(vec![0.; q.freq.len()]);
    let a = assess(q).unwrap();
    assert!(a.phase_available && a.classic.points[0].decay.is_some());
    assert!(a
        .selected
        .points
        .iter()
        .all(|p| p.net_ratio.unwrap_or(0.) <= 1.));
    assert!(
        !a.rejected.is_empty(),
        "classic ratio {:?}",
        a.classic.points[0].net_ratio
    );
}

#[test]
fn two_traces_reject_a_local_dip_but_keep_a_common_peak() {
    let mut q = input();
    let common = peq_band_response(&q.freq, &pk(1470., 6., 1.8), 48000.);
    let dip = peq_band_response(&q.freq, &pk(360., -6., 2.), 48000.);
    let mut other = reference(&q, "axis", 30., 8.);
    for i in 0..q.freq.len() {
        q.magnitude[i] += common[i] + dip[i];
        other.magnitude[i] += common[i]
    }
    q.fit = q.magnitude.clone();
    q.classic = vec![pk(360., 6., 2.), pk(1470., -6., 1.8)];
    q.references = vec![other];
    let a = assess(q).unwrap();
    assert!(a.classic.points[0].measured_delta_db.unwrap() < 0.);
    assert!(a
        .selected
        .points
        .iter()
        .any(|p| (1100. ..1800.).contains(&p.band.freq_hz) && p.band.gain_db < 0.));
    assert!(a
        .selected
        .points
        .iter()
        .all(|p| p.measured_delta_db >= p.penalty_db));
}

#[test]
fn joint_pool_preserves_reference_and_enforces_point_limits() {
    let mut q = input();
    let curve = peq_band_response(&q.freq, &pk(700., 6., 1.8), 48000.);
    for (v, d) in q.magnitude.iter_mut().zip(curve) {
        *v += d;
    }
    q.fit = q.magnitude.clone();
    q.zones.push(ExclusionZone {
        start_hz: 120.,
        end_hz: 240.,
    });
    let f = q.freq.clone();
    let r = phaseforge_lib::peq::assess::assess_pool(q, true).unwrap();
    assert!(!r.alternatives.is_empty());
    assert!(f.iter().zip(&r.confidence).all(|(&x, &w)| if x <= 240. {
        w == 0.
    } else {
        (0. ..=1.).contains(&w)
    }));
    for a in &r.alternatives {
        assert!(a.sigma_db <= r.assessment.selected.sigma_db + 0.06);
        assert!(a
            .points
            .iter()
            .all(|p| p.fixed
                || (!p.over_budget && p.delta_rms_db >= p.penalty_db && p.ear_ratio <= 2.)));
    }
}
