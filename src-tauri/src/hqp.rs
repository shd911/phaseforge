//! Offline HQPlayer Desktop export. No player control, settings discovery or network I/O.
use crate::fir::{
    export_wav_f64,
    iir_path::{build_filter_cascade, cascade_impulse},
};
use crate::target::{FilterConfig, FilterType};
use quick_xml::{events::Event, Reader};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fs, path::Path};
type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Band {
    pub id: String,
    label: String,
    left: Vec<u8>,
    right: Vec<u8>,
    hp: f64,
    slope: u8,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Routing {
    pub rows: Vec<Band>,
    side: String,
    sweep: String,
    reference: u8,
    reference_hp: f64,
    reference_slope: u8,
    gain: f64,
    outputs: u8,
}
#[derive(Deserialize)]
pub struct Playback {
    id: String,
    impulse: Vec<f64>,
    level: f64,
    delay_ms: f64,
}
#[derive(Deserialize)]
struct Remote {
    home: String,
    token: String,
}

#[derive(Deserialize)]
pub struct Package {
    project: String,
    name: String,
    routing: Routing,
    rate: u32,
    playback: Option<Vec<Playback>>,
    template: Option<String>,
    confirmed: bool,
    remote: Option<Remote>,
    sweep_sha: Option<String>,
}
fn label(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 256 && !s.chars().any(char::is_control)
}
fn pass(fc: f64, slope: u8) -> bool {
    (5.0..=40000.0).contains(&fc) && matches!(slope, 12 | 24 | 48)
}
impl Routing {
    pub(crate) fn remote_matches(&self,id:&str,name:&str,sweep:&str)->bool{
        self.sweep==sweep && self.rows.iter().enumerate().any(|(i,r)|{
            let suffix=format!("-{}-{:02}",self.side,i+1);
            r.id==id && !self.selected(r).is_empty() && name.strip_suffix(&suffix).is_some_and(|tag|{
                tag.len()==25 && tag.starts_with("PF-") && tag.bytes().enumerate().skip(3).all(|(n,b)|if n==11||n==18 {b==b'-'}else{b.is_ascii_digit()})
            })
        })
    }
    pub(crate) fn capture_matches(
        &self,
        band_id: &str,
        sum: bool,
        project: &str,
        profile: &str,
        input: &str,
    ) -> bool {
        self.sweep == input
            && if sum {
                profile == format!("{project} · SUM")
            } else {
                self.rows
                    .iter()
                    .any(|r| r.id == band_id && profile == format!("{project} · {}", r.label))
            }
    }
    fn selected<'a>(&self, b: &'a Band) -> &'a [u8] {
        if self.side == "L" {
            &b.left
        } else {
            &b.right
        }
    }
    fn reference_filter(&self) -> (f64, u8) {
        self.rows
            .iter()
            .find(|r| r.left.contains(&self.reference) || r.right.contains(&self.reference))
            .map(|r| (r.hp, r.slope))
            .unwrap_or((self.reference_hp, self.reference_slope))
    }
    pub fn validate(&self, ids: &[&str]) -> Result<()> {
        if self.rows.len() != ids.len()
            || ids.is_empty()
            || ids.len() > 32
            || !(2..=128).contains(&self.outputs)
            || !matches!(self.side.as_str(), "L" | "R")
            || !matches!(self.sweep.as_str(), "L" | "R")
            || !(-100.0..=0.0).contains(&self.gain)
            || self.reference == 0
            || self.reference > self.outputs
            || !pass(self.reference_hp, self.reference_slope)
        {
            return Err("Проверьте выходы, референс и уровень".into());
        }
        let mut used = HashSet::new();
        let mut seen = HashSet::new();
        let mut labels = HashSet::from(["sum".to_string()]);
        for b in &self.rows {
            if !ids.contains(&b.id.as_str())
                || !seen.insert(&b.id)
                || !label(&b.label)
                || !labels.insert(b.label.trim().to_lowercase())
                || !pass(b.hp, b.slope)
                || self.selected(b).is_empty()
            {
                return Err(format!("Проверьте полосу и защиту · {}", b.label));
            }
            for &ch in b.left.iter().chain(&b.right) {
                if ch == 0 || ch > self.outputs || !used.insert(ch) {
                    return Err(format!("Повтор или недоступный выход ЦАП · {ch}"));
                }
            }
            if self.selected(b).contains(&self.reference) {
                return Err("Выход референса занят измеряемой полосой".into());
            }
        }
        Ok(())
    }
}
fn escape(s: &str) -> String {
    quick_xml::escape::escape(s).into_owned()
}

#[derive(Debug, Serialize, Clone)]
struct Line {
    out: u8,
    input: u8,
    db: f64,
    file: String,
    delay: f64,
}
// Unassigned physical rows keep a stereo source from the template, never a
// processing chain or a live gain. Padded HQPlayer rows use alternating L/R.
fn stereo_defaults(xml: Option<&str>, outputs: u8) -> Result<Vec<u8>> {
    let mut result: Vec<_> = (0..outputs).map(|i| i % 2).collect();
    let Some(xml) = xml else { return Ok(result) };
    if xml.len() > 8 * 1024 * 1024 {
        return Err("XML > 8 MB".into());
    }
    let mut reader = Reader::from_str(xml);
    let mut stack: Vec<Vec<u8>> = vec![];
    loop {
        let event = reader.read_event().map_err(|e| e.to_string())?;
        let opened = matches!(event, Event::Start(_));
        match event {
            Event::Start(t) | Event::Empty(t) => {
                if t.name().as_ref() == b"pipeline"
                    && stack.len() == 3
                    && stack[1] == b"engine"
                    && stack[2] == b"matrix"
                {
                    let read = |key: &str| {
                        t.try_get_attribute(key)
                            .ok()
                            .flatten()
                            .and_then(|a| a.unescape_value().ok()?.parse::<u8>().ok())
                    };
                    if let (Some(ch), Some(input @ 0..=1)) = (read("channel"), read("source")) {
                        if ch < outputs {
                            result[ch as usize] = input
                        }
                    }
                }
                if opened {
                    stack.push(t.name().as_ref().to_vec());
                }
            }
            Event::End(_) => {
                stack.pop();
            }
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(result)
}

// Build the same protected wiring once for every measurement profile.
// The reference may be one of the opposite band's outputs or a separate driver.
fn measurement_lines(q: &Routing, active: Option<usize>) -> Vec<Line> {
    let sweep = u8::from(q.sweep == "R");
    let mut lines = vec![Line {
        out: q.reference,
        input: 1 - sweep,
        db: if active.is_some() { q.gain } else { -200. },
        file: "protection/ref.wav".into(),
        delay: 0.,
    }];
    for (i, b) in q.rows.iter().enumerate() {
        for &out in b.left.iter().chain(&b.right) {
            if out == q.reference {
                continue;
            }
            let selected = q.selected(b).contains(&out);
            lines.push(Line {
                out,
                input: if selected { sweep } else { 1 - sweep },
                db: if selected && active == Some(i) {
                    q.gain
                } else {
                    -200.
                },
                file: format!("protection/{:02}.wav", i + 1),
                delay: 0.,
            });
        }
    }
    lines.sort_by_key(|line| line.out);
    lines
}

fn profile(name: &str, lines: &[Line], dir: &str, defaults: &[u8]) -> Result<String> {
    let mut s = format!(
        "\n    <matrix_profile name=\"{}\" engine=\"1\" expand_hf=\"0\" iir2fir=\"0\">\n",
        escape(name)
    );
    let mut seen = HashSet::new();
    for a in lines {
        if !seen.insert(a.out)
            || !(1..=128).contains(&a.out)
            || a.input > 1
            || (a.db != -200. && !(-180.0..=0.0).contains(&a.db))
            || !(0.0..=5.).contains(&a.delay)
        {
            return Err(format!("Проверьте усиление, задержку и выход · {name}"));
        }
    }
    // Stereo input only. Never leave an implicit L/R bypass, even when
    // measuring just one driver. XML indices are zero based.
    for i in 0..128u8 {
        let (src, gain, process) = if let Some(r) = lines.iter().find(|r| r.out == i + 1) {
            let mut path = escape(&format!(r#""{dir}/{}""#, r.file));
            if r.delay > 0.0 {
                path.push_str(&format!(",delay:t={:.10}", r.delay))
            }
            (r.input, r.db, path)
        } else {
            (
                defaults.get(i as usize).copied().unwrap_or(i % 2),
                -200.0,
                String::new(),
            )
        };
        s.push_str(&format!("      <pipeline channel=\"{i}\" gain=\"{gain:.6}\" mixdown=\"{i}\" process=\"{process}\" source=\"{src}\"/>\n"));
    }
    s.push_str("      <post_process/>\n    </matrix_profile>\n");
    Ok(s)
}

// Insert new siblings into the original document, retaining all unknown settings
// and the startup matrix byte for byte. Never replace another named preset.
pub(crate) fn merge(xml: &str, names: &[String], profiles: &str, outputs: u8) -> Result<String> {
    merge_copy(xml, names, profiles, outputs, None)
}

fn merge_copy(
    xml: &str,
    names: &[String],
    profiles: &str,
    outputs: u8,
    mute: Option<&str>,
) -> Result<String> {
    let mut matrix = 0..0;
    if xml.len() > 8 * 1024 * 1024 || xml.contains('\0') {
        return Err("Проверьте размер и кодировку XML".into());
    }
    let mut r = Reader::from_str(xml);
    let mut depth = 0;
    let mut engine = false;
    let mut found = false;
    let mut startup = false;
    let mut pos = None;
    let mut roots = 0;
    loop {
        let before = r.buffer_position() as usize;
        let e = r.read_event().map_err(|e| e.to_string())?;
        let opened = matches!(e, Event::Start(_));
        match e {
            Event::DocType(_) => return Err("XML DTD".into()),
            Event::Start(t) | Event::Empty(t) => {
                let tag = t.name();
                let k = tag.as_ref();
                let mut attrs = std::collections::HashMap::new();
                for a in t.attributes() {
                    let a = a.map_err(|e| e.to_string())?;
                    attrs.insert(
                        a.key.as_ref().to_vec(),
                        a.unescape_value().map_err(|e| e.to_string())?.to_string(),
                    );
                }
                let val = |key: &str| attrs.get(key.as_bytes()).map(String::as_str).unwrap_or("");
                if depth == 0 {
                    roots += 1;
                    if k != b"hqplayer" || roots > 1 {
                        return Err("Нужна копия настроек HQPlayer Desktop".into());
                    }
                }
                if depth == 1 && k == b"engine" {
                    if found || !opened || val("channels").parse::<u8>().ok() != Some(outputs) {
                        return Err("Число выходов в копии XML не совпадает с планом".into());
                    }
                    found = true;
                    engine = true;
                }
                if depth == 2 && engine {
                    match k {
                        b"matrix" => {
                            if startup || val("enabled") != "1" {
                                return Err("Нужна одна включённая Matrix в копии XML".into());
                            }
                            startup = true;
                            matrix = before..r.buffer_position() as usize;
                        }
                        b"convolution"
                            if val("enabled") != "0" && (opened || !attrs.is_empty()) =>
                        {
                            return Err("В копии XML включена отдельная Convolution".into())
                        }
                        b"matrix_profile"
                            if names
                                .iter()
                                .any(|n| n.to_lowercase() == val("name").trim().to_lowercase()) =>
                        {
                            return Err(format!(
                                "В копии уже есть профиль «{}». Выберите исходный шаблон.",
                                val("name")
                            ))
                        }
                        _ => {}
                    }
                }
                if opened {
                    depth += 1
                }
            }
            Event::End(t) => {
                depth -= 1;
                if depth == 2 && engine && t.name().as_ref() == b"matrix" {
                    matrix.end = r.buffer_position() as usize;
                }
                if depth == 1 && engine && t.name().as_ref() == b"engine" {
                    pos = Some(before);
                    engine = false;
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    let at = pos
        .filter(|_| startup && depth == 0)
        .ok_or("Не найдена активная Matrix в настройках HQPlayer")?;
    let mut result = format!("{}{}{}", &xml[..at], profiles, &xml[at..]);
    if let Some(start) = mute {
        result.replace_range(matrix, start);
    }
    Ok(result)
}

// This is the decay budget for a *single* causal LR filter. It is not
// a delay. Keep its coefficients identical to the old individual export.
fn protection_tail(fc: f64, sr: f64) -> usize {
    ((sr * 16. / fc).ceil() as usize)
        .max(1024)
        .next_power_of_two()
}

// HQPlayer Matrix must see the same file length for every path, including
// the acoustic reference. Plan first so we only allocate one WAV at a time.
fn common_taps(q: &Routing, sr: f64, play: Option<&[Playback]>) -> usize {
    let mut taps = protection_tail(q.reference_filter().0, sr);
    for (i, row) in q.rows.iter().enumerate() {
        let tail = protection_tail(row.hp, sr);
        let fir = play.map_or(0, |v| v[i].impulse.len());
        taps = taps.max(tail + fir);
    }
    taps
}

fn filter(fc: f64, slope: u8, sr: f64, impulse: Option<&[f64]>) -> Result<Vec<f64>> {
    if !pass(fc, slope) || fc >= sr * 0.45 {
        return Err("Проверьте ФВЧ и частоту дискретизации".into());
    }
    // PhaseForge's order is that of EACH Butterworth cascade.
    let cfg = FilterConfig {
        filter_type: FilterType::LinkwitzRiley,
        order: slope / 12,
        freq_hz: fc,
        shape: None,
        linear_phase: false,
        q: None,
        subsonic_protect: None,
        complementary: false,
        nested: vec![],
    };
    let sections = build_filter_cascade(&cfg, false, sr)?;
    let tail = protection_tail(fc, sr);
    if tail > 4_194_304 {
        return Err("Слишком длинный защитный фильтр".into());
    }
    let result = if let Some(h) = impulse {
        if h.len() < 32 || h.len() > crate::fir::MAX_TAPS || h.iter().any(|x| !x.is_finite()) {
            return Err("Некорректный FIR".into());
        }
        let mut y = h.to_vec();
        y.resize(h.len() + tail, 0.);
        for sec in sections {
            let mut state = [0.; 4];
            for x in &mut y {
                *x = sec.process(*x, &mut state)
            }
        }
        y
    } else {
        cascade_impulse(&sections, tail)
    };
    if result.iter().any(|x| !x.is_finite())
        || result.iter().all(|x| x.abs() < 1e-15)
        || result.iter().rev().take(32).any(|x| x.abs() > 1e-9)
    {
        return Err("Проверьте сигнал и хвост ФВЧ".into());
    }
    Ok(result)
}

// Keep the Google Drive account and every project subdirectory. The destination
// home comes from the checked SSH agent, never from an old preset's WAV path.
fn player_folder(folder: &str, remote: &Remote) -> Result<String> {
    let home = &remote.home;
    if !home.starts_with("/Users/")
        || home[7..].is_empty()
        || home[7..].contains('/')
        || matches!(&home[7..], "." | "..")
        || home.contains([',', ';', ':', '"', '\\'])
        || home.chars().any(char::is_control)
        || remote.token.len() != 64
        || !remote.token.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("Снова проверьте Mac и агент.".into());
    }
    let (from, relative) = folder
        .split_once("/Library/CloudStorage/")
        .filter(|(from, tail)| {
            from.starts_with("/Users/")
                && !from[7..].contains('/')
                && tail.starts_with("GoogleDrive-")
                && tail.split('/').count() >= 5
        })
        .ok_or("Для другого Mac сохраните проект в общей папке Google Drive на обоих Mac.")?;
    if from == home {
        return Ok(folder.into());
    }
    Ok(format!("{home}/Library/CloudStorage/{relative}"))
}

fn package(p: Package) -> Result<Value> {
    build_for(p, player_folder)
}
fn build_for(p: Package, resolve: impl Fn(&str, &Remote) -> Result<String>) -> Result<Value> {
    let q = &p.routing;
    if !p.confirmed || !label(&p.name) || !(8000..=768000).contains(&p.rate) {
        return Err("Подтвердите проект и маршрутизацию".into());
    }
    let ids = q.rows.iter().map(|r| r.id.as_str()).collect::<Vec<_>>();
    q.validate(&ids)?;
    let project = Path::new(&p.project);
    if !project.is_absolute()
        || !project.is_file()
        || project.extension().and_then(|s| s.to_str()) != Some("pfproj")
    {
        return Err("Сначала сохраните проект Studio".into());
    }
    let parent = project
        .parent()
        .ok_or("Проект")?
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let base = parent.join("HQPlayer");
    let tag = format!("PF-{}", chrono::Local::now().format("%Y%m%d-%H%M%S-%6f"));
    let target = base.join(&tag);
    let folder = target.to_str().ok_or("Нужен путь UTF-8")?;
    if folder.contains([',', ';', ':', '"', '\\'])
        || folder.chars().any(char::is_control)
        || parent.components().any(|s| s.as_os_str() == ".hqplayer")
    {
        return Err("Путь проекта не подходит для HQPlayer. Уберите разделители команд и выберите папку проекта.".into());
    }
    crate::project::validate_write_target(folder)?;
    if base.is_symlink() {
        return Err("Папка HQPlayer не должна быть ссылкой".into());
    }
    let destination = p.remote.as_ref().map(|r| resolve(folder, r)).transpose()?;
    let dir = destination.as_deref().unwrap_or(folder);
    let defaults = stereo_defaults(p.template.as_deref(), q.outputs)?;
    let mut groups: Vec<(String, Vec<Line>)> = vec![];
    if p.remote.is_some() {
        if p.template.is_none() || p.playback.is_some() {
            return Err("Для агента нужна копия XML и только измерительные профили.".into());
        }
        groups.push((format!("{tag}-MUTE"), measurement_lines(q, None)));
    }
    let sweep = if q.sweep == "R" { 1 } else { 0 };
    let reference = Line {
        out: q.reference,
        input: 1 - sweep,
        db: q.gain,
        file: "protection/ref.wav".into(),
        delay: 0.,
    };
    let mut stereo = vec![];
    let mut sum = vec![reference.clone()];
    let mut min_delay = 0.0f64;
    if let Some(play) = &p.playback {
        if play.len() != q.rows.len() {
            return Err("Нужны FIR всех полос".into());
        }
        for (b, x) in q.rows.iter().zip(play) {
            if b.id != x.id
                || !x.delay_ms.is_finite()
                || !x.level.is_finite()
                || x.level + q.gain > 0.
            {
                return Err(format!("Проверьте FIR и запас по уровню · {}", b.label));
            }
            min_delay = min_delay.min(x.delay_ms);
        }
    }
    for (i, b) in q.rows.iter().enumerate() {
        let single = measurement_lines(q, Some(i));
        let name = if p.remote.is_some() {
            format!("{tag}-{}-{:02}", q.side, i + 1)
        } else {
            format!("{} · {}", p.name, b.label)
        };
        groups.push((name, single));
        if let Some(play) = &p.playback {
            let x = &play[i];
            let line = |out: u8, input: u8| Line {
                out,
                input,
                db: q.gain + x.level,
                delay: (x.delay_ms - min_delay) / 1000.,
                file: format!("playback/{:02}.wav", i + 1),
            };
            for ch in q.selected(b) {
                sum.push(line(*ch, sweep))
            }
            for ch in &b.left {
                stereo.push(line(*ch, 0))
            }
            for ch in &b.right {
                stereo.push(line(*ch, 1))
            }
        }
    }
    if p.playback.is_some() {
        groups.push((format!("{} · SUM", p.name), sum));
        groups.push((p.name.clone(), stereo))
    }
    let mut profiles = String::new();
    let mut names = vec![];
    for (name, lines) in &groups {
        names.push(name.clone());
        profiles.push_str(&profile(name, lines, dir, &defaults)?)
    }
    let startup = if p.remote.is_some() {
        Some(
            profile(&names[0], &groups[0].1, dir, &defaults)?
                .replacen("<matrix_profile ", r#"<matrix enabled="1" "#, 1)
                .replace("</matrix_profile>", "</matrix>"),
        )
    } else {
        None
    };
    let merged = p
        .template
        .as_ref()
        .map(|t| merge_copy(t, &names, &profiles, q.outputs, startup.as_deref()))
        .transpose()?;
    let fragment=format!("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<phaseforge_profiles>{profiles}</phaseforge_profiles>\n");
    let sr = p.rate as f64;
    let taps = common_taps(q, sr, p.playback.as_deref());
    if taps > 4_194_304 + crate::fir::MAX_TAPS {
        return Err("Слишком длинный WAV пакета".into());
    }
    let timing = json!({"taps":taps,"rateHz":p.rate,"padding":"end"});
    let io = |e: std::io::Error| e.to_string();
    fs::create_dir_all(&base).map_err(io)?;
    let stage = base.join(format!(".{tag}.part"));
    fs::create_dir(&stage).map_err(io)?;
    let write = || -> Result<Value> {
        fs::create_dir(stage.join("protection")).map_err(io)?;
        if p.playback.is_some() {
            fs::create_dir(stage.join("playback")).map_err(io)?
        }
        let save = |path: &str, mut h: Vec<f64>| -> Result<()> {
            if h.len() > taps {
                return Err("Длина фильтра превышает общую длину WAV".into());
            }
            // Never centre or shift an impulse, nor truncate a FIR tail.
            h.resize(taps, 0.);
            let file = stage.join(path);
            export_wav_f64(&h, sr, &file).map_err(|e| e.to_string())?;
            if fs::metadata(&file).map_err(io)?.len() != 44 + 8 * taps as u64 {
                return Err(format!("Неверная длина WAV · {path}"));
            }
            Ok(())
        };
        let (fc, slope) = q.reference_filter();
        save("protection/ref.wav", filter(fc, slope, sr, None)?)?;
        for (i, b) in q.rows.iter().enumerate() {
            save(
                &format!("protection/{:02}.wav", i + 1),
                filter(b.hp, b.slope, sr, None)?,
            )?;
            if let Some(play) = &p.playback {
                save(
                    &format!("playback/{:02}.wav", i + 1),
                    filter(b.hp, b.slope, sr, Some(&play[i].impulse))?,
                )?
            }
        }
        let manifest = json!({"wavTiming":timing,"player_folder":dir,"project":p.name,"routing":q,"profiles":groups,"sample_rate":p.rate,"common_delay_ms":-min_delay,"protected_playback":p.playback.is_some(),"with_settings":merged.is_some(),"stereo_input_only":true});
        fs::write(
            stage.join("routing.json"),
            serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
        )
        .map_err(io)?;
        if p.remote.is_none() {
            fs::write(stage.join("profiles.xml"), &fragment).map_err(io)?;
        }
        if let Some(xml) = &merged {
            fs::write(stage.join("settings-with-profiles.xml"), xml).map_err(io)?
        }
        for (_, rows) in &groups {
            for row in rows {
                if !stage.join(&row.file).is_file() {
                    return Err("Нет WAV профиля".into());
                }
            }
        }
        if target.exists() {
            return Err("Пакет уже существует".into());
        }
        let receipt = if let Some(remote) = &p.remote {
            let mut hashes = std::collections::BTreeMap::new();
            let mut files = vec![
                "settings-with-profiles.xml".to_string(),
                "protection/ref.wav".to_string(),
            ];
            files.extend((1..=q.rows.len()).map(|i| format!("protection/{i:02}.wav")));
            for file in files {
                let digest = Sha256::digest(fs::read(stage.join(&file)).map_err(io)?);
                hashes.insert(file, format!("{digest:x}"));
            }
            json!({"wavTiming":timing,"token":remote.token,"folder":dir,"names":names,"hashes":hashes,"outputs":q.outputs,
                "reference":q.reference,"sweep":sweep,"gain":q.gain,
                "channels":q.rows.iter().map(|b|q.selected(b)).collect::<Vec<_>>(),
                "opposite":q.rows.iter().map(|b|if q.side=="L"{&b.right}else{&b.left}).collect::<Vec<_>>(),
                "defaults":defaults,"sweepSha":p.sweep_sha})
        } else {
            Value::Null
        };
        fs::rename(&stage, &target).map_err(io)?;
        Ok(receipt)
    };
    let receipt = write().map_err(|e| {
        let _ = fs::remove_dir_all(&stage);
        e
    })?;
    Ok(
        json!({"wavTiming":timing,"receipt":receipt,"folder":folder,"names":names,"with_settings":merged.is_some(),"common_delay_ms":-min_delay}),
    )
}
#[tauri::command]
pub async fn hqp_package(data: Package) -> Result<Value> {
    tauri::async_runtime::spawn_blocking(move || {
        if data.remote.is_some() || data.sweep_sha.is_some() {
            crate::measurement_assets::confirm_sweep(
                &data.project,
                &data.routing.sweep,
                data.rate,
                data.sweep_sha
                    .as_deref()
                    .ok_or("Подтвердите WAV до создания пакета.")?,
            )?;
        }
        package(data)
    })
    .await
    .map_err(|e| e.to_string())?
}
#[cfg(test)]
mod tests {
    use super::*;
    fn routes() -> Routing {
        serde_json::from_value(json!({
            "outputs":8,"side":"R","sweep":"R","reference":7,"reference_hp":1100,"reference_slope":24,"gain":-23.,
            "rows":[
                {"id":"a","label":"НЧ","left":[1,3],"right":[2,4],"hp":22,"slope":12},
                {"id":"b","label":"СЧ","left":[5],"right":[6],"hp":100,"slope":24},
                {"id":"c","label":"ВЧ","left":[7],"right":[8],"hp":1100,"slope":24}]})).unwrap()
    }
    #[test]
    fn measurement_source_and_protection_are_invariant() {
        let mut plan = routes();
        plan.rows[0].left = vec![5];
        plan.rows[0].right = vec![6];
        plan.rows[1].left = vec![1];
        plan.rows[1].right = vec![2];
        let xml = r#"<hqplayer><engine><matrix><pipeline channel="2" source="1"/><pipeline channel="3" source="0"/></matrix><matrix_profile><pipeline channel="2" source="0"/></matrix_profile></engine></hqplayer>"#;
        assert_eq!(
            stereo_defaults(Some(xml), 8).unwrap(),
            [0, 1, 1, 0, 0, 1, 0, 1]
        );
        for (side, reference, outputs) in [("R", 7, [6, 2, 8]), ("L", 8, [5, 1, 7])] {
            plan.side = side.into();
            plan.reference = reference;
            for sweep in ["R", "L"] {
                plan.sweep = sweep.into();
                plan.validate(&["a", "b", "c"]).unwrap();
                for active in [None, Some(0), Some(1), Some(2)] {
                    let lines = measurement_lines(&plan, active);
                    assert_eq!(
                        lines.iter().map(|r| r.out).collect::<Vec<_>>(),
                        [1, 2, 5, 6, 7, 8]
                    );
                    for line in lines {
                        let inverted = u8::from(side != sweep);
                        assert_eq!(line.input, (line.out - 1) % 2 ^ inverted);
                        let live =
                            active.is_some_and(|i| line.out == outputs[i] || line.out == reference);
                        assert_eq!(line.db, if live { plan.gain } else { -200. });
                        let key = if line.out == reference {
                            "ref"
                        } else {
                            match line.out {
                                1 | 2 => "02",
                                5 | 6 => "01",
                                _ => "03",
                            }
                        };
                        assert_eq!(line.file, format!("protection/{key}.wav"));
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "Explicit test on a local temporary copy, no player"]
    fn isolated_project_export() {
        let folder = std::env::temp_dir().join(format!(
            "pf-offline-{}",
            chrono::Utc::now().timestamp_micros()
        ));
        fs::create_dir(&folder).unwrap();
        let project = folder.join("fixture.pfproj");
        let bytes = fs::read(std::env::var("STUDIO_ROUTING_FIXTURE").unwrap()).unwrap();
        let input: Value = serde_json::from_slice(&bytes).unwrap();
        fs::write(&project, &bytes).unwrap();
        let template = fs::read_to_string(std::env::var("STUDIO_TEST_TEMPLATE").unwrap()).unwrap();
        let rate = input["export_sample_rate"].as_u64().unwrap() as u32;
        let mut q: Routing = serde_json::from_value(input["hqp"].clone()).unwrap();
        for side in ["R", "L"] {
            q.side = side.into();
            q.reference = if side == "R" { 7 } else { 8 };
            let p = Package {
                project: project.to_string_lossy().into_owned(),
                name: "Fixture".into(),
                rate,
                routing: q.clone(),
                template: Some(template.clone()),
                confirmed: true,
                playback: None,
                sweep_sha: None,
                remote: Some(Remote {
                    home: "/Users/player".into(),
                    token: "c".repeat(64),
                }),
            };
            let result=build_for(p,|path,r|{
                let tag=Path::new(path).file_name().unwrap().to_str().unwrap();
                player_folder(&format!("/Users/fixture/Library/CloudStorage/GoogleDrive-test/Мой диск/Test Room/HQPlayer/{tag}"),r)
            }).unwrap();
            let dir = Path::new(result["folder"].as_str().unwrap());
            fs::write(
                dir.join("fixture.json"),
                serde_json::to_vec(&result["receipt"]).unwrap(),
            )
            .unwrap();
            println!("fixture-{side} {}", dir.display());
            assert_eq!(bytes, fs::read(&project).unwrap());
        }
    }
    #[test]
    fn test_rejected_routes() {
        let mut q = routes();
        let ids = ["a", "b", "c"];
        assert!(q.validate(&ids).is_ok());
        q.reference = 8;
        assert!(q.validate(&ids).is_err());
        q.reference = 7;
        q.rows[0].left.push(8);
        assert!(q.validate(&ids).is_err());
        q = routes();
        q.rows[0].slope = 18;
        assert!(q.validate(&ids).is_err());
        q = routes();
        q.rows[1].label = "sum".into();
        assert!(q.validate(&ids).is_err());
        q = routes();
        q.outputs = 7;
        assert!(q.validate(&ids).is_err());
        q = routes();
        assert!(q.validate(&["a", "b", "d"]).is_err());
    }
    #[test]
    fn test_lr_response_and_causal_polarity() {
        for (rate, hz) in [(48000., 20.), (176400., 120.), (352800., 1700.)] {
            for slope in [12u8, 24, 48] {
                let h = filter(hz, slope, rate, None).unwrap();
                assert!(h.iter().sum::<f64>().abs() < 1e-8);
                let amp = |f: f64| {
                    h.iter()
                        .enumerate()
                        .map(|(n, x)| {
                            num_complex::Complex64::from_polar(
                                *x,
                                -std::f64::consts::TAU * f * (n as f64) / rate,
                            )
                        })
                        .sum::<num_complex::Complex64>()
                        .norm()
                };
                assert!((amp(hz) - 0.5).abs() < 1e-7);
                assert!((amp(rate / 2.) - 1.).abs() < 1e-8);
                let mut impulse = vec![0.; 128];
                impulse[52] = -1.;
                let f = filter(hz, slope, rate, Some(&impulse)).unwrap();
                assert!(f[..52].iter().all(|v| *v == 0.));
                assert_eq!(f[52], -h[0]);
            }
        }
    }
    #[test]
    fn protection_lengths_include_reference_at_each_rate() {
        let mut q = routes();
        q.rows[0].hp = 30.;
        q.rows[1].hp = 200.;
        q.rows[2].hp = 2500.;
        assert_eq!(common_taps(&q, 176400., None), 131072);
        assert_eq!(common_taps(&q, 48000., None), 32768);
        assert_eq!(common_taps(&q, 352800., None), 262144);
        q.outputs = 9;
        q.reference = 9;
        q.reference_hp = 10.;
        assert_eq!(common_taps(&q, 176400., None), 524288);
        q.rows.reverse();
        assert_eq!(common_taps(&q, 176400., None), 524288);
        q.reference = 7;
        assert_eq!(common_taps(&q, 176400., None), 131072);
    }

    fn assert_wav(path: &Path, samples: &[f64], taps: usize) {
        let raw = fs::read(path).unwrap();
        assert_eq!(raw.len(), 44 + 8 * taps);
        assert_eq!(raw[20..24], [3, 0, 1, 0]);
        assert_eq!(raw[24..28], 176400u32.to_le_bytes());
        assert_eq!(raw[40..44], (8 * taps as u32).to_le_bytes());
        assert!(samples.len() <= taps);
        for (word, x) in raw[44..].chunks_exact(8).zip(samples) {
            assert_eq!(word, x.to_le_bytes());
        }
        assert!(raw[44 + samples.len() * 8..].iter().all(|&x| x == 0));
    }

    const TEMPLATE: &str = r#"<hqplayer><engine channels="8"><matrix enabled="1"><pipeline gain="0"/></matrix><matrix_profile name="Before"/><convolution enabled="0"/></engine><unknown v="keep"/></hqplayer>"#;
    #[test]
    fn template_errors_never_replace_profiles_or_reconfigure_hardware() {
        assert!(merge(TEMPLATE, &["before".into()], "", 8).is_err());
        assert!(merge(TEMPLATE, &[], "", 4).is_err());
        assert!(merge(
            &TEMPLATE.replace("enabled=\"0\"", "enabled=\"1\""),
            &[],
            "",
            8
        )
        .is_err());
        assert!(merge(
            &TEMPLATE.replace("enabled=\"1\"", "enabled=\"0\""),
            &[],
            "",
            8
        )
        .is_err());
        assert!(merge("<hqplayer/>", &[], "", 8).is_err());
        assert!(merge(&TEMPLATE.replace("</hqplayer>", ""), &[], "", 8).is_err());
    }
    #[test]
    fn offline_bundle_and_project_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "pf-hqp-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_micros()
        ));
        fs::create_dir(&dir).unwrap();
        let source = dir.join("demo.pfproj");
        let mut v: Value =
            serde_json::from_str(include_str!("../tests/fixtures/ts_project_contract.json"))
                .unwrap();
        let mut bs = vec![];
        for b in routes().rows {
            let mut x = v["bands"][0].clone();
            x["id"] = json!(b.id);
            bs.push(x)
        }
        v["bands"] = json!(bs);
        v["version"] = json!(7);
        v["hqp"] = json!(routes());
        let mut project: crate::project::ProjectFile = serde_json::from_value(v).unwrap();
        crate::project::validate_project(&project).unwrap();
        let bytes = serde_json::to_vec(&project).unwrap();
        fs::write(&source, &bytes).unwrap();
        let reread: crate::project::ProjectFile = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(reread.hqp.unwrap().rows[0].right, vec![2, 4]);
        project.version = 6;
        assert!(crate::project::validate_project(&project).is_err());
        let make = |full: bool| Package {
            project: source.to_str().unwrap().into(),
            name: "Trial & 3".into(),
            routing: routes(),
            rate: 176400,
            playback: full.then(|| {
                routes()
                    .rows
                    .iter()
                    .enumerate()
                    .map(|(i, b)| {
                        let mut h = vec![0.; 1024];
                        h[512] = 1.;
                        Playback {
                            id: b.id.clone(),
                            impulse: h,
                            level: -0.5,
                            delay_ms: i as f64 - 1.,
                        }
                    })
                    .collect()
            }),
            template: full.then(|| TEMPLATE.to_string()),
            confirmed: true,
            remote: None,
            sweep_sha: None,
        };
        let mut p = make(true);
        p.confirmed = false;
        assert!(package(p).is_err());
        assert!(!dir.join("HQPlayer").exists());
        let data = package(make(true)).unwrap();
        let output = Path::new(data["folder"].as_str().unwrap());
        let xml = fs::read_to_string(output.join("settings-with-profiles.xml")).unwrap();
        assert!(
            xml.contains("Trial &amp; 3 · СЧ")
                && xml.contains("<unknown v=\"keep\"/>")
                && xml.contains("name=\"Before\"")
        );
        assert_eq!(xml.matches("<pipeline channel=").count(), 5 * 128);
        assert!(!xml.contains("source=\"2\""));
        assert!(xml.contains("delay:t=0.0020000000"));
        assert_eq!(
            fs::read(output.join("protection/ref.wav")).unwrap(),
            fs::read(output.join("protection/03.wav")).unwrap()
        );
        let full = make(true);
        let taps = 131072 + 1024;
        assert_eq!(data["wavTiming"]["taps"], taps);
        let (fc, slope) = full.routing.reference_filter();
        assert_wav(
            &output.join("protection/ref.wav"),
            &filter(fc, slope, 176400., None).unwrap(),
            taps,
        );
        for (i, row) in full.routing.rows.iter().enumerate() {
            for mode in ["protection", "playback"] {
                let input = (mode == "playback")
                    .then(|| full.playback.as_ref().unwrap()[i].impulse.as_slice());
                let h = filter(row.hp, row.slope, 176400., input).unwrap();
                assert_wav(&output.join(format!("{mode}/{:02}.wav", i + 1)), &h, taps);
            }
        }
        let next = package(make(false)).unwrap();
        assert_ne!(data["folder"], next["folder"]);
        assert_eq!(next["names"].as_array().unwrap().len(), 3);
        assert!(!Path::new(next["folder"].as_str().unwrap())
            .join("settings-with-profiles.xml")
            .exists());
        let mut remote = make(false);
        remote.remote = Some(Remote {
            home: "/Users/player".into(),
            token: "a".repeat(64),
        });
        let drive = "/Library/CloudStorage/GoogleDrive-test/Мой диск/Test Room";
        let mac = remote.remote.as_ref().unwrap();
        assert!(player_folder("/Users/source/Desktop", mac).is_err());
        assert!(player_folder("/Users/source/Library/CloudStorage/Dropbox/test", mac).is_err());
        let template = std::env::var("STUDIO_TEST_TEMPLATE")
            .ok()
            .filter(|_| std::env::var_os("STUDIO_MATRIX_FIXTURE").is_some())
            .map(|file| fs::read_to_string(file).unwrap())
            .unwrap_or_else(|| TEMPLATE.replace("convolution enabled=\"0\"", "convolution"));
        remote.template = Some(template);
        let exported = build_for(remote, |folder, r| {
            let tag = Path::new(folder).file_name().unwrap().to_str().unwrap();
            player_folder(&format!("/Users/source{drive}/HQPlayer/{tag}"), r)
        })
        .unwrap();
        let dir2 = Path::new(exported["folder"].as_str().unwrap());
        let receipt = &exported["receipt"];
        assert_eq!(
            receipt["wavTiming"],
            json!({"rateHz":176400,"taps":131072,"padding":"end"})
        );
        let manifest: Value =
            serde_json::from_slice(&fs::read(dir2.join("routing.json")).unwrap()).unwrap();
        assert_eq!(manifest["wavTiming"], receipt["wavTiming"]);
        for (file, fc, slope) in [
            ("01", 22., 12),
            ("02", 100., 24),
            ("03", 1100., 24),
            ("ref", 1100., 24),
        ] {
            let name = format!("protection/{file}.wav");
            let path = dir2.join(&name);
            assert_wav(&path, &filter(fc, slope, 176400., None).unwrap(), 131072);
            assert_eq!(
                receipt["hashes"][&name],
                format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
            );
        }
        let names = receipt["names"].as_array().unwrap();
        assert_eq!(names.len(), 4);
        assert_eq!(receipt["hashes"].as_object().unwrap().len(), 5);
        assert!(names[0].as_str().unwrap().ends_with("-MUTE"));
        assert!(!dir2.join("profiles.xml").exists());
        let full = fs::read_to_string(dir2.join("settings-with-profiles.xml")).unwrap();
        let startup = full
            .split_once("<matrix ")
            .unwrap()
            .1
            .split_once("</matrix>")
            .unwrap()
            .0;
        assert_eq!(startup.matches("-200.000000").count(), 128);
        assert_eq!(startup.matches("protection/").count(), 8);
        assert_eq!(
            full.matches(&format!("/Users/player{drive}/HQPlayer/"))
                .count(),
            5 * 8
        );
        assert!(!full.contains(dir2.to_str().unwrap()));
        assert_eq!(fs::read(&source).unwrap(), bytes);
        if std::env::var_os("STUDIO_MATRIX_FIXTURE").is_some() {
            fs::write(
                dir2.join("fixture.json"),
                serde_json::to_vec(receipt).unwrap(),
            )
            .unwrap();
            println!("agent fixture {}", dir2.display());
            println!("test fixture {}", output.display());
        } else {
            fs::remove_dir_all(&dir).unwrap();
        }
    }
}
