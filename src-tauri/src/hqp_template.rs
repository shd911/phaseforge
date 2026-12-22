//! A private copy of a user-selected export. Never discover or modify player files.
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, String>;
#[derive(Serialize, Deserialize, Debug)]
pub struct Template {
    name: String,
    outputs: u8,
    xml: String,
}
impl Template {
    fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty()
            || self.name.len() > 512
            || self.name.chars().any(char::is_control)
            || !(2..=128).contains(&self.outputs)
        {
            return Err("Проверьте название XML и число выходов ЦАП".into());
        }
        crate::hqp::merge(&self.xml, &[], "", self.outputs)?;
        Ok(())
    }
}
fn path() -> Result<PathBuf> {
    let dir = dirs::config_dir()
        .ok_or("No configuration directory")?
        .join("phaseforge-studio")
        .join("templates");
    Ok(dir.join("hqplayer.json"))
}
fn read(p: &Path) -> Result<Option<Template>> {
    if p.parent().is_some_and(Path::is_symlink) {
        return Err("Template path is a symlink".into());
    }
    let meta = match fs::symlink_metadata(p) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        t => t.map_err(|e| e.to_string())?,
    };
    if !meta.is_file() || meta.len() > 24 * 1024 * 1024 {
        return Err("Invalid template file".into());
    }
    let t: Template = serde_json::from_slice(&fs::read(p).map_err(|e| e.to_string())?)
        .map_err(|_| "Проверьте сохранённый шаблон XML")?;
    t.validate()?;
    Ok(Some(t))
}
fn save(p: &Path, t: &Template) -> Result<()> {
    t.validate()?;
    let dir = p.parent().ok_or("No template directory")?;
    if dir.is_symlink() || p.is_symlink() {
        return Err("Template path is a symlink".into());
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir).map_err(|e| e.to_string())?;
    let data = serde_json::to_vec(t).map_err(|e| e.to_string())?;
    crate::project::write_atomic(p, &data).map_err(|e| e.to_string())
}
#[tauri::command]
pub async fn hqp_template_load() -> Result<Option<Template>> {
    read(&path()?)
}
#[tauri::command]
pub async fn hqp_template_store(template: Template) -> Result<()> {
    save(&path()?, &template)
}
#[tauri::command]
pub async fn hqp_template_forget() -> Result<()> {
    let p = path()?;
    if p.parent().is_some_and(Path::is_symlink) || p.is_symlink() {
        return Err("Template path is a symlink".into());
    }
    match fs::remove_file(p) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        t => t.map_err(|e| e.to_string()),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reuses_original_across_projects_and_preserves_it_on_bad_replacement() {
        let path = std::env::temp_dir()
            .join(format!(
                "pf-template-{}-{}",
                std::process::id(),
                chrono::Utc::now().timestamp_micros()
            ))
            .join("hqplayer.json");
        let mut t = Template {
            name: "Base.xml".into(),
            outputs: 8,
            xml: r#"<hqplayer><engine channels="8"><matrix enabled="1"/></engine></hqplayer>"#
                .into(),
        };
        assert!(read(&path).unwrap().is_none());
        save(&path, &t).unwrap();
        for name in ["Alpha", "Beta"] {
            let copy = read(&path).unwrap().unwrap();
            let xml = crate::hqp::merge(
                &copy.xml,
                &[name.to_string()],
                &format!("<matrix_profile name=\"{name}\"/>"),
                8,
            )
            .unwrap();
            assert!(xml.contains(name));
            assert_eq!(xml.matches("matrix_profile").count(), 1);
            assert_eq!(copy.xml, t.xml);
        }
        t.outputs = 12;
        assert!(save(&path, &t).is_err());
        assert_eq!(read(&path).unwrap().unwrap().outputs, 8);
        fs::remove_file(&path).unwrap();
        fs::remove_dir(path.parent().unwrap()).unwrap();
    }
}
