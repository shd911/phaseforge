//! Private test process for the JS dispatcher suite. Never linked into Studio.
use super::*;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
fn arg<T: serde::de::DeserializeOwned>(v: &Value, k: &str) -> T {
    serde_json::from_value(v[k].clone()).unwrap()
}
#[test]
#[ignore = "started only by the isolated two-protocol test"]
fn disk_round_trip() {
    let root = std::env::temp_dir().join(format!("ff-disk-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let root = root.canonicalize().unwrap();
    let dir = root.join("test");
    let file = dir.join("test.pfproj").to_str().unwrap().to_owned();
    let mut export = None;
    let emit = |v: Value| {
        println!("FFDISK{v}");
        std::io::stdout().flush().unwrap();
    };
    emit(json!(root));
    for line in std::io::stdin().lock().lines() {
        let v: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let args = &v["args"];
        let response = tauri::async_runtime::block_on(async {
            match v["cmd"].as_str().unwrap() {
                "check_path_exists" => {
                    let path:String=arg(args,"path");
                    assert!(std::path::Path::new(&path).starts_with(&root));
                    json!(project::check_path_exists(path).unwrap())
                }
                "create_project_folder" => {
                    assert_eq!(args["parentDir"], json!(root));
                    assert_eq!(args["projectName"], "test");
                    json!(
                        project::create_project_folder(root.display().to_string(), "test".into())
                            .await
                            .unwrap()
                    )
                }
                "save_project" => {
                    assert_eq!(args["path"], file);
                    project::save_project(
                        file.clone(),
                        serde_json::from_value(args["project"].clone()).unwrap(),
                    )
                    .await
                    .unwrap();
                    Value::Null
                }
                "load_project" => {
                    assert_eq!(args["path"], file);
                    json!(project::load_project(file.clone()).await.unwrap())
                }
                "mcp_export_dir" => {
                    assert_eq!(args["projectDir"], json!(dir));
                    export = Some(mcp::local::mcp_export_dir(dir.display().to_string()).unwrap());
                    json!(export)
                }
                "compute_impulse" => json!(compute_impulse(
                    arg(args, "freq"), arg(args, "magnitude"), arg(args, "phase"), arg(args,"sampleRate")
                ).await.unwrap()),
                "compute_section_ring" => json!(compute_section_ring(
                    arg(args, "config"), arg(args, "isLowPass"), arg(args, "sampleRate")
                ).await.unwrap()),
                "evaluate_target" => json!(evaluate_target(arg(args, "target"), arg(args, "freq"))
                    .await
                    .unwrap()),
                "compute_cross_section" => json!(compute_cross_section(
                    arg(args, "freq"),
                    arg(args, "highPass"),
                    arg(args, "lowPass"),
                    arg(args, "lowShelf"),
                    arg(args, "highShelf"),
                    arg(args, "tiltDbPerOctave"),
                    arg(args, "tiltRefFreq"),
                    arg(args, "sampleRate")
                )
                .await
                .unwrap()),
                "compute_target_hilbert_phase" => json!(compute_target_hilbert_phase(
                    arg(args, "freq"),
                    arg(args, "highPass"),
                    arg(args, "lowPass"),
                    arg(args, "tiltDbPerOctave"),
                    arg(args, "tiltRefFreq"),
                    arg(args, "sampleRate")
                )
                .await
                .unwrap()),
                "generate_band_fir" => json!(generate_band_fir(
                    arg(args, "target"),
                    arg(args, "peq"),
                    arg(args, "settings"),
                    arg(args, "omitImpulse"),
                    arg(args, "phaseTrims"),
                    arg(args, "inspectAt")
                )
                .await
                .unwrap()),
                "evaluate_target_standalone" => {
                    assert_eq!(args["nPoints"], 512);
                    let range = (arg::<u32>(args,"fMin"), arg::<u32>(args,"fMax"));
                    assert!(matches!(range, (10, 24000) | (5, 40000)));
                    json!(evaluate_target_standalone(
                        serde_json::from_value(args["target"].clone()).unwrap(),
                        Some(512),
                        Some(range.0 as f64),
                        Some(range.1 as f64)
                    )
                    .await
                    .unwrap())
                }
                "export_target_txt" => {
                    let path = args["path"].as_str().unwrap();
                    assert_eq!(path, format!("{}/target.txt", export.as_ref().unwrap()));
                    export::export_target_txt(
                        serde_json::from_value(args["freq"].clone()).unwrap(),
                        serde_json::from_value(args["magnitude"].clone()).unwrap(),
                        path.into(),
                    )
                    .await
                    .unwrap();
                    Value::Null
                }
                "export_fir_wav" => {
                    let path = args["path"].as_str().unwrap();
                    assert_eq!(
                        std::path::Path::new(path).parent().unwrap(),
                        std::path::Path::new(export.as_ref().unwrap())
                    );
                    json!(export_fir_wav(
                        serde_json::from_value(args["impulse"].clone()).unwrap(),
                        args["sampleRate"].as_f64().unwrap(),
                        path.into()
                    )
                    .await
                    .unwrap())
                }
                _ => panic!("unexpected request {}", v["cmd"]),
            }
        });
        emit(response);
    }
    std::fs::remove_dir_all(root).unwrap();
}
