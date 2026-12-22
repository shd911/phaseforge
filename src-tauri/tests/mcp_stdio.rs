//! Exercise the actual stdio entry point without opening an app or project.
use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

fn run(requests: &[Value], oversized: bool) -> Vec<Value> {
    run_mode(requests, oversized, "--mcp")
}
fn run_mode(requests: &[Value], oversized: bool, mode: &str) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_phaseforge"))
        .arg(mode)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("Studio MCP process");
    let mut input = child.stdin.take().unwrap();
    if oversized {
        input.write_all(&vec![b'x'; 1_048_590]).unwrap();
        writeln!(input).unwrap();
    }
    for req in requests {
        writeln!(input, "{req}").unwrap();
    }
    drop(input);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).expect("only JSON-RPC on stdout"))
        .collect()
}

#[test]
fn classic_initialize_and_notification() {
    let replies = run(
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"test","version":"1"}}}),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            json!({"jsonrpc":"2.0","id":2,"method":"prompts/list"}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"unknown"}}),
        ],
        false,
    );
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[0]["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(replies[1]["result"]["prompts"].as_array().unwrap().len(), 3);
    assert_eq!(replies[2]["error"]["code"], -32602);
}

#[test]
fn stateless_catalog_after_excessive_input() {
    let params = json!({"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28"}});
    let replies = run(
        &[
            json!({"jsonrpc":"2.0","id":"d","method":"server/discover","params":params}),
            json!({"jsonrpc":"2.0","id":"t","method":"tools/list","params":params}),
            json!({"jsonrpc":"2.0","id":"r","method":"resources/list","params":params}),
        ],
        true,
    );
    assert_eq!(replies.len(), 4);
    assert_eq!(replies[0]["error"]["code"], -32700);
    for reply in &replies[1..] {
        let r = &reply["result"];
        assert_eq!(r["resultType"], "complete");
        assert_eq!(r["cacheScope"], "public");
        assert!(r["ttlMs"].is_u64());
        assert_eq!(
            r["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
            "phaseforge-studio"
        );
    }
    let tools = replies[2]["result"]["tools"].as_array().unwrap();
    let catalog:serde_json::Value=serde_json::from_str(include_str!("../../src/mcp/tools.json")).unwrap();
    assert_eq!(tools.len(), catalog.as_array().unwrap().len());
    for spec in catalog.as_array().unwrap() {
        assert_eq!(spec["outputSchema"]["type"], "object", "{}", spec["name"]);
        assert!(spec["outputSchema"]["properties"].as_object().unwrap().len() > 1);
        assert!(tools.contains(spec));
    }
    let api = run_mode(
        &[json!({"jsonrpc":"2.0","id":1,"method":"v1/schema"})],
        false,
        "--api",
    );
    assert_eq!(api[0]["result"]["tools"].as_array().unwrap(), tools);
    for name in [
        "rew_capture_check",
        "rew_capture_open",
        "fdtd_preview",
        "studio_diagnostics",
        "hqp_playlist_prepare",
        "hqp_profile",
        "rew_watch",
    ] {
        assert!(tools.iter().any(|t| t["name"] == name));
    }
    assert_eq!(
        replies[3]["result"]["resources"].as_array().unwrap().len(),
        4
    );
}
