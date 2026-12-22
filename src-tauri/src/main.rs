// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    if std::env::args_os().nth(1).is_some_and(|s| s == "--api") {
        phaseforge_lib::mcp::api_stdio();
        return;
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "--mcp") {
        phaseforge_lib::mcp::stdio();
        return;
    }
    phaseforge_lib::run();
}
