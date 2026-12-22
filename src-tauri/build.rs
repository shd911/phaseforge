fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=src/HqpAgent.swift");
        let dest = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("hqp-agent");
        let arch = match std::env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
            "aarch64" => "arm64",
            "x86_64" => "x86_64",
            _ => panic!("unsupported macOS architecture"),
        };
        let status = std::process::Command::new("/usr/bin/swiftc")
            .args([
                "-O",
                "-target",
                &format!("{arch}-apple-macosx12.0"),
                "src/HqpAgent.swift",
                "-o",
            ])
            .arg(&dest)
            .arg("-module-cache-path")
            .arg(dest.with_file_name("swift-modules"))
            .status()
            .expect("Swift compiler for HQPlayer agent");
        assert!(status.success(), "HQPlayer agent build failed");
    }
    tauri_build::build()
}
