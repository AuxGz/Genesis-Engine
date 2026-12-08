fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        // Tauri's Windows resource build reads the default ICO without tracking it.
        println!("cargo:rerun-if-changed=icons/icon.ico");
    }
    tauri_build::build()
}
