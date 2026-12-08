fn main() {
    // Only this script and the Cargo target affect its output. Embedded PTX
    // and Rust sources already invalidate rustc through dependency info.
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-env=GENESIS_TARGET={}",
        std::env::var("TARGET").unwrap()
    );
}
