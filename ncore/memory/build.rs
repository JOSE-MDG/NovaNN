//! Build script for the NovaNN Rust crate.
//!
//! Emits the compile-time GPU slot count read from the `NCORE_MAX_GPUS`
//! environment variable, which CMake forwards from the identically named
//! cache variable in the root `CMakeLists.txt`. The generated constant
//! bounds the per-device pool and engine-stream slot tables in the backend,
//! mirroring `NCORE_COMPILE_TIME_MAX_GPUS` on the C++ side.
//!
//! # Environment variables
//!
//! | Variable         | Required | Default | Description                              |
//! |------------------|----------|---------|------------------------------------------|
//! | `NCORE_MAX_GPUS` | no       | `16`    | Maximum GPU ordinals usable in one process. |

use std::fmt::Write as _;
use std::path::PathBuf;

fn main() {
    let raw = std::env::var("NCORE_MAX_GPUS").unwrap_or_else(|_| "16".to_string());
    let max_gpus: usize = match raw.trim().parse::<usize>() {
        Ok(value) if value >= 1 => value,
        _ => {
            println!("cargo:warning=NCORE_MAX_GPUS '{raw}' is not a positive integer; using 16");
            16
        }
    };

    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let mut content = String::new();
    let _ = writeln!(
        content,
        "/// Maximum GPU ordinals usable in one process (from `NCORE_MAX_GPUS`)."
    );
    let _ = writeln!(content, "pub const MAX_GPUS: usize = {max_gpus};");
    std::fs::write(out_dir.join("max_gpus.rs"), content).expect("write generated const");

    println!("cargo:rerun-if-env-changed=NCORE_MAX_GPUS");
    println!("cargo:rerun-if-changed=build.rs");
}
