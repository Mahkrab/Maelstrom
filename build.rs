//! Generate the bundled catalogue and build the selected backend.

use std::{env, fs, path::PathBuf};

#[path = "build_support/bundled.rs"]
mod bundled;
#[path = "build_support/cuda.rs"]
mod cuda;
#[path = "build_support/identity.rs"]
mod identity;

fn main() {
    // Watch the directories so a new bundled input also regenerates the catalogue.
    for directory in ["scenes", "config", "build_support"] {
        println!("cargo:rerun-if-changed={directory}");
    }
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Cargo manifest directory"));
    let catalogue = bundled::generate(&root).expect("generate bundled scene catalogue");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    fs::write(out.join("bundled_inputs.rs"), catalogue).expect("write bundled scene catalogue");
    identity::export();
    cuda::build(&out);
}
