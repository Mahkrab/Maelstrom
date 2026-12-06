//! Save exact accepted observations for independent numerical-policy audits.
//! These runs are separate from ordinary performance measurements.
use maelstrom::{
    execution::ExecutionMode,
    neighbours::SearchBackend,
    scene::load_resolved_scene,
    simulation::{Simulation, Snapshot},
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

fn save(snapshot: &Snapshot, path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let mut output = BufWriter::new(File::create_new(path)?);
    let mut hash = Sha256::new();
    // Existing independent binary64 auditor consumes all positions then velocities.
    for velocity in [false, true] {
        for p in snapshot.particles() {
            let v = if velocity {
                p.velocity_m_s
            } else {
                p.position_m
            };
            for value in [v.x, v.y, v.z] {
                let bytes = value.to_le_bytes();
                output.write_all(&bytes)?;
                hash.update(bytes);
            }
        }
    }
    output.flush()?;
    Ok(hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: multiplier_policy_audit SCENE STEPS CADENCE OUTPUT_DIRECTORY".into());
    }
    let scene = load_resolved_scene(Path::new(&args[1]), None)?;
    let steps: usize = args[2].parse()?;
    let cadence: usize = args[3].parse()?;
    if steps == 0 || steps > 100_000 || cadence == 0 {
        return Err("invalid step/cadence bounds".into());
    }
    let root = Path::new(&args[4]);
    std::fs::create_dir(root)?;
    let mut simulation = Simulation::from_scene_with_execution(
        &scene,
        SearchBackend::UniformGrid,
        ExecutionMode::Cuda {
            device: 0,
            threads: 128,
        },
    )?;
    let mut samples = vec![
        serde_json::json!({"step": 0, "sha256": save(simulation.snapshot(), &root.join("state-0.bin"))?}),
    ];
    let mut warnings = 0;
    for step in 1..=steps {
        warnings += usize::from(simulation.step()?.cfl.warning);
        if step % cadence == 0 || step == steps {
            samples.push(serde_json::json!({"step": step, "sha256": save(simulation.snapshot(), &root.join(format!("state-{step}.bin")))?}));
        }
    }
    let metadata = serde_json::json!({
        "source_sha256": env!("MAELSTROM_EXPORT_SOURCE"), "scene": args[1],
        "numerical": scene.configuration.numerical, "derived": scene.configuration.derived,
        "planes": scene.planes.iter().map(|p| serde_json::json!({"normal": p.normal(), "offset_m": p.offset()})).collect::<Vec<_>>(),
        "particles": scene.particles.len(), "steps": steps, "warning_steps": warnings, "samples": samples,
    });
    serde_json::to_writer_pretty(File::create_new(root.join("metadata.json"))?, &metadata)?;
    println!("{metadata}");
    Ok(())
}
