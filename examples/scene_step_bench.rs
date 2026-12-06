//! Complete accepted-step timing after an explicit scene evolution prefix.
use maelstrom::{
    execution::ExecutionMode, neighbours::SearchBackend, scene::load_resolved_scene,
    simulation::Simulation,
};
use sha2::{Digest, Sha256};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: scene_step_bench SCENE STEPS WARMUP EVOLUTION_PREFIX".into());
    }
    let scene = load_resolved_scene(std::path::Path::new(&args[1]), None)?;
    let config = scene.configuration.clone();
    let count = scene.particles.len();
    let steps = args[2].parse::<usize>()?;
    let warmup = args[3].parse::<usize>()?;
    let prefix = args[4].parse::<usize>()?;
    if warmup != 5 || steps == 0 || steps > 100_000 || prefix > 100_000 {
        return Err(
            "requires five warm-up steps, 1..=100000 measured steps and prefix <= 100000".into(),
        );
    }
    let mut simulation = Simulation::from_scene_with_execution(
        &scene,
        SearchBackend::UniformGrid,
        ExecutionMode::Cuda {
            device: 0,
            threads: 128,
        },
    )?;
    for _ in 0..prefix + warmup {
        let _ = simulation.step()?;
    }
    let profile = std::env::var_os("MAELSTROM_GRID_BENCH_PROFILE").is_some();
    let mut outcomes = Vec::new();
    let mut times = Vec::new();
    let mut stage_times = Vec::new();
    for _ in 0..steps {
        let (outcome, measurement) =
            simulation.step_measured_with_cancellation(profile, || false)?;
        outcomes.push(outcome);
        times.push(measurement.total_s);
        stage_times.push(measurement.stages);
    }
    // Final state hashing is outside solver clocks. Compare matched policies
    // including every position and velocity, independent of timing variability.
    let mut hash = Sha256::new();
    for particle in simulation.snapshot().particles() {
        hash.update(particle.identity.to_le_bytes());
        for value in [
            particle.position_m.x,
            particle.position_m.y,
            particle.position_m.z,
            particle.velocity_m_s.x,
            particle.velocity_m_s.y,
            particle.velocity_m_s.z,
        ] {
            hash.update(value.to_bits().to_le_bytes());
        }
    }
    let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let mut diagnostics = Sha256::new();
    for outcome in outcomes {
        diagnostics.update(outcome.completed_steps.to_le_bytes());
        diagnostics.update(outcome.cfl.maximum_speed.to_bits().to_le_bytes());
        match outcome.cfl.limit {
            maelstrom::diagnostics::CflLimit::Unbounded => diagnostics.update([0]),
            maelstrom::diagnostics::CflLimit::Finite(value) => {
                diagnostics.update([1]);
                diagnostics.update(value.to_bits().to_le_bytes());
            }
        }
        diagnostics.update([u8::from(outcome.cfl.warning)]);
    }
    let diagnostics_digest: String = diagnostics
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!(
        "{}",
        serde_json::json!({
            "policy": std::env::var("MAELSTROM_CUDA_SPATIAL_INDEX").unwrap_or_else(|_| "grid".into()),
            "particles": count, "scene": args[1], "distribution": "viewer-scene", "evolution_prefix_steps": prefix, "warmup_steps": warmup, "steps_s": times, "stage_times": stage_times,
            "accepted_state_sha256": digest, "diagnostics_sha256": diagnostics_digest, "solver_iterations": config.numerical.solver_iterations,
            "timestep_s": config.numerical.fixed_timestep_s, "support_radius_m": config.derived.support_radius_m,
            "source_sha256": env!("MAELSTROM_EXPORT_SOURCE"),
            "multiplier_accumulation": config.numerical.multiplier_accumulation,
        })
    );
    Ok(())
}
