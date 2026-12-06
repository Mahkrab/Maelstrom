//! Spatial storage changes neither ordered arithmetic nor accepted ownership.
use super::*;

fn particles(count: usize) -> Vec<Particle> {
    (0..count)
        .map(|i| {
            // Reverse neighbouring chunks so stable identities and cell order
            // differ, including in a partial final warp.
            let j = count - 1 - i;
            Particle {
                identity: 100 + 3 * i as u64,
                position_m: Vec3::new(
                    (j % 11) as f32 * 0.047,
                    (j / 11 % 9) as f32 * 0.047 + 0.2,
                    (j / 99) as f32 * 0.047,
                ),
                velocity_m_s: Vec3::new((i % 3) as f32 * 0.001, -0.01, 0.0),
            }
        })
        .collect()
}

fn assert_exact(a: &CudaStepOutput, b: &CudaStepOutput) {
    assert_eq!(a.particles.len(), b.particles.len());
    for (a, b) in a.particles.iter().zip(&b.particles) {
        assert_eq!(a.identity, b.identity);
        for (a, b) in array(a.position_m)
            .into_iter()
            .chain(array(a.velocity_m_s))
            .zip(array(b.position_m).into_iter().chain(array(b.velocity_m_s)))
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    assert_eq!(a.cfl.maximum_speed.to_bits(), b.cfl.maximum_speed.to_bits());
    assert_eq!(a.cfl.limit, b.cfl.limit);
    assert_eq!(a.cfl.warning, b.cfl.warning);
    assert_eq!(a.planes_checked, b.planes_checked);
}

#[test]
#[ignore = "requires an explicitly selected CUDA hardware test run"]
fn hardware_neighbour_then_owner_intermediates_cover_spatial_tiles_and_coincidences() {
    let overlay = crate::config::parse_configuration_overlay(
        "[numerical]\nmultiplier_accumulation=\"neighbours_then_owner_v1\"",
    )
    .unwrap();
    let config =
        crate::config::resolve_effective_configuration(None, None, Some(&overlay)).unwrap();
    for threads in [32, 64, 128, 256] {
        for sorted in [false, true] {
            for spatial in [false, true] {
                for tiled in [false, true] {
                    for count in [0, 1, 33, 258] {
                        let mut input = particles(count);
                        if count == 258 {
                            for p in &mut input {
                                p.position_m = Vec3::ZERO;
                            }
                        }
                        let initial: Vec<_> = input.iter().map(|p| p.position_m).collect();
                        let rows = crate::neighbours::brute_force(
                            &initial,
                            config.derived.support_radius_m,
                        )
                        .unwrap();
                        let mut gpu = CudaSolver::new(0, threads).unwrap();
                        gpu.force_sorted = sorted;
                        let mut s = settings(&config, count, 0).unwrap();
                        s.spatial_order = if spatial && count != 0 { 2 } else { 0 };
                        s.neighbour_layout = u32::from(tiled);
                        gpu.prepare(s, &input, &[]).unwrap();
                        gpu.context
                            .inner
                            .upload(2, &initial.iter().copied().map(array).collect::<Vec<_>>())
                            .unwrap();
                        gpu.discover(&mut s, &initial).unwrap();
                        let order = if spatial {
                            gpu.context.inner.download::<u32>(15, count * 3).unwrap()[..count]
                                .to_vec()
                        } else {
                            (0..count as u32).collect()
                        };
                        for displaced in [false, true] {
                            let current: Vec<_> = initial
                                .iter()
                                .enumerate()
                                .map(|(i, &p)| {
                                    if displaced && i % 3 == 1 {
                                        p + Vec3::new(1.0, 0.0, 0.0)
                                    } else {
                                        p
                                    }
                                })
                                .collect();
                            let expected = crate::fluid::compute_jacobi_stage(
                                &current,
                                &rows,
                                config.pbf_parameters().unwrap(),
                            )
                            .unwrap();
                            let physical: Vec<_> = order
                                .iter()
                                .map(|&id| array(current[id as usize]))
                                .collect();
                            gpu.context.inner.upload(2, &physical).unwrap();
                            gpu.group(s, 5).unwrap();
                            for (slot, values) in [
                                (4, expected.normalised_densities),
                                (5, expected.constraints),
                                (6, expected.multipliers),
                            ] {
                                let actual =
                                    gpu.context.inner.download::<f32>(slot, count).unwrap();
                                for (lane, &id) in order.iter().enumerate() {
                                    assert_eq!(
                                        actual[lane].to_bits(),
                                        values[id as usize].to_bits(),
                                        "block {threads}, sorted {sorted}, spatial {spatial}, tiled {tiled}, count {count}, displaced {displaced}, slot {slot}, id {id}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn spatial_scratch_is_linear_and_absent_for_identity_layout() {
    for count in [0, 1, 33, 1 << 22] {
        let mut s = Settings {
            count,
            padded: count.max(1).next_power_of_two(),
            ..Default::default()
        };
        assert_eq!(&storage_sizes(s).unwrap()[14..], &[0, 0]);
        s.spatial_order = 2;
        assert_eq!(
            &storage_sizes(s).unwrap()[14..],
            &[count as usize * 12, count as usize * 12]
        );
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA hardware test run"]
fn hardware_spatial_members_and_self_slots_match_independent_complete_rows() {
    let config = crate::config::resolve_effective_configuration(None, None, None).unwrap();
    let cases = [
        particles(33),
        (0..258)
            .map(|i| Particle {
                identity: i,
                position_m: Vec3::ZERO,
                velocity_m_s: Vec3::ZERO,
            })
            .collect(),
        (0..33)
            .map(|i| Particle {
                identity: i,
                position_m: Vec3::new(i as f32 * 0.4, 0.0, 0.0),
                velocity_m_s: Vec3::ZERO,
            })
            .collect(),
    ];
    for threads in [32, 128, 256] {
        for sorted in [false, true] {
            for tiled in [false, true] {
                for input in &cases {
                    let mut gpu = CudaSolver::new(0, threads).unwrap();
                    gpu.force_sorted = sorted;
                    let n = input.len();
                    let points: Vec<_> = input.iter().map(|p| p.position_m).collect();
                    let mut s = settings(&config, n, 0).unwrap();
                    s.spatial_order = 2;
                    s.neighbour_layout = u32::from(tiled);
                    gpu.prepare(s, input, &[]).unwrap();
                    let original: Vec<_> = points.iter().copied().map(array).collect();
                    gpu.context.inner.upload(2, &original).unwrap();
                    let oracle = crate::neighbours::brute_force(&points, s.radius).unwrap();
                    let largest = (0..n)
                        .map(|i| oracle.for_particle(i).unwrap().len())
                        .max()
                        .unwrap_or(0);
                    // The oracle bulk-downloads tiled storage, including unused
                    // padding which production never reads. Initialise that
                    // fixture-only padding; UINT_MAX also catches any member
                    // that discovery or conversion incorrectly leaves unwritten.
                    let bound = if tiled {
                        n.div_ceil(32) * 32 * largest
                    } else {
                        n * largest
                    };
                    gpu.context
                        .inner
                        .upload(11, &vec![u32::MAX; bound])
                        .unwrap();
                    gpu.discover(&mut s, &points).unwrap();
                    assert!(s.entries as usize <= bound);
                    let order = gpu.context.inner.download::<u32>(15, n * 3).unwrap();
                    let offsets = gpu.context.inner.download::<u64>(13, n + 1).unwrap();
                    let members = gpu
                        .context
                        .inner
                        .download::<u32>(11, s.entries as usize)
                        .unwrap();
                    let positions = gpu.context.inner.download::<[f32; 3]>(2, n).unwrap();
                    let tiles = if tiled {
                        gpu.context
                            .inner
                            .download_at::<u64>(10, tile_base(s), n.div_ceil(32) + 1)
                            .unwrap()
                    } else {
                        vec![]
                    };
                    for slot in 0..n {
                        let owner = order[slot] as usize;
                        assert!(owner < n);
                        assert_eq!(order[n + owner] as usize, slot);
                        assert_eq!(positions[slot], original[owner]);
                        let actual: Vec<_> = (0..(offsets[owner + 1] - offsets[owner]) as usize)
                            .map(|k| {
                                let at = if tiled {
                                    tiles[slot / 32] as usize + slot % 32 + k * 32
                                } else {
                                    offsets[owner] as usize + k
                                };
                                let member = members[at] as usize;
                                assert!(member < n);
                                order[member] as usize
                            })
                            .collect();
                        assert_eq!(actual, oracle.for_particle(owner).unwrap());
                        assert_eq!(
                            order[2 * n + slot] as usize,
                            actual.iter().filter(|&&j| j < owner).count()
                        );
                    }
                    assert_eq!(
                        gpu.context.inner.download::<[f32; 3]>(0, n).unwrap(),
                        original
                    );
                    gpu.operation(s, 34).unwrap();
                    assert_eq!(
                        gpu.context.inner.download::<[f32; 3]>(2, n).unwrap(),
                        original
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA hardware test run"]
fn hardware_spatial_layout_matches_identity_with_effects_indices_and_tail_rows() {
    for policy in [
        crate::config::MultiplierAccumulation::Ordered,
        crate::config::MultiplierAccumulation::NeighboursThenOwnerV1,
    ] {
        let overlay = crate::config::parse_configuration_overlay(
        "[numerical]\nrefine_timestep=4\nxsph_viscosity_enabled=true\nxsph_viscosity_coefficient=0.01\nvorticity_confinement_enabled=true\nvorticity_confinement_strength_m_s=0.1",
    )
    .unwrap();
        let mut config =
            crate::config::resolve_effective_configuration(None, None, Some(&overlay)).unwrap();
        config.numerical.multiplier_accumulation = policy;
        for threads in [32, 64, 128, 256] {
            for sorted in [false, true] {
                for count in [0, 1, 31, 33, 257] {
                    let mut control = CudaSolver::new(0, threads).unwrap();
                    let mut spatial = CudaSolver::new(0, threads).unwrap();
                    control.force_sorted = sorted;
                    spatial.force_sorted = sorted;
                    control.spatial_layout = ParticleLayout::Identity;
                    spatial.spatial_layout = ParticleLayout::Spatial;
                    let mut accepted = particles(count);
                    for _ in 0..5 {
                        let a = control
                            .step(
                                &config,
                                &accepted,
                                &[],
                                &mut || false,
                                &mut StageClock::<false>::new(),
                            )
                            .unwrap();
                        let b = spatial
                            .step(
                                &config,
                                &accepted,
                                &[],
                                &mut || false,
                                &mut StageClock::<false>::new(),
                            )
                            .unwrap();
                        assert_exact(&a, &b);
                        control.accept().unwrap();
                        spatial.accept().unwrap();
                        let previous = std::mem::replace(&mut accepted, a.particles);
                        control.recycle_host_particles(previous);
                        spatial.recycle_host_particles(b.particles);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA hardware test run"]
fn hardware_spatial_cancellation_restores_identity_inputs_on_retry() {
    for policy in [
        crate::config::MultiplierAccumulation::Ordered,
        crate::config::MultiplierAccumulation::NeighboursThenOwnerV1,
    ] {
        let overlay =
            crate::config::parse_configuration_overlay("[numerical]\nrefine_timestep=4").unwrap();
        let mut config =
            crate::config::resolve_effective_configuration(None, None, Some(&overlay)).unwrap();
        config.numerical.multiplier_accumulation = policy;
        let accepted = particles(257);
        let mut control = CudaSolver::new(0, 128).unwrap();
        control.spatial_layout = ParticleLayout::Identity;
        let expected = control
            .step(
                &config,
                &accepted,
                &[],
                &mut || false,
                &mut StageClock::<false>::new(),
            )
            .unwrap();
        for sorted in [false, true] {
            for stop in [1, 2, 3, 4, 5, 12, 19] {
                let mut spatial = CudaSolver::new(0, 128).unwrap();
                spatial.spatial_layout = ParticleLayout::Spatial;
                spatial.force_sorted = sorted;
                let mut polls = 0;
                let result = spatial.step(
                    &config,
                    &accepted,
                    &[],
                    &mut || {
                        polls += 1;
                        polls == stop
                    },
                    &mut StageClock::<false>::new(),
                );
                assert!(matches!(result, Err(StepError::Cancelled)));
                let original = spatial
                    .context
                    .inner
                    .download::<[f32; 3]>(0, accepted.len())
                    .unwrap();
                assert_eq!(
                    original,
                    accepted
                        .iter()
                        .map(|p| array(p.position_m))
                        .collect::<Vec<_>>()
                );
                let actual = spatial
                    .step(
                        &config,
                        &accepted,
                        &[],
                        &mut || false,
                        &mut StageClock::<false>::new(),
                    )
                    .unwrap();
                assert_exact(&expected, &actual);
                spatial.accept().unwrap();
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected CUDA hardware test run"]
fn hardware_spatial_discovery_failure_keeps_original_particle_priority() {
    let config = crate::config::resolve_effective_configuration(None, None, None).unwrap();
    // Only owners 1 and 2 overflow their squared distance. Spatial order starts
    // with owner 2, so treating a discovery identity as a physical slot would
    // report the wrong first owner even though successful trajectories match.
    let points = [
        Vec3::ZERO,
        Vec3::new(1e19, 0.0, 0.0),
        Vec3::new(-1e19, 0.0, 0.0),
    ];
    let input: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(i, &position_m)| Particle {
            identity: i as u64,
            position_m,
            velocity_m_s: Vec3::ZERO,
        })
        .collect();
    for sorted in [false, true] {
        for threads in [32, 128, 256] {
            let mut gpu = CudaSolver::new(0, threads).unwrap();
            gpu.force_sorted = sorted;
            let mut s = settings(&config, input.len(), 0).unwrap();
            s.spatial_order = 2;
            s.width = 2.0_f64.powi(64);
            s.validate_pairs = 1;
            gpu.prepare(s, &input, &[]).unwrap();
            gpu.context.inner.upload(2, &points.map(array)).unwrap();
            gpu.select_grid(&mut s, points[2], points[1]);
            gpu.reserve_index(s).unwrap();
            if s.grid_cells != 0 {
                gpu.context.inner.launch(s, 26, threads).unwrap();
            } else {
                gpu.operation(s, 2).unwrap();
                gpu.context.inner.launch(s, 13, threads).unwrap();
            }
            gpu.operation(s, 33).unwrap();
            assert_eq!(
                gpu.context.inner.prefix(s, threads, true).unwrap(),
                (1_u64 << 32) | 2
            );
            assert_eq!(
                gpu.context.inner.download::<[f32; 3]>(0, 3).unwrap(),
                points.map(array)
            );
        }
    }
}
