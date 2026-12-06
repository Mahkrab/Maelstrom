use super::*;

#[test]
fn neighbour_then_owner_policy_has_an_independent_rounding_counterexample() {
    // Norms are [1, 2^24, 1] in identity order. In binary32, inserting
    // the large owner before the last unit loses both units; owner-last keeps 2.
    let directions = SubstitutedDirections {
        owner: 1,
        owner_direction: Vec3::new(4096.0, 0.0, 0.0),
        neighbour_directions: vec![(0, Vec3::new(1.0, 0.0, 0.0)), (2, Vec3::new(1.0, 0.0, 0.0))],
    };
    let ordered = relaxed_multiplier(1.0, &directions, 4.0).unwrap();
    let fused = relaxed_multiplier_with_policy(
        1.0,
        &directions,
        4.0,
        MultiplierAccumulation::NeighboursThenOwnerV1,
    )
    .unwrap();
    assert_eq!(ordered.to_bits(), (-1.0_f32 / 16_777_220.0_f32).to_bits());
    assert_eq!(fused.to_bits(), (-1.0_f32 / 16_777_222.0_f32).to_bits());
    assert_ne!(ordered.to_bits(), fused.to_bits());
}
