//! Jacobi passes over one immutable position snapshot.

use super::{
    InteractionSets, JacobiStage, PbfParameters, active_from_validated_snapshot,
    density_constraint, directions_from_active, displacement_and_distance, interaction_row,
    normalised_density_from_active, relaxed_multiplier_with_policy, validate_snapshot,
};
use crate::{NumericalError, execution::Execution, kernel, math::Vec3, validation};

/// ### Calculates one complete Jacobi stage
///
/// The function reads `positions` without changing it. It calculates all
/// densities, constraints and multipliers first, then calculates every
/// correction from the same positions and the completed multiplier list.
///
/// ### Errors
///
/// Returns [`NumericalError`] when the position and interaction counts differ,
/// supplied interaction data is invalid, any position is non-finite, or any
/// density, constraint, multiplier, pressure or correction calculation fails.
pub fn compute_jacobi_stage(
    positions: &[Vec3],
    fixed_interactions: &InteractionSets,
    parameters: PbfParameters,
) -> Result<JacobiStage, NumericalError> {
    validate_snapshot(positions, fixed_interactions)?;
    let particle_count = positions.len();
    let mut active_sets = crate::storage::vector(particle_count)?;
    for particle in 0..particle_count {
        let fixed = interaction_row(particle, fixed_interactions)?;
        active_sets.push(active_from_validated_snapshot(
            particle,
            positions,
            fixed,
            parameters.support_radius,
        )?);
    }

    let mut normalised_densities = crate::storage::vector(particle_count)?;
    let mut constraints = crate::storage::vector(particle_count)?;
    let mut multipliers = crate::storage::vector(particle_count)?;

    for (particle, active) in active_sets.iter().enumerate() {
        let (density, constraint, multiplier) =
            particle_multiplier(particle, positions, active, parameters)?;
        normalised_densities.push(density);
        constraints.push(constraint);
        multipliers.push(multiplier);
    }

    // Corrections need both particles' multipliers, so finish the full list first.
    let mut corrections = crate::storage::vector(particle_count)?;
    for (particle, active) in active_sets.iter().enumerate() {
        corrections.push(particle_correction(
            particle,
            positions,
            active,
            &multipliers,
            parameters,
        )?);
    }

    Ok(JacobiStage {
        normalised_densities,
        constraints,
        multipliers,
        corrections,
    })
}

/// Calculates a complete stage using a reusable CPU resource.
///
/// Independent particles may run in any order, but each particle keeps its
/// ordered binary32 reductions. Active rows, multipliers and corrections finish
/// in separate passes. Errors retain the serial pass and particle precedence.
/// The input snapshot and interaction rows remain immutable, including on failure.
/// Validation and numerical errors are the same as [`compute_jacobi_stage`].
pub fn compute_jacobi_stage_with_execution(
    positions: &[Vec3],
    fixed_interactions: &InteractionSets,
    parameters: PbfParameters,
    execution: &Execution,
) -> Result<JacobiStage, NumericalError> {
    if execution.mode().is_serial() {
        return compute_jacobi_stage(positions, fixed_interactions, parameters);
    }
    validate_snapshot(positions, fixed_interactions)?;
    let count = positions.len();
    // Complete each pass before starting the next: even a later active-row
    // error takes precedence over an earlier particle multiplier error.
    let active_sets = execution.map(count, |particle| {
        active_from_validated_snapshot(
            particle,
            positions,
            interaction_row(particle, fixed_interactions)?,
            parameters.support_radius,
        )
    })?;
    let values = execution.map(count, |particle| {
        particle_multiplier(particle, positions, &active_sets[particle], parameters)
    })?;
    let mut normalised_densities = crate::storage::vector(count)?;
    let mut constraints = crate::storage::vector(count)?;
    let mut multipliers = crate::storage::vector(count)?;
    for (density, constraint, multiplier) in values {
        normalised_densities.push(density);
        constraints.push(constraint);
        multipliers.push(multiplier);
    }
    let corrections = execution.map(count, |particle| {
        particle_correction(
            particle,
            positions,
            &active_sets[particle],
            &multipliers,
            parameters,
        )
    })?;
    Ok(JacobiStage {
        normalised_densities,
        constraints,
        multipliers,
        corrections,
    })
}

fn particle_multiplier(
    particle: usize,
    positions: &[Vec3],
    active: &[usize],
    parameters: PbfParameters,
) -> Result<(f32, f32, f32), NumericalError> {
    let density =
        normalised_density_from_active(particle, positions, active, parameters.support_radius)?;
    let constraint = density_constraint(density, parameters.normalised_rest_density)?;
    let directions = directions_from_active(
        particle,
        positions,
        active,
        parameters.support_radius,
        parameters.normalised_rest_density,
    )?;
    let multiplier = relaxed_multiplier_with_policy(
        constraint,
        &directions,
        parameters.relaxation,
        parameters.multiplier_accumulation,
    )?;

    Ok((density, constraint, multiplier))
}

fn particle_correction(
    particle: usize,
    positions: &[Vec3],
    active: &[usize],
    multipliers: &[f32],
    parameters: PbfParameters,
) -> Result<Vec3, NumericalError> {
    let mut correction_sum = Vec3::ZERO;
    for &neighbour in active {
        let (displacement, distance) = displacement_and_distance(particle, neighbour, positions)?;
        let spiky = kernel::spiky_direction(displacement, parameters.support_radius)?;
        let pressure = parameters.artificial_pressure.evaluate(distance)?;
        let multiplier_pair = validation::finite_result(
            "pair multiplier sum",
            multipliers[particle] + multipliers[neighbour],
        )?;
        let coefficient =
            validation::finite_result("correction coefficient", multiplier_pair + pressure)?;
        let pair_correction =
            validation::finite_vector_result("pair correction contribution", spiky * coefficient)?;
        correction_sum = validation::finite_vector_result(
            "ordered correction sum",
            correction_sum + pair_correction,
        )?;
    }
    let reciprocal_rest_density = validation::finite_result(
        "reciprocal normalised rest density",
        1.0 / parameters.normalised_rest_density,
    )?;
    let correction = validation::finite_vector_result(
        "particle position correction",
        correction_sum * reciprocal_rest_density,
    )?;
    Ok(if parameters.correction_scale == 1.0 {
        correction
    } else {
        validation::finite_vector_result(
            "scaled position correction",
            correction * parameters.correction_scale,
        )?
    })
}
