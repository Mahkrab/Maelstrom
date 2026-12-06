//! Private CUDA ABI settings and storage-layout calculations.

use super::{CudaError, ResolvedConfiguration, StepError, Vec3, array};

// Passed by value to the C++ bridge and PTX kernels. Keep field order and
// offsets in sync with native/abi/solver.h.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(in crate::cuda) struct Settings {
    pub(super) count: u32,
    pub(super) padded: u32,
    pub(super) planes: u32,
    pub(super) validate_pairs: u32,
    pub(super) timestep: f32,
    pub(super) radius: f32,
    pub(super) rest_density: f32,
    pub(super) relaxation: f32,
    pub(super) strength: f32,
    pub(super) reference_weight: f32,
    pub(super) exponent: f32,
    pub(super) correction_scale: f32,
    pub(super) mass: f32,
    pub(super) acceleration: [f32; 3],
    pub(super) width: f64,
    pub(super) stride: u32,
    pub(super) span: u32,
    pub(super) entries: u64,
    pub(super) xsph: f32,
    pub(super) vorticity: f32,
    pub(super) neighbour_layout: u32,
    pub(super) grid_min: [i64; 3],
    pub(super) grid_dims: [u32; 3],
    pub(super) grid_cells: u32,
    pub(super) tile_base: u64,
    pub(super) spatial_order: u32,
    pub(super) multiplier_accumulation: u32,
}
const _: () = {
    assert!(size_of::<Settings>() == 160 && align_of::<Settings>() == 8);
    assert!(std::mem::offset_of!(Settings, width) == 64);
    assert!(std::mem::offset_of!(Settings, grid_min) == 104);
    assert!(std::mem::offset_of!(Settings, tile_base) == 144);
    assert!(std::mem::offset_of!(Settings, multiplier_accumulation) == 156);
};

pub(super) fn settings(
    configuration: &ResolvedConfiguration,
    count: usize,
    planes: usize,
) -> Result<Settings, StepError> {
    let count = u32::try_from(count).map_err(|_| CudaError::Capacity)?;
    let padded = count
        .max(1)
        .checked_next_power_of_two()
        .ok_or(CudaError::Capacity)?;
    let planes = u32::try_from(planes).map_err(|_| CudaError::Capacity)?;
    let model = &configuration.numerical;
    let derived = &configuration.derived;
    let parameters = configuration.pbf_parameters()?;
    Ok(Settings {
        count,
        padded,
        planes,
        timestep: model.fixed_timestep_s,
        radius: derived.support_radius_m,
        rest_density: derived.normalised_rest_density_per_m3,
        relaxation: parameters.relaxation(),
        strength: parameters.artificial_pressure().strength(),
        reference_weight: crate::kernel::poly6(
            parameters.artificial_pressure().reference_separation(),
            derived.support_radius_m,
        )?,
        exponent: parameters.artificial_pressure().exponent(),
        correction_scale: model.correction_scale,
        multiplier_accumulation: u32::from(
            model.multiplier_accumulation
                == crate::config::MultiplierAccumulation::NeighboursThenOwnerV1,
        ),
        mass: derived.particle_mass_kg,
        xsph: if model.xsph_viscosity_enabled {
            model.xsph_viscosity_coefficient
        } else {
            0.0
        },
        vorticity: if model.vorticity_confinement_enabled {
            model.vorticity_confinement_strength_m_s
        } else {
            0.0
        },
        acceleration: array(model.external_acceleration_m_s2),
        ..Default::default()
    })
}

// Dense-grid admission is bounded both absolutely and relative to occupied
// particles. Sparse volumes retain the existing sorted GPU path. Width is the
// shared exact power of two >= radius, keeping the adjacent-cell radius at one.
pub(super) const MAX_GRID_CELLS: u64 = 16 * 1024 * 1024;
pub(super) fn tile_base(s: Settings) -> usize {
    if s.tile_base == 0 {
        s.padded as usize * 4
    } else {
        s.tile_base as usize
    }
}
pub(super) fn configure_grid(s: &mut Settings, lower: Vec3, upper: Vec3) {
    if s.count == 0 || !s.width.is_finite() || s.width < f64::from(s.radius) || s.width <= 0.0 {
        return;
    }
    let mut cells = 1_u64;
    for (axis, (low, high)) in array(lower).into_iter().zip(array(upper)).enumerate() {
        let lo = (f64::from(low) / s.width).floor();
        let hi = (f64::from(high) / s.width).floor();
        // The width policy bounds live coordinates by 2^50. Check before any
        // integer cast so this helper also rejects malformed/extreme settings.
        if !lo.is_finite()
            || !hi.is_finite()
            || lo < -(1_i64 << 51) as f64
            || hi > (1_i64 << 51) as f64
            || lo > hi
        {
            return;
        }
        let dimension = hi as i64 - lo as i64 + 1;
        let Ok(dimension) = u32::try_from(dimension) else {
            return;
        };
        let Some(product) = cells.checked_mul(u64::from(dimension)) else {
            return;
        };
        cells = product;
        if cells > MAX_GRID_CELLS || cells > (u64::from(s.count) * 8).max(4096) {
            return;
        }
        s.grid_min[axis] = lo as i64;
        s.grid_dims[axis] = dimension;
    }
    s.grid_cells = cells as u32;
    let words = 3 * cells + 1 + 2 * u64::from(s.count) + (cells + 1).div_ceil(256);
    s.tile_base = words.div_ceil(2);
}

pub(super) fn max_index_bytes(s: Settings) -> Result<usize, CudaError> {
    let n = u128::from(s.count);
    let cells = u128::from(MAX_GRID_CELLS).min((n * 8).max(4096));
    let words = 3 * cells + 1 + 2 * n + (cells + 1).div_ceil(256);
    let grid = (words.div_ceil(2) + n.div_ceil(32) + 1) * 8;
    let limit = grid.max(u128::from(s.padded) * 64);
    usize::try_from(limit)
        .ok()
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or(CudaError::Capacity)
}

// Slots match SolverBuffers pointer order; the bridge checks the same capacities
// before launching. u128 arithmetic prevents overflow before the isize limit.
pub(super) fn storage_sizes(s: Settings) -> Result<[usize; 16], CudaError> {
    let n = u128::from(s.count);
    let velocity = if n == 0 { 0 } else { n * 12 + 16 };
    let sizes = [
        n * 12,
        velocity,
        n * 12,
        velocity,
        n * 4,
        n * 4,
        n * 4,
        (n * 12).max(32),
        // Candidate scratch first holds three Jacobi scalars and a deferred
        // error word; position/velocity candidates later use its vector prefix.
        n * 16,
        u128::from(s.planes) * 16,
        if s.grid_cells == 0 {
            u128::from(s.padded) * 64
        } else {
            (u128::from(s.tile_base) + u128::from(s.count).div_ceil(32) + 1) * 8
        },
        u128::from(s.entries) * 4,
        n * 4,
        (n + 1) * 8,
        if s.spatial_order != 0 { n * 12 } else { 0 },
        if s.spatial_order != 0 { n * 12 } else { 0 },
    ];
    let mut output = [0; 16];
    for (out, size) in output.iter_mut().zip(sizes) {
        *out = usize::try_from(size)
            .ok()
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or(CudaError::Capacity)?;
    }
    Ok(output)
}
