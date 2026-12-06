//! # Versioned numerical configuration
//!
//! TOML documents are parsed into explicit layers before their numerical
//! values are validated and resolved.
//!
//! Schema 2 resolves in this order:
//!
//! - built-in default values
//! - a configuration document
//! - scene-owned values
//! - command-line-owned values
//!
//! Schema 1 retains its historical per-layer refinement and derived-value checks.

mod document;
mod inspection;
mod mode;
mod resolution;
mod resolved;
mod serialisation;
mod validation;

pub use crate::fluid::MultiplierAccumulation;
pub use document::{
    ConfigurationDocument, ConfigurationOverlay, DerivedAssertions, NumericalOverrides,
    load_configuration, parse_configuration, parse_configuration_overlay,
};
pub use mode::{NumericalMode, PbfFormulation};
pub use resolution::{Refinement, resolve_configuration_for_schema};
pub use resolved::{
    BOUNDARY_MODEL, CONFIG_SCHEMA_VERSION, COORDINATE_SYSTEM, CORRECTION_KERNEL,
    CURRENT_INPUT_SCHEMA_VERSION, ConfigError, DEFAULT_VORTICITY_CONFINEMENT_STRENGTH_M_S,
    DEFAULT_XSPH_VISCOSITY_COEFFICIENT, DENSITY_KERNEL, FieldSource, MAX_SOLVER_ITERATIONS,
    MAX_SUPPORT_RADIUS_RATIO, NEIGHBOUR_REBUILD_POLICY, NumericalModel, PARTICLE_ORDER_POLICY,
    ResolvedConfiguration, ResolvedDerivedValues, SCALAR_PRECISION, SOLVER_UPDATE_POLICY,
    SUPPORT_POLICY, TIMESTEP_POLICY, ValueSources, resolve_effective_configuration,
};
