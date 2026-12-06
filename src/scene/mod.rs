//! # Versioned deterministic scenes
//!
//! A scene fixes initial particles, static half-spaces and numerical
//! configuration. This module parses and validates that input before the
//! simulator constructs a solver or advances a timestep.

mod container;
mod document;
mod geometry;
mod groups;
mod inspection;
mod particles;
mod resolved;
mod separation;

pub use document::{
    ConfigurationSelection, ConfigurationSource, ContainerBox, LatticeEndpointRule, LatticeOrder,
    ParticleDocument, ParticleGroup, ParticleSource, PlaneDocument, RandomnessPolicy, RunDefaults,
    SceneDocument, parse_scene,
};
pub use resolved::{
    MAX_EXPLICIT_PARTICLES, MAX_LATTICE_PARTICLES, MAX_PLANES, MAX_SCENE_PARTICLES,
    PARTICLE_SEPARATION_RELATIVE_TOLERANCE, PLANE_UNIT_LENGTH_SQUARED_TOLERANCE, Particle,
    ResolvedScene, SceneError, load_resolved_scene, resolve_scene,
    resolve_scene_with_configuration,
};

pub use groups::MAX_PARTICLE_GROUPS;
