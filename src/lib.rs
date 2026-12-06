//! Headless Position-Based Fluids simulation with ordered binary32 arithmetic.
//!
//! [`simulation::Simulation`] owns accepted state and the selected backend.
//! Configuration and scenes provide resolved inputs. Application, cache and
//! rendering code consume snapshots at accepted timestep boundaries.

pub mod application;
pub mod boundary;
pub mod cache;
pub mod config;
pub mod cuda;
pub mod diagnostics;
pub mod error;
pub mod execution;
#[cfg(feature = "render")]
pub mod export;
pub mod fluid;
pub mod integration;
pub mod kernel;
pub mod math;
pub mod neighbours;
#[cfg(feature = "render")]
pub mod playback;
pub mod presentation;
pub mod reference;
#[cfg(feature = "render")]
pub mod render;
pub mod scene;
pub mod simulation;
pub mod velocity;
#[cfg(feature = "viewer")]
pub mod viewer;
pub mod workflow;

mod storage;
mod validation;

pub use error::NumericalError;
