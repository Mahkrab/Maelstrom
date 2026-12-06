//! Validated settings for the PBF model.

use crate::{NumericalError, kernel, validation};

/// ### Artificial-pressure settings for one support radius
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArtificialPressure {
    strength: f32,
    reference_separation: f32,
    exponent: f32,
    support_radius: f32,
    reference_weight: f32,
}

impl ArtificialPressure {
    /// ### Creates validated artificial-pressure settings
    ///
    /// `reference_separation` must be strictly between zero and
    /// `support_radius` so its Poly6 weight can be used as a denominator.
    ///
    /// ### Errors
    ///
    /// Returns [`NumericalError`] when an input is non-finite, when `strength`
    /// is negative, when `exponent` or `support_radius` is not positive, or
    /// when the reference separation lies outside `(0, support_radius)`.
    pub fn new(
        strength: f32,
        reference_separation: f32,
        exponent: f32,
        support_radius: f32,
    ) -> Result<Self, NumericalError> {
        validation::non_negative_scalar("artificial-pressure strength", strength)?;
        validation::positive_scalar("support radius", support_radius)?;
        validation::finite_scalar(
            "artificial-pressure reference separation",
            reference_separation,
        )?;
        if reference_separation <= 0.0 || reference_separation >= support_radius {
            return Err(NumericalError::InvalidReferenceSeparation {
                separation: reference_separation,
                support_radius,
            });
        }
        validation::positive_scalar("artificial-pressure exponent", exponent)?;

        let reference_weight = kernel::poly6(reference_separation, support_radius)?;
        validation::positive_scalar("artificial-pressure reference weight", reference_weight)?;

        Ok(Self {
            strength,
            reference_separation,
            exponent,
            support_radius,
            reference_weight,
        })
    }

    /// Returns the artificial-pressure strength.
    #[must_use]
    pub const fn strength(self) -> f32 {
        self.strength
    }

    /// Returns the distance used for the reference Poly6 weight.
    #[must_use]
    pub const fn reference_separation(self) -> f32 {
        self.reference_separation
    }

    /// Returns the exponent applied to the Poly6 weight ratio.
    #[must_use]
    pub const fn exponent(self) -> f32 {
        self.exponent
    }

    /// ### Calculates artificial pressure at a particle separation
    ///
    /// Separations at or beyond kernel support return exactly `0.0`.
    ///
    /// ### Errors
    ///
    /// Returns [`NumericalError`] when `distance` is negative or non-finite, or
    /// when the kernel-ratio calculation becomes non-finite.
    pub fn evaluate(self, distance: f32) -> Result<f32, NumericalError> {
        let weight = kernel::poly6(distance, self.support_radius)?;
        if weight == 0.0 || self.strength == 0.0 {
            return Ok(0.0);
        }

        let ratio = validation::finite_result(
            "artificial-pressure kernel ratio",
            weight / self.reference_weight,
        )?;
        let shaped_ratio = validation::finite_result(
            "artificial-pressure shaped ratio",
            ratio.powf(self.exponent),
        )?;
        validation::finite_result("artificial-pressure value", -self.strength * shaped_ratio)
    }
}

/// ### Settings shared by every particle in a Jacobi calculation
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbfParameters {
    pub(super) support_radius: f32,
    pub(super) normalised_rest_density: f32,
    pub(super) relaxation: f32,
    pub(super) artificial_pressure: ArtificialPressure,
    pub(super) correction_scale: f32,
    pub(super) multiplier_accumulation: MultiplierAccumulation,
}

/// Binary32 reduction order for the multiplier's squared-gradient denominator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiplierAccumulation {
    /// Insert the owner at its ascending particle-identity position.
    #[default]
    Ordered,
    /// Sum neighbour norms in identity order, then add the owner norm.
    /// This versioned policy permits a fused CUDA traversal and changes rounding.
    NeighboursThenOwnerV1,
}

impl PbfParameters {
    /// ### Creates validated PBF settings/config
    ///
    /// ### Errors
    ///
    /// Returns [`NumericalError`] when the support radius, rest density or
    /// relaxation is not positive and finite, or when the artificial-pressure
    /// settings are invalid.
    pub fn new(
        support_radius: f32,
        normalised_rest_density: f32,
        relaxation: f32,
        artificial_pressure_strength: f32,
        artificial_pressure_reference_separation: f32,
        artificial_pressure_exponent: f32,
    ) -> Result<Self, NumericalError> {
        validation::positive_scalar("support radius", support_radius)?;
        validation::positive_scalar("normalised rest density", normalised_rest_density)?;
        validation::positive_scalar("relaxation", relaxation)?;
        let artificial_pressure = ArtificialPressure::new(
            artificial_pressure_strength,
            artificial_pressure_reference_separation,
            artificial_pressure_exponent,
            support_radius,
        )?;

        Ok(Self {
            support_radius,
            normalised_rest_density,
            relaxation,
            artificial_pressure,
            correction_scale: 1.0,
            multiplier_accumulation: MultiplierAccumulation::Ordered,
        })
    }

    /// Returns the kernel support radius in metres.
    #[must_use]
    pub const fn support_radius(self) -> f32 {
        self.support_radius
    }

    /// Scales the complete correction after the immutable Jacobi stage.
    ///
    /// Returns an error for a non-positive or non-finite scale. The unit scale
    /// preserves the original arithmetic without an additional multiplication.
    pub fn with_correction_scale(mut self, scale: f32) -> Result<Self, NumericalError> {
        validation::positive_scalar("correction scale", scale)?;
        self.correction_scale = scale;
        Ok(self)
    }

    /// Selects the explicitly recorded multiplier reduction order.
    #[must_use]
    pub const fn with_multiplier_accumulation(mut self, policy: MultiplierAccumulation) -> Self {
        self.multiplier_accumulation = policy;
        self
    }

    /// Returns the mass-divided rest density in inverse cubic metres
    #[must_use]
    pub const fn normalised_rest_density(self) -> f32 {
        self.normalised_rest_density
    }

    /// Returns the multiplier relaxation term in inverse square metres.
    #[must_use]
    pub const fn relaxation(self) -> f32 {
        self.relaxation
    }

    /// Returns the validated artificial-pressure settings.
    #[must_use]
    pub const fn artificial_pressure(self) -> ArtificialPressure {
        self.artificial_pressure
    }
}
