//! # Static plane boundaries
//!
//! Validation and position projection for planes that keep particles inside a
//! permitted halfspace.

use crate::{NumericalError, math::Vec3, validation};

/// ### Plane whose normal points into the permitted halfspace
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    normal: Vec3,
    offset: f32,
}

impl Plane {
    /// ### Creates a validated plane
    ///
    /// `unit_length_squared_tolerance` is the accepted absolute difference
    /// between `normal.length_squared()` and `1.0`.
    ///
    /// ### Errors
    ///
    /// Returns [`NumericalError`] when:
    ///
    /// - the normal or offset is non-finite;
    /// - the normal is zero or outside the unit-length tolerance;
    /// - the tolerance is negative or non-finite.
    pub fn new(
        normal: Vec3,
        offset: f32,
        unit_length_squared_tolerance: f32,
    ) -> Result<Self, NumericalError> {
        validation::finite_vector("plane normal", normal)?;
        validation::finite_scalar("plane offset", offset)?;

        if !unit_length_squared_tolerance.is_finite() || unit_length_squared_tolerance < 0.0 {
            return Err(NumericalError::InvalidUnitTolerance {
                tolerance: unit_length_squared_tolerance,
            });
        }

        let length_squared =
            validation::finite_result("plane normal squared length", normal.length_squared())?;

        if length_squared == 0.0 {
            return Err(NumericalError::ZeroPlaneNormal);
        }
        if (length_squared - 1.0).abs() > unit_length_squared_tolerance {
            return Err(NumericalError::NonUnitPlaneNormal {
                length_squared,
                tolerance: unit_length_squared_tolerance,
            });
        }

        Ok(Self { normal, offset })
    }

    /// Returns the plane normal exactly as supplied to [`Plane::new`].
    #[must_use]
    pub const fn normal(self) -> Vec3 {
        self.normal
    }

    /// Returns the plane offset in metres as supplied to [`Plane::new`].
    #[must_use]
    pub const fn offset(self) -> f32 {
        self.offset
    }

    /// ### Calculates the signed plane constraint
    ///
    /// The constraint is `normal.dot(point) - offset`, in metres for a unit
    /// normal. A negative value is outside the permitted halfspace.
    ///
    /// ### Errors
    ///
    /// Returns [`NumericalError`] when `point` is non-finite or the calculation
    /// produces a non-finite value.
    pub fn constraint(self, point: Vec3) -> Result<f32, NumericalError> {
        validation::finite_vector("plane test point", point)?;
        let dot = validation::finite_result("plane dot product", self.normal.dot(point))?;
        validation::finite_result("plane constraint", dot - self.offset)
    }

    /// ### Projects a point into the permitted halfspace
    ///
    /// Points already inside or exactly on the plane are returned unchanged.
    /// For exact coordinate-axis normals, contact is represented directly by the
    /// signed offset. This avoids subtraction cancellation leaving a projected
    /// point outside the wall. Other normals use the ordered vector formula,
    /// then repair any residual penetration along the largest normal component.
    /// All correction and projection arithmetic remains checked for finiteness.
    ///
    /// ### Errors
    ///
    /// Returns [`NumericalError`] when the point or projection becomes
    /// non-finite.
    pub fn project(self, point: Vec3) -> Result<Vec3, NumericalError> {
        let constraint = self.constraint(point)?;
        if constraint >= 0.0 {
            return Ok(point);
        }

        let correction = validation::finite_vector_result(
            "plane projection correction",
            self.normal * constraint,
        )?;
        let projected =
            validation::finite_vector_result("plane-projected position", point - correction)?;
        // Axis-aligned contact has an exactly representable coordinate. Preserve
        // the checked arithmetic and transverse coordinates without relying on
        // cancellation to recover the wall offset from a distant candidate.
        let mut contact = match self.normal {
            Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            } => return Ok(Vec3::new(self.offset, projected.y, projected.z)),
            Vec3 {
                x: -1.0,
                y: 0.0,
                z: 0.0,
            } => return Ok(Vec3::new(-self.offset, projected.y, projected.z)),
            Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            } => return Ok(Vec3::new(projected.x, self.offset, projected.z)),
            Vec3 {
                x: 0.0,
                y: -1.0,
                z: 0.0,
            } => return Ok(Vec3::new(projected.x, -self.offset, projected.z)),
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            } => return Ok(Vec3::new(projected.x, projected.y, self.offset)),
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: -1.0,
            } => return Ok(Vec3::new(projected.x, projected.y, -self.offset)),
            _ => projected,
        };
        // Cancellation can leave an inclined contact just outside. Move the
        // dominant coordinate inward, rounding away from the forbidden side;
        // leave every already-contained result bit-for-bit unchanged.
        let n = self.normal;
        let mut residual = self.constraint(contact)?;
        while residual < 0.0 {
            let (coordinate, component) = if n.x.abs() >= n.y.abs() && n.x.abs() >= n.z.abs() {
                (&mut contact.x, n.x)
            } else if n.y.abs() >= n.z.abs() {
                (&mut contact.y, n.y)
            } else {
                (&mut contact.z, n.z)
            };
            let corrected = *coordinate - residual / component;
            *coordinate = if component > 0.0 {
                corrected.next_up()
            } else {
                corrected.next_down()
            };
            validation::finite_vector("plane-projected position", contact)?;
            residual = self.constraint(contact)?;
        }
        Ok(contact)
    }

    /// Returns whether `point` is inside or exactly on the plane.
    ///
    /// ### Errors
    ///
    /// Returns [`NumericalError`] under the same conditions as
    /// [`Plane::constraint`].
    #[inline(always)]
    pub fn contains(self, point: Vec3) -> Result<bool, NumericalError> {
        Ok(self.constraint(point)? >= 0.0)
    }
}

/// ### Projects a point through a list of planes
///
/// Each plane is applied exactly once in slice order. The output of one plane
/// becomes the input to the next.
///
/// ### Errors
///
/// Returns [`NumericalError`] when the input or any projection becomes
/// non-finite.
pub fn project_in_order(mut point: Vec3, planes: &[Plane]) -> Result<Vec3, NumericalError> {
    validation::finite_vector("plane projection candidate", point)?;
    for &plane in planes {
        point = plane.project(point)?;
    }
    Ok(point)
}
