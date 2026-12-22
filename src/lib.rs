//! ballml: ball-induced regions over a shared quasipseudometric.
//!
//! This crate is in an early, Rust-first stage.
//!
//! The core abstraction is a [`Ball`]: a center with an induced radius. The
//! radius is determined from data using a quasipseudometric function
//! `d(a, b) -> f64` (for example, the forward value to the nearest neighboring
//! point). The quasipseudometric is shared across points and is passed to
//! operations rather than stored in each ball.
//!
//! Quasipseudometric values are preserved as-is; this library does not clamp
//! them inside a ball.

use std::fmt;

/// Policy for whether boundary contact counts as inside/intersecting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Treat boundary contact as inside/intersecting (`<=`).
    Include,
    /// Treat boundary contact as outside/disjoint (`<`).
    Exclude,
}

/// Errors returned by ball construction.
#[derive(Debug, Clone, PartialEq)]
pub enum BallError {
    /// Radius must be non-negative.
    NegativeRadius { radius: f64 },
    /// An induced radius requires at least one other point.
    NoNeighbors,
}

impl fmt::Display for BallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BallError::NegativeRadius { radius } => {
                write!(f, "radius must be non-negative, got {radius}")
            }
            BallError::NoNeighbors => {
                write!(f, "cannot induce a radius without neighboring points")
            }
        }
    }
}

impl std::error::Error for BallError {}

/// A ball with a center and an induced (or explicit) radius.
///
/// The radius represents the generalized extent induced by a quasipseudometric
/// (typically the forward quasipseudometric value to the nearest neighboring
/// point). Operations that compare points/balls take the shared
/// quasipseudometric as an argument.
#[derive(Debug, Clone, PartialEq)]
pub struct Ball<T> {
    center: T,
    radius: f64,
}

impl<T> Ball<T> {
    /// Creates a ball with an explicit radius.
    ///
    /// Returns [`BallError::NegativeRadius`] if `radius < 0.0`.
    pub fn new(center: T, radius: f64) -> Result<Self, BallError> {
        if radius < 0.0 {
            return Err(BallError::NegativeRadius { radius });
        }
        Ok(Self { center, radius })
    }

    /// Induces a ball radius from neighboring points.
    ///
    /// The induced radius is the minimum forward quasipseudometric value from
    /// `center` to any point in `neighbors`:
    ///
    /// `r(x) = min_{y in neighbors} d(x, y)`.
    ///
    /// The caller is responsible for excluding `center` from `neighbors` when
    /// appropriate. Returns [`BallError::NoNeighbors`] when `neighbors` is
    /// empty.
    pub fn induced<D>(center: T, neighbors: &[T], quasipseudometric: &D) -> Result<Self, BallError>
    where
        D: Fn(&T, &T) -> f64,
    {
        let radius = induced_radius(&center, neighbors, quasipseudometric)
            .ok_or(BallError::NoNeighbors)?;
        Ok(Self { center, radius })
    }

    /// Returns the center.
    pub fn center(&self) -> &T {
        &self.center
    }

    /// Returns the radius.
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Returns the forward quasipseudometric value from this center to `point`.
    pub fn quasipseudometric_to<D>(&self, point: &T, quasipseudometric: &D) -> f64
    where
        D: Fn(&T, &T) -> f64,
    {
        quasipseudometric(&self.center, point)
    }

    /// Returns whether `point` is contained in this ball under `boundary`.
    pub fn contains<D>(&self, point: &T, quasipseudometric: &D, boundary: Boundary) -> bool
    where
        D: Fn(&T, &T) -> f64,
    {
        let value = quasipseudometric(&self.center, point);
        match boundary {
            Boundary::Include => value <= self.radius,
            Boundary::Exclude => value < self.radius,
        }
    }

    /// Returns whether this ball intersects another ball.
    ///
    /// Uses the forward quasipseudometric value from `self.center` to
    /// `other.center`. For asymmetric quasipseudometrics this is directional.
    pub fn intersects<D>(&self, other: &Ball<T>, quasipseudometric: &D, boundary: Boundary) -> bool
    where
        D: Fn(&T, &T) -> f64,
    {
        let center_value = quasipseudometric(&self.center, &other.center);
        let sum_of_radii = self.radius + other.radius;
        match boundary {
            Boundary::Include => center_value <= sum_of_radii,
            Boundary::Exclude => center_value < sum_of_radii,
        }
    }
}

/// Computes an induced radius as the minimum forward quasipseudometric value.
///
/// Returns `None` when `neighbors` is empty.
pub fn induced_radius<T, D>(center: &T, neighbors: &[T], quasipseudometric: &D) -> Option<f64>
where
    D: Fn(&T, &T) -> f64,
{
    neighbors
        .iter()
        .map(|neighbor| quasipseudometric(center, neighbor))
        .reduce(f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn rejects_negative_radius() {
        let err = Ball::new(0_i64, -1.0).unwrap_err();
        assert_eq!(err, BallError::NegativeRadius { radius: -1.0 });
    }

    #[test]
    fn induced_radius_uses_nearest_neighbor_forward_value() {
        let points = [0_i64, 7_i64, 10_i64];
        let b0 = Ball::induced(0_i64, &points[1..], &abs_qp).unwrap();
        let b1 = Ball::induced(7_i64, &[points[0], points[2]], &abs_qp).unwrap();
        let b2 = Ball::induced(10_i64, &points[..2], &abs_qp).unwrap();

        assert_eq!(b0.radius(), 7.0);
        assert_eq!(b1.radius(), 3.0);
        assert_eq!(b2.radius(), 3.0);
    }

    #[test]
    fn induced_radius_requires_neighbors() {
        let err = Ball::induced(0_i64, &[] as &[i64], &abs_qp).unwrap_err();
        assert_eq!(err, BallError::NoNeighbors);
    }

    #[test]
    fn contains_respects_boundary_policy() {
        let b = Ball::new(0_i64, 5.0).unwrap();
        assert!(b.contains(&2_i64, &abs_qp, Boundary::Include));
        assert!(b.contains(&2_i64, &abs_qp, Boundary::Exclude));
        assert!(b.contains(&5_i64, &abs_qp, Boundary::Include));
        assert!(!b.contains(&5_i64, &abs_qp, Boundary::Exclude));
        assert!(!b.contains(&7_i64, &abs_qp, Boundary::Include));
    }

    #[test]
    fn quasipseudometric_value_is_preserved() {
        let b = Ball::new(0_i64, 5.0).unwrap();
        assert_eq!(b.quasipseudometric_to(&2_i64, &abs_qp), 2.0);
        assert_eq!(b.quasipseudometric_to(&7_i64, &abs_qp), 7.0);
        assert_eq!(b.quasipseudometric_to(&-3_i64, &abs_qp), 3.0);
    }

    #[test]
    fn intersects_respects_boundary_policy() {
        // induced from points [0,7,10] with abs_qp:
        // b0 radius 7, b1 radius 3, b2 radius 3
        let b0 = Ball::new(0_i64, 7.0).unwrap();
        let b1 = Ball::new(7_i64, 3.0).unwrap();
        let b2 = Ball::new(10_i64, 3.0).unwrap();

        // d(0,7)=7, sum=10 => intersects
        assert!(b0.intersects(&b1, &abs_qp, Boundary::Exclude));
        // d(7,10)=3, sum=6 => intersects
        assert!(b1.intersects(&b2, &abs_qp, Boundary::Exclude));
        // d(0,10)=10, sum=10 => touches boundary
        assert!(!b0.intersects(&b2, &abs_qp, Boundary::Exclude));
        assert!(b0.intersects(&b2, &abs_qp, Boundary::Include));
    }

    #[test]
    fn asymmetry_is_preserved() {
        // directed quasipseudometric: d(a,b) = max(b-a, 0)
        let forward = |a: &i64, b: &i64| (*b - *a).max(0) as f64;
        let a = Ball::new(0_i64, 1.0).unwrap();
        let b = Ball::new(2_i64, 1.0).unwrap();

        // forward a->b: 2, sum 2 => boundary
        assert_eq!(a.quasipseudometric_to(&2_i64, &forward), 2.0);
        assert!(a.intersects(&b, &forward, Boundary::Include));
        assert!(!a.intersects(&b, &forward, Boundary::Exclude));

        // forward b->a: 0, sum 2 => inside/intersecting
        assert_eq!(b.quasipseudometric_to(&0_i64, &forward), 0.0);
        assert!(b.intersects(&a, &forward, Boundary::Exclude));
    }
}
