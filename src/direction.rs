//! Explicit direction handling for asymmetric quasipseudometrics.
//!
//! Forward quasipseudometric values `d(a, b)` need not equal `d(b, a)`. The
//! types in this module let callers choose which direction is used for
//! containment, nearest-neighbor search, and ball intersection.

use crate::quasipseudometric::Quasipseudometric;

/// Direction in which a forward quasipseudometric is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Evaluate `d(a, b)`.
    Forward,
    /// Evaluate `d(b, a)`.
    Backward,
}

impl Direction {
    /// Returns `d(a, b)` for `Forward` or `d(b, a)` for `Backward`.
    pub fn value<T, Q>(self, a: &T, b: &T, quasipseudometric: &Q) -> f64
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        match self {
            Direction::Forward => quasipseudometric.value(a, b),
            Direction::Backward => quasipseudometric.value(b, a),
        }
    }
}

/// Rule for ball intersection under an asymmetric quasipseudometric.
///
/// Let `r_a` and `r_b` be the radii of `a` and `b`. Each direction is said to
/// *reach* when the center-to-center quasipseudometric value is at most
/// `r_a + r_b` (or strictly less for [`Boundary::Exclude`](crate::Boundary::Exclude)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntersectionRule {
    /// `d(a.center, b.center)` must reach.
    Forward,
    /// `d(b.center, a.center)` must reach.
    Backward,
    /// Both forward and backward must reach.
    Both,
    /// At least one direction must reach.
    Either,
}
