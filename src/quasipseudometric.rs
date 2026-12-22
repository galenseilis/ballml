//! Shared quasipseudometrics.
//!
//! The term *quasipseudometric* is used deliberately instead of *metric*: the
//! library treats `d(a, b)` as a forward value and does not assume symmetry or
//! the strict triangle inequality. All points in a model share one
//! quasipseudometric.

/// A quasipseudometric over values of type `T`.
///
/// Implementations provide a forward value `d(a, b)`. This trait is not
/// restricted to true metrics; callers define which properties they rely on.
pub trait Quasipseudometric<T: ?Sized> {
    /// Returns the forward quasipseudometric value from `a` to `b`.
    fn value(&self, a: &T, b: &T) -> f64;
}

impl<T: ?Sized, F> Quasipseudometric<T> for F
where
    F: Fn(&T, &T) -> f64,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        (self)(a, b)
    }
}
