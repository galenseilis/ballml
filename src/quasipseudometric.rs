//! Shared quasipseudometrics and built-in implementations.
//!
//! The term *quasipseudometric* is used deliberately instead of *metric*: the
//! library treats `d(a, b)` as a forward value and does not assume symmetry or
//! the strict triangle inequality. All points in a model share one
//! quasipseudometric.

use crate::error::ParameterError;
use std::fmt;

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

fn coordinates<T: AsRef<[f64]> + ?Sized>(point: &T) -> &[f64] {
    point.as_ref()
}

/// Sum of coordinate-wise differences raised to `p`, then the `1/p` root.
///
/// Sequences of different lengths are treated as padded with zeros, so
/// `d(x, x) = 0` even when comparing slices of different lengths.
///
/// For `p = 1` use [`ManhattanQp`], and for `p = 2` use [`EuclideanQp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LpQp {
    /// Exponent `p > 0`.
    pub power: f64,
}

impl LpQp {
    /// Creates an `L^p` quasipseudometric.
    ///
    /// Returns [`ParameterError::InvalidPower`] unless `power` is finite and
    /// positive.
    pub fn new(power: f64) -> Result<Self, ParameterError> {
        if !power.is_finite() || power <= 0.0 {
            return Err(ParameterError::InvalidPower { power });
        }
        Ok(Self { power })
    }
}

impl Default for LpQp {
    fn default() -> Self {
        Self { power: 2.0 }
    }
}

impl<T> Quasipseudometric<T> for LpQp
where
    T: AsRef<[f64]> + ?Sized,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        let a = coordinates(a);
        let b = coordinates(b);
        let shared = a.len().min(b.len());
        let mut sum = 0.0;
        for i in 0..shared {
            sum += (a[i] - b[i]).abs().powf(self.power);
        }
        for &x in &a[shared..] {
            sum += x.abs().powf(self.power);
        }
        for &y in &b[shared..] {
            sum += y.abs().powf(self.power);
        }
        sum.powf(1.0 / self.power)
    }
}

/// Euclidean (`L^2`) quasipseudometric on real coordinate sequences.
///
/// Works with any `T: AsRef<[f64]>` (such as `[f64]`, `[f64; N]`, `Vec<f64>`),
/// with zero-padding for unequal lengths.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EuclideanQp;

impl<T> Quasipseudometric<T> for EuclideanQp
where
    T: AsRef<[f64]> + ?Sized,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        LpQp::default().value(a, b)
    }
}

/// Manhattan (`L^1`) quasipseudometric on real coordinate sequences.
///
/// Works with any `T: AsRef<[f64]>`, with zero-padding for unequal lengths.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ManhattanQp;

impl<T> Quasipseudometric<T> for ManhattanQp
where
    T: AsRef<[f64]> + ?Sized,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        LpQp { power: 1.0 }.value(a, b)
    }
}

/// Discrete quasipseudometric: `0` when equal, `1` otherwise.
///
/// It is generic over `PartialEq`, so it applies to numbers, strings, and other
/// equality-comparable data.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DiscreteQp;

impl<T> Quasipseudometric<T> for DiscreteQp
where
    T: PartialEq + ?Sized,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        if a == b {
            0.0
        } else {
            1.0
        }
    }
}

/// Hamming quasipseudometric on UTF-8 strings.
///
/// Counts positions at which the character sequences differ. When lengths
/// differ, the extra characters of the longer string are counted as
/// differences (equivalent to padding the shorter string).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HammingQp;

impl<T> Quasipseudometric<T> for HammingQp
where
    T: AsRef<str> + ?Sized,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        let mut a = a.as_ref().chars();
        let mut b = b.as_ref().chars();
        let mut differences = 0;
        loop {
            match (a.next(), b.next()) {
                (Some(x), Some(y)) => {
                    if x != y {
                        differences += 1;
                    }
                }
                (Some(_), None) | (None, Some(_)) => differences += 1,
                (None, None) => break,
            }
        }
        differences as f64
    }
}

impl fmt::Display for LpQp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "L^{} quasipseudometric", self.power)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closure_implements_quasipseudometric() {
        let abs_qp = |a: &i64, b: &i64| (*a - *b).abs() as f64;
        assert_eq!(Quasipseudometric::value(&abs_qp, &-2, &3), 5.0);
    }

    #[test]
    fn lp_family_matches_named_implementations() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        assert_eq!(EuclideanQp.value(&a, &b), 5.0);
        assert_eq!(ManhattanQp.value(&a, &b), 7.0);
        assert_eq!(
            LpQp::new(3.0).unwrap().value(&a, &b),
            91.0_f64.powf(1.0 / 3.0)
        );
        assert_eq!(LpQp::default().value(&a, &b), EuclideanQp.value(&a, &b));
    }

    #[test]
    fn lp_pads_unequal_lengths_with_zeros() {
        let a = [1.0, 2.0];
        let b = [1.0, 2.0, 3.0];
        assert_eq!(EuclideanQp.value(&a[..], &b[..]), 3.0);
        assert_eq!(ManhattanQp.value(&a[..], &b[..]), 3.0);
        assert_eq!(EuclideanQp.value(&a[..], &a[..]), 0.0);
    }

    #[test]
    fn lp_rejects_invalid_powers() {
        for power in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                LpQp::new(power),
                Err(ParameterError::InvalidPower { .. })
            ));
        }
        assert_eq!(
            LpQp::new(0.0),
            Err(ParameterError::InvalidPower { power: 0.0 })
        );
        assert_eq!(
            LpQp::new(-1.0),
            Err(ParameterError::InvalidPower { power: -1.0 })
        );
    }

    #[test]
    fn discrete_and_hamming_quasipseudometrics() {
        assert_eq!(DiscreteQp.value(&"cat", &"cat"), 0.0);
        assert_eq!(DiscreteQp.value(&"cat", &"dog"), 1.0);
        assert_eq!(HammingQp.value(&"cat", &"car"), 1.0);
        assert_eq!(HammingQp.value(&"cat", &"cats"), 1.0);
        assert_eq!(HammingQp.value(&"café", &"cafe"), 1.0);
    }
}
