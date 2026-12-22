//! Pluggable strategies for radius induction.
//!
//! The default strategy is brute force: for each point, scan all other points
//! to find the nearest neighbor under the shared quasipseudometric. Future
//! spatial or metric-aware indexes can implement [`RadiusIndex`] and be passed
//! to [`BallCover::induce_with`](crate::BallCover::induce_with) without
//! changing the rest of the model.

use crate::ball::induced_radii;
use crate::error::BallError;
use crate::quasipseudometric::Quasipseudometric;

/// A strategy for computing induced radii over a dataset.
///
/// Implementations may use preprocessing, spatial partitioning, or cached
/// quasipseudometric evaluations, but must return one radius per input point
/// in the same order, where `radii[i] = min_{j != i} d(points[i], points[j])`.
pub trait RadiusIndex<T> {
    /// Computes the induced radius for every point in `points`.
    fn induced_radii<Q>(&self, points: &[T], quasipseudometric: &Q) -> Result<Vec<f64>, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized;
}

/// Brute-force radius index with no preprocessing.
///
/// Evaluates the forward quasipseudometric for every ordered pair of distinct
/// points (`O(n^2)` evaluations). Works with any quasipseudometric, including
/// asymmetric ones.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BruteForceIndex;

impl<T> RadiusIndex<T> for BruteForceIndex {
    fn induced_radii<Q>(&self, points: &[T], quasipseudometric: &Q) -> Result<Vec<f64>, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        induced_radii(points, quasipseudometric)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BallCover;

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn brute_force_index_matches_default_induction() {
        let points = vec![0_i64, 7_i64, 10_i64];
        let cover = BallCover::induce(points.clone(), &abs_qp).unwrap();
        let with_index = BallCover::induce_with(points, &BruteForceIndex, &abs_qp).unwrap();
        assert_eq!(cover, with_index);
    }

    #[test]
    fn custom_index_can_override_radii() {
        struct FixedRadius(f64);

        impl<T> RadiusIndex<T> for FixedRadius {
            fn induced_radii<Q>(
                &self,
                points: &[T],
                _quasipseudometric: &Q,
            ) -> Result<Vec<f64>, BallError>
            where
                Q: Quasipseudometric<T> + ?Sized,
            {
                Ok(vec![self.0; points.len()])
            }
        }

        let cover =
            BallCover::induce_with(vec![0_i64, 10_i64], &FixedRadius(2.5), &abs_qp).unwrap();
        assert_eq!(cover.radii(), &[2.5, 2.5]);
    }
}
