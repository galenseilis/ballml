//! Dataset-level ball covers.

use crate::ball::{Ball, Boundary};
use crate::error::BallError;
use crate::index::{BruteForceIndex, DistanceMatrix, RadiusIndex};
use crate::quasipseudometric::Quasipseudometric;
use crate::weight::Candidate;

/// A dataset of points with induced ball radii.
///
/// Stores points and their induced radii. Balls borrow points from this
/// structure, avoiding self-referential storage.
#[derive(Debug, Clone, PartialEq)]
pub struct BallCover<T> {
    points: Vec<T>,
    radii: Vec<f64>,
}

impl<T> BallCover<T> {
    /// Builds a ball cover by inducing a radius for every point using brute force.
    ///
    /// Returns [`BallError::NoNeighbors`] when fewer than two points are
    /// provided.
    pub fn induce<Q>(points: Vec<T>, quasipseudometric: &Q) -> Result<Self, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        Self::induce_with(points, &BruteForceIndex, quasipseudometric)
    }

    /// Builds a ball cover using a custom [`RadiusIndex`] strategy.
    ///
    /// Returns whatever error the index reports (for example
    /// [`BallError::NoNeighbors`] when fewer than two points are provided).
    pub fn induce_with<Q, I>(
        points: Vec<T>,
        index: &I,
        quasipseudometric: &Q,
    ) -> Result<Self, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
        I: RadiusIndex<T> + ?Sized,
    {
        let radii = index.induced_radii(&points, quasipseudometric)?;
        Ok(Self { points, radii })
    }

    /// Builds a ball cover with parallel brute-force radius induction (available
    /// with the `parallel` feature).
    ///
    /// Requires `T: Sync` and `Q: Sync`. Returns [`BallError::NoNeighbors`] when
    /// fewer than two points are provided.
    #[cfg(feature = "parallel")]
    pub fn induce_parallel<Q>(points: Vec<T>, quasipseudometric: &Q) -> Result<Self, BallError>
    where
        T: Sync,
        Q: Quasipseudometric<T> + Sync + ?Sized,
    {
        let radii = crate::index::parallel_induced_radii(&points, quasipseudometric)?;
        Ok(Self { points, radii })
    }

    /// Builds a cover from a precomputed [`DistanceMatrix`] without re-evaluating
    /// the quasipseudometric.
    pub fn from_matrix<Q>(
        matrix: DistanceMatrix<T>,
        quasipseudometric: &Q,
    ) -> Result<Self, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let radii = matrix.induced_radii(matrix.points(), quasipseudometric)?;
        Ok(Self {
            points: matrix.into_points(),
            radii,
        })
    }

    /// Reconstructs a cover from stored points and radii (for example, loaded
    /// from a serialized model).
    ///
    /// Returns [`BallError::LengthMismatch`] when lengths differ or
    /// [`BallError::NegativeRadius`] when any radius is negative.
    pub fn from_parts(points: Vec<T>, radii: Vec<f64>) -> Result<Self, BallError> {
        if points.len() != radii.len() {
            return Err(BallError::LengthMismatch {
                points: points.len(),
                radii: radii.len(),
            });
        }
        if let Some(&radius) = radii.iter().find(|&&r| r < 0.0) {
            return Err(BallError::NegativeRadius { radius });
        }
        Ok(Self { points, radii })
    }

    /// Returns the points.
    pub fn points(&self) -> &[T] {
        &self.points
    }

    /// Returns the induced radii.
    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    /// Returns the number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns whether the cover has no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Returns the induced ball for `index`.
    pub fn ball(&self, index: usize) -> Option<Ball<'_, T>> {
        let center = self.points.get(index)?;
        let radius = *self.radii.get(index)?;
        Some(Ball::from_parts(center, radius))
    }

    /// Returns an iterator over induced balls.
    pub fn balls(&self) -> impl Iterator<Item = Ball<'_, T>> + '_ {
        self.points
            .iter()
            .zip(self.radii.iter().copied())
            .map(|(center, radius)| Ball::from_parts(center, radius))
    }

    /// Returns global candidates for a query.
    pub fn global_candidates<Q>(&self, query: &T, quasipseudometric: &Q) -> Vec<Candidate<'_, T>>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        crate::weight::global_candidates(query, &self.points, quasipseudometric)
    }

    /// Returns local candidates for a query (points whose induced balls contain it).
    pub fn local_candidates<Q>(
        &self,
        query: &T,
        quasipseudometric: &Q,
        boundary: Boundary,
    ) -> Vec<Candidate<'_, T>>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        self.points
            .iter()
            .zip(self.radii.iter().copied())
            .enumerate()
            .filter_map(|(index, (point, radius))| {
                let ball = Ball::from_parts(point, radius);
                if ball.contains(query, quasipseudometric, boundary) {
                    Some(Candidate {
                        index,
                        point,
                        quasipseudometric: quasipseudometric.value(query, point),
                    })
                } else {
                    None
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn ball_cover_induces_and_queries() {
        let cover = BallCover::induce(vec![0_i64, 7_i64, 10_i64], &abs_qp).unwrap();
        assert_eq!(cover.len(), 3);
        assert_eq!(cover.radii(), &[7.0, 3.0, 3.0]);

        let b1 = cover.ball(1).unwrap();
        assert_eq!(b1.center(), &7_i64);
        assert_eq!(b1.radius(), 3.0);

        let local = cover.local_candidates(&6_i64, &abs_qp, Boundary::Exclude);
        let mut indices: Vec<usize> = local.iter().map(|c| c.index).collect();
        indices.sort();
        assert_eq!(indices, vec![0, 1]);

        let global = cover.global_candidates(&6_i64, &abs_qp);
        assert_eq!(global.len(), 3);
    }

    #[test]
    fn ball_cover_requires_two_points() {
        assert_eq!(
            BallCover::induce(vec![0_i64], &abs_qp).unwrap_err(),
            BallError::NoNeighbors
        );
    }

    #[test]
    fn from_parts_validates_stored_cover() {
        let cover = BallCover::from_parts(vec![0_i64, 10_i64], vec![10.0, 10.0]).unwrap();
        assert_eq!(cover.radii(), &[10.0, 10.0]);

        assert_eq!(
            BallCover::from_parts(vec![0_i64, 10_i64], vec![10.0]).unwrap_err(),
            BallError::LengthMismatch {
                points: 2,
                radii: 1
            }
        );
        assert_eq!(
            BallCover::from_parts(vec![0_i64], vec![-1.0]).unwrap_err(),
            BallError::NegativeRadius { radius: -1.0 }
        );
    }
}
