//! Pluggable strategies for radius induction.
//!
//! The default strategy is brute force: for each point, scan all other points
//! to find the nearest neighbor under the shared quasipseudometric. Future
//! spatial or metric-aware indexes can implement [`RadiusIndex`] and be passed
//! to [`BallCover::induce_with`](crate::BallCover::induce_with) without
//! changing the rest of the model.

#[cfg(feature = "parallel")]
use crate::ball::induced_radius_at;
use crate::ball::{induced_radii, NearestNeighbor};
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

/// Number of worker threads to use for parallel work, capped by `work_items`.
#[cfg(feature = "parallel")]
fn worker_count(work_items: usize) -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(work_items)
        .max(1)
}

/// Computes induced radii in parallel over disjoint chunks of `points`
/// (available with the `parallel` feature).
///
/// Produces the same radii and tie-breaking as [`induced_radii`]. Requires
/// `T: Sync` and `Q: Sync`, and falls back to sequential evaluation when only
/// one thread is available.
#[cfg(feature = "parallel")]
pub fn parallel_induced_radii<T, Q>(
    points: &[T],
    quasipseudometric: &Q,
) -> Result<Vec<f64>, BallError>
where
    T: Sync,
    Q: Quasipseudometric<T> + Sync + ?Sized,
{
    if points.len() < 2 {
        return Err(BallError::NoNeighbors);
    }
    let threads = worker_count(points.len());
    if threads <= 1 {
        return induced_radii(points, quasipseudometric);
    }
    let chunk = points.len().div_ceil(threads);
    let mut radii = vec![0.0; points.len()];
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_index, output) in radii.chunks_mut(chunk).enumerate() {
            let start = chunk_index * chunk;
            handles.push(scope.spawn(move || {
                for (local_index, slot) in output.iter_mut().enumerate() {
                    *slot = induced_radius_at(points, start + local_index, quasipseudometric)?;
                }
                Ok::<(), BallError>(())
            }));
        }
        for handle in handles {
            handle.join().expect("radius worker panicked")?;
        }
        Ok(())
    })?;
    Ok(radii)
}

/// Cached pairwise forward quasipseudometric values for a dataset.
///
/// Stores an `n x n` row-major matrix of `d(points[i], points[j])`, evaluated
/// once at construction. This avoids repeated quasipseudometric evaluations
/// across radius induction, neighbor queries, and candidate selection. Because
/// all ordered pairs are stored, asymmetric quasipseudometrics are supported.
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceMatrix<T> {
    points: Vec<T>,
    values: Vec<f64>,
}

impl<T> DistanceMatrix<T> {
    /// Evaluates and caches all ordered pairwise forward values.
    pub fn build<Q>(points: Vec<T>, quasipseudometric: &Q) -> Self
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let n = points.len();
        let mut values = vec![0.0; n * n];
        for (i, a) in points.iter().enumerate() {
            for (j, b) in points.iter().enumerate() {
                values[i * n + j] = quasipseudometric.value(a, b);
            }
        }
        Self { points, values }
    }

    /// Returns the stored points.
    pub fn points(&self) -> &[T] {
        &self.points
    }

    /// Consumes the matrix and returns its points.
    pub fn into_points(self) -> Vec<T> {
        self.points
    }

    /// Returns the number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns whether the matrix has no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Returns the cached forward value `d(points[from], points[to])`.
    pub fn value(&self, from: usize, to: usize) -> Option<f64> {
        let n = self.len();
        if from >= n || to >= n {
            return None;
        }
        Some(self.values[from * n + to])
    }

    /// Finds the nearest other point to `points[from]` from cached values.
    ///
    /// Returns `None` if `from` is out of range or there are fewer than two
    /// points. Ties keep the first minimum.
    pub fn nearest_neighbor(&self, from: usize) -> Option<NearestNeighbor<'_, T>> {
        let n = self.len();
        if from >= n || n < 2 {
            return None;
        }
        let row = &self.values[from * n..(from + 1) * n];
        let best = row
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != from)
            .min_by(|(_, a), (_, b)| a.total_cmp(b))?;
        Some(NearestNeighbor {
            index: best.0,
            point: &self.points[best.0],
            quasipseudometric: *best.1,
        })
    }
}

#[cfg(feature = "parallel")]
impl<T: Send + Sync> DistanceMatrix<T> {
    /// Evaluates and caches all ordered pairwise forward values in parallel
    /// over disjoint rows (available with the `parallel` feature).
    pub fn build_parallel<Q>(points: Vec<T>, quasipseudometric: &Q) -> Self
    where
        Q: Quasipseudometric<T> + Sync + ?Sized,
    {
        let n = points.len();
        let mut values = vec![0.0; n * n];
        let threads = worker_count(n);
        if threads <= 1 {
            for (i, a) in points.iter().enumerate() {
                for (j, b) in points.iter().enumerate() {
                    values[i * n + j] = quasipseudometric.value(a, b);
                }
            }
            return Self { points, values };
        }
        let chunk = n.div_ceil(threads);
        let shared_points: &[T] = &points;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (chunk_index, rows) in values.chunks_mut(chunk * n).enumerate() {
                let start = chunk_index * chunk;
                handles.push(scope.spawn(move || {
                    for (local_i, row) in rows.chunks_mut(n).enumerate() {
                        let a = &shared_points[start + local_i];
                        for (j, b) in shared_points.iter().enumerate() {
                            row[j] = quasipseudometric.value(a, b);
                        }
                    }
                }));
            }
            for handle in handles {
                handle.join().expect("matrix worker panicked");
            }
        });
        Self { points, values }
    }
}

impl<T> RadiusIndex<T> for DistanceMatrix<T> {
    fn induced_radii<Q>(&self, points: &[T], _quasipseudometric: &Q) -> Result<Vec<f64>, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        if points.len() != self.len() {
            return Err(BallError::LengthMismatch {
                points: points.len(),
                radii: self.len(),
            });
        }
        if self.len() < 2 {
            return Err(BallError::NoNeighbors);
        }
        (0..self.len())
            .map(|i| {
                self.nearest_neighbor(i)
                    .map(|nn| nn.quasipseudometric)
                    .ok_or(BallError::NoNeighbors)
            })
            .collect()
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

    #[test]
    fn distance_matrix_caches_asymmetric_values() {
        let forward = |a: &i64, b: &i64| (*b - *a).max(0) as f64;
        let matrix = DistanceMatrix::build(vec![0_i64, 3_i64, 10_i64], &forward);
        assert_eq!(matrix.len(), 3);
        assert_eq!(matrix.value(0, 1), Some(3.0));
        assert_eq!(matrix.value(1, 0), Some(0.0));
        assert_eq!(matrix.value(0, 3), None);

        let nn = matrix.nearest_neighbor(0).unwrap();
        assert_eq!(nn.index, 1); // d(0,3)=3 < d(0,10)=10
        assert_eq!(nn.quasipseudometric, 3.0);
        assert_eq!(matrix.nearest_neighbor(1).unwrap().quasipseudometric, 0.0);
    }

    #[test]
    fn distance_matrix_induces_cover_without_recomputing() {
        use std::cell::Cell;

        let points = vec![0_i64, 7_i64, 10_i64];
        let calls = Cell::new(0_usize);
        let counted_qp = |a: &i64, b: &i64| {
            calls.set(calls.get() + 1);
            abs_qp(a, b)
        };
        let matrix = DistanceMatrix::build(points, &counted_qp);
        assert_eq!(calls.get(), 9); // n^2 evaluations, once

        // Inducing from the matrix performs zero additional quasipseudometric calls.
        let cover = BallCover::from_matrix(matrix, &counted_qp).unwrap();
        assert_eq!(calls.get(), 9);
        assert_eq!(cover.radii(), &[7.0, 3.0, 3.0]);
    }

    #[test]
    fn distance_matrix_rejects_mismatched_point_count() {
        let matrix = DistanceMatrix::build(vec![0_i64, 1_i64], &abs_qp);
        let err = matrix
            .induced_radii(&[0_i64, 1_i64, 2_i64], &abs_qp)
            .unwrap_err();
        assert_eq!(
            err,
            BallError::LengthMismatch {
                points: 3,
                radii: 2
            }
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_induced_radii_match_sequential() {
        let points: Vec<i64> = (0..40).map(|i| i * 3 - 50).collect();
        assert_eq!(
            parallel_induced_radii(&points, &abs_qp).unwrap(),
            induced_radii(&points, &abs_qp).unwrap()
        );
        let sequential = BallCover::induce(points.clone(), &abs_qp).unwrap();
        let parallel = BallCover::induce_parallel(points.clone(), &abs_qp).unwrap();
        assert_eq!(sequential, parallel);
        assert_eq!(
            DistanceMatrix::build_parallel(points.clone(), &abs_qp),
            DistanceMatrix::build(points, &abs_qp)
        );
    }
}
