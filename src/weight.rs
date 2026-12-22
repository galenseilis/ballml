//! Candidate selection and convex-combination weighting.

use crate::ball::{Ball, Boundary};
use crate::error::WeightingError;
use crate::quasipseudometric::Quasipseudometric;

/// A candidate point for weighting/prediction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate<'a, T> {
    /// Index of the point in the source dataset.
    pub index: usize,
    /// Reference to the point.
    pub point: &'a T,
    /// Forward quasipseudometric value from the query to this point.
    pub quasipseudometric: f64,
}

/// A candidate with an assigned weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedCandidate<'a, T> {
    /// The selected candidate.
    pub candidate: Candidate<'a, T>,
    /// Weight assigned by a [`Weighting`] strategy.
    pub weight: f64,
}

/// Strategy for assigning convex-combination weights to candidates.
///
/// Implementations must return one finite, non-negative weight per candidate,
/// in the same order as `candidates`, and the weights must sum to `1.0`.
/// `weight_candidates` validates this contract.
pub trait Weighting<T> {
    /// Returns one weight per candidate, in the same order as `candidates`.
    fn weights(&self, query: &T, candidates: &[Candidate<'_, T>]) -> Vec<f64>;
}

/// Inverse-distance weighting.
///
/// For each candidate with quasipseudometric value `d_i`:
/// - if any `d_i == 0`, exact matches receive equal weight and others receive 0;
/// - otherwise `w_i = (1 / d_i^power) / sum_j (1 / d_j^power)`.
///
/// This produces a convex combination (weights are non-negative and sum to 1).
#[derive(Debug, Clone, Copy)]
pub struct InverseDistanceWeighting {
    /// Exponent applied to quasipseudometric values (`1.0` by default).
    pub power: f64,
}

impl Default for InverseDistanceWeighting {
    fn default() -> Self {
        Self { power: 1.0 }
    }
}

impl<T> Weighting<T> for InverseDistanceWeighting {
    fn weights(&self, _query: &T, candidates: &[Candidate<'_, T>]) -> Vec<f64> {
        if candidates.is_empty() {
            return Vec::new();
        }
        if candidates.iter().any(|c| c.quasipseudometric == 0.0) {
            let matches = candidates
                .iter()
                .filter(|c| c.quasipseudometric == 0.0)
                .count() as f64;
            return candidates
                .iter()
                .map(|c| {
                    if c.quasipseudometric == 0.0 {
                        1.0 / matches
                    } else {
                        0.0
                    }
                })
                .collect();
        }

        let inv: Vec<f64> = candidates
            .iter()
            .map(|c| 1.0 / c.quasipseudometric.powf(self.power))
            .collect();
        let sum: f64 = inv.iter().sum();
        inv.into_iter().map(|w| w / sum).collect()
    }
}

/// Returns candidates for all points (global approximation).
pub fn global_candidates<'a, T, Q>(
    query: &T,
    points: &'a [T],
    quasipseudometric: &Q,
) -> Vec<Candidate<'a, T>>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    points
        .iter()
        .enumerate()
        .map(|(index, point)| Candidate {
            index,
            point,
            quasipseudometric: quasipseudometric.value(query, point),
        })
        .collect()
}

/// Returns candidates whose induced balls contain `query` (local approximation).
///
/// `balls` is expected to correspond to the dataset points in order; the
/// returned candidate index is the ball/point index.
pub fn local_candidates<'b, T, Q>(
    query: &T,
    balls: &[Ball<'b, T>],
    quasipseudometric: &Q,
    boundary: Boundary,
) -> Vec<Candidate<'b, T>>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    balls
        .iter()
        .enumerate()
        .filter_map(|(index, ball)| {
            if ball.contains(query, quasipseudometric, boundary) {
                Some(Candidate {
                    index,
                    point: ball.center(),
                    quasipseudometric: quasipseudometric.value(query, ball.center()),
                })
            } else {
                None
            }
        })
        .collect()
}

/// Returns one candidate list per query for all points (global approximation).
pub fn global_candidates_batch<'a, T, Q>(
    queries: &[T],
    points: &'a [T],
    quasipseudometric: &Q,
) -> Vec<Vec<Candidate<'a, T>>>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    queries
        .iter()
        .map(|query| global_candidates(query, points, quasipseudometric))
        .collect()
}

/// Returns one candidate list per query for induced balls (local approximation).
pub fn local_candidates_batch<'b, T, Q>(
    queries: &[T],
    balls: &[Ball<'b, T>],
    quasipseudometric: &Q,
    boundary: Boundary,
) -> Vec<Vec<Candidate<'b, T>>>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    queries
        .iter()
        .map(|query| local_candidates(query, balls, quasipseudometric, boundary))
        .collect()
}

/// Parallel batch version of [`global_candidates_batch`] (requires the
/// `parallel` feature and `T: Sync`, `Q: Sync`).
#[cfg(feature = "parallel")]
pub fn global_candidates_batch_parallel<'a, T, Q>(
    queries: &[T],
    points: &'a [T],
    quasipseudometric: &Q,
) -> Vec<Vec<Candidate<'a, T>>>
where
    T: Sync,
    Q: Quasipseudometric<T> + Sync + ?Sized,
{
    crate::parallel::map(queries, |query| {
        global_candidates(query, points, quasipseudometric)
    })
}

/// Parallel batch version of [`local_candidates_batch`] (requires the
/// `parallel` feature and `T: Sync`, `Q: Sync`).
#[cfg(feature = "parallel")]
pub fn local_candidates_batch_parallel<'b, T, Q>(
    queries: &[T],
    balls: &[Ball<'b, T>],
    quasipseudometric: &Q,
    boundary: Boundary,
) -> Vec<Vec<Candidate<'b, T>>>
where
    T: Sync,
    Q: Quasipseudometric<T> + Sync + ?Sized,
{
    crate::parallel::map(queries, |query| {
        local_candidates(query, balls, quasipseudometric, boundary)
    })
}

/// Assigns weights to candidates using `weighting` and validates convexity.
///
/// Returns an error if weights are missing, have the wrong length, are invalid,
/// or do not sum to `1.0` (tolerance `1e-12`). No post-normalization is applied.
pub fn weight_candidates<'a, T, W>(
    query: &T,
    candidates: Vec<Candidate<'a, T>>,
    weighting: &W,
) -> Result<Vec<WeightedCandidate<'a, T>>, WeightingError>
where
    W: Weighting<T> + ?Sized,
{
    if candidates.is_empty() {
        return Err(WeightingError::NoCandidates);
    }
    let weights = weighting.weights(query, &candidates);
    if weights.len() != candidates.len() {
        return Err(WeightingError::LengthMismatch {
            candidates: candidates.len(),
            weights: weights.len(),
        });
    }
    let mut sum = 0.0_f64;
    for (index, weight) in weights.iter().copied().enumerate() {
        if !weight.is_finite() || weight < 0.0 {
            return Err(WeightingError::InvalidWeight { index, weight });
        }
        sum += weight;
    }
    if (sum - 1.0).abs() > 1e-12 {
        return Err(WeightingError::NotNormalized { sum });
    }
    Ok(candidates
        .into_iter()
        .zip(weights)
        .map(|(candidate, weight)| WeightedCandidate { candidate, weight })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::induce_balls;

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn inverse_distance_weights_sum_to_one() {
        let points = [0_i64, 2_i64, 4_i64];
        let query = 1_i64;
        let candidates = global_candidates(&query, &points, &abs_qp);
        let weighted =
            weight_candidates(&query, candidates, &InverseDistanceWeighting::default()).unwrap();
        let sum: f64 = weighted.iter().map(|w| w.weight).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(weighted[0].weight > weighted[2].weight); // closer point gets more weight
    }

    #[test]
    fn inverse_distance_prefers_exact_match() {
        let points = [0_i64, 2_i64, 4_i64];
        let query = 2_i64;
        let candidates = global_candidates(&query, &points, &abs_qp);
        let weighted =
            weight_candidates(&query, candidates, &InverseDistanceWeighting::default()).unwrap();
        assert_eq!(weighted[1].weight, 1.0);
        assert_eq!(weighted[0].weight, 0.0);
        assert_eq!(weighted[2].weight, 0.0);
    }

    #[test]
    fn inverse_distance_splits_exact_matches() {
        let points = [0_i64, 2_i64, 2_i64, 4_i64];
        let query = 2_i64;
        let candidates = global_candidates(&query, &points, &abs_qp);
        let weighted =
            weight_candidates(&query, candidates, &InverseDistanceWeighting::default()).unwrap();
        assert_eq!(weighted[1].weight, 0.5);
        assert_eq!(weighted[2].weight, 0.5);
        assert_eq!(weighted[0].weight, 0.0);
        assert_eq!(weighted[3].weight, 0.0);
    }

    #[test]
    fn weighting_rejects_unnormalized_weights() {
        struct Bad;
        impl Weighting<i64> for Bad {
            fn weights(&self, _query: &i64, candidates: &[Candidate<'_, i64>]) -> Vec<f64> {
                vec![1.0; candidates.len()]
            }
        }
        let points = [0_i64, 2_i64];
        let query = 1_i64;
        let candidates = global_candidates(&query, &points, &abs_qp);
        let err = weight_candidates(&query, candidates, &Bad).unwrap_err();
        assert_eq!(err, WeightingError::NotNormalized { sum: 2.0 });
    }

    #[test]
    fn weighting_rejects_invalid_and_wrong_length_weights() {
        struct Negative;
        impl Weighting<i64> for Negative {
            fn weights(&self, _query: &i64, _candidates: &[Candidate<'_, i64>]) -> Vec<f64> {
                vec![1.5, -0.5]
            }
        }
        struct Short;
        impl Weighting<i64> for Short {
            fn weights(&self, _query: &i64, _candidates: &[Candidate<'_, i64>]) -> Vec<f64> {
                vec![1.0]
            }
        }
        let points = [0_i64, 2_i64];
        let query = 1_i64;
        let candidates = global_candidates(&query, &points, &abs_qp);
        assert_eq!(
            weight_candidates(&query, candidates.clone(), &Negative).unwrap_err(),
            WeightingError::InvalidWeight {
                index: 1,
                weight: -0.5
            }
        );
        assert_eq!(
            weight_candidates(&query, candidates, &Short).unwrap_err(),
            WeightingError::LengthMismatch {
                candidates: 2,
                weights: 1
            }
        );
    }

    #[test]
    fn local_candidates_use_induced_balls() {
        let points = [0_i64, 7_i64, 10_i64];
        let balls = induce_balls(&points, &abs_qp).unwrap();
        // query 6 is inside b0 (radius 7, d(0,6)=6) and b1 (radius 3, d(7,6)=1) but not b2 (radius 3, d(10,6)=4)
        let local = local_candidates(&6_i64, &balls, &abs_qp, Boundary::Exclude);
        let mut indices: Vec<usize> = local.iter().map(|c| c.index).collect();
        indices.sort();
        assert_eq!(indices, vec![0, 1]);
    }

    #[test]
    fn batch_candidates_match_single_queries() {
        let points = [0_i64, 7_i64, 10_i64];
        let queries = [1_i64, 6_i64, 9_i64];
        let balls = induce_balls(&points, &abs_qp).unwrap();
        assert_eq!(
            global_candidates_batch(&queries, &points, &abs_qp),
            queries
                .iter()
                .map(|q| global_candidates(q, &points, &abs_qp))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            local_candidates_batch(&queries, &balls, &abs_qp, Boundary::Exclude),
            queries
                .iter()
                .map(|q| local_candidates(q, &balls, &abs_qp, Boundary::Exclude))
                .collect::<Vec<_>>()
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_batch_candidates_match_sequential() {
        let points: Vec<i64> = (0..20).map(|i| i * 2).collect();
        let queries: Vec<i64> = (0..15).map(|i| i * 3 - 5).collect();
        let balls = induce_balls(&points, &abs_qp).unwrap();
        assert_eq!(
            global_candidates_batch_parallel(&queries, &points, &abs_qp),
            global_candidates_batch(&queries, &points, &abs_qp)
        );
        assert_eq!(
            local_candidates_batch_parallel(&queries, &balls, &abs_qp, Boundary::Include),
            local_candidates_batch(&queries, &balls, &abs_qp, Boundary::Include)
        );
    }
}
