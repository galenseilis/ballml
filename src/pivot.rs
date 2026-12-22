//! Pivot-based pruning index for quasipseudometrics with a bounded relaxed
//! triangle inequality.
//!
//! For an asserted relaxed triangle constant `K >= 1` satisfying
//! `d(a, c) <= K * (d(a, b) + d(b, c))` for triples from the dataset, any
//! pivot `p` gives the lower bounds
//! `d(a, c) >= d(a, p) / K - d(c, p)` and
//! `d(a, c) >= d(p, c) / K - d(p, a)`. Radius induction sorts candidate points
//! by their tightest pivot lower bound and evaluates the quasipseudometric only
//! until the remaining bounds cannot beat or tie the current best value.
//!
//! The bound is an assumption supplied by the caller (for example, an upper
//! bound informed by [`qp_diagnostics`](crate::qp_diagnostics)). Use
//! [`PivotIndex::verify`] to check exact agreement with brute-force induction.

use crate::ball::induced_radii;
use crate::error::{BallError, ParameterError};
use crate::index::RadiusIndex;
use crate::quasipseudometric::Quasipseudometric;

/// Pivot index using cached forward values to and from selected pivots.
#[derive(Debug, Clone)]
pub struct PivotIndex<T> {
    points: Vec<T>,
    pivots: Vec<usize>,
    relaxed_constant: f64,
    to_pivot: Vec<f64>,
    from_pivot: Vec<f64>,
}

impl<T> PivotIndex<T> {
    /// Builds a pivot index over `points` with `pivot_count` farthest-first
    /// pivots and asserted relaxed triangle constant `relaxed_constant`.
    ///
    /// Returns [`ParameterError::InvalidRelaxedConstant`] unless `K` is finite
    /// and at least `1.0`. Pivot selection uses symmetrized spread
    /// `d(i, p) + d(p, i)` so asymmetric quasipseudometrics are supported.
    pub fn build<Q>(
        points: Vec<T>,
        quasipseudometric: &Q,
        pivot_count: usize,
        relaxed_constant: f64,
    ) -> Result<Self, ParameterError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        if !relaxed_constant.is_finite() || relaxed_constant < 1.0 {
            return Err(ParameterError::InvalidRelaxedConstant {
                constant: relaxed_constant,
            });
        }
        let n = points.len();
        let p = pivot_count.min(n);
        let mut pivots = Vec::with_capacity(p);
        let mut to_pivot = vec![0.0; n * p];
        let mut from_pivot = vec![0.0; p * n];

        for k in 0..p {
            let chosen = if k == 0 {
                0
            } else {
                let mut best_index = usize::MAX;
                let mut best_spread = f64::NEG_INFINITY;
                for i in 0..n {
                    if pivots.contains(&i) {
                        continue;
                    }
                    let mut spread = f64::INFINITY;
                    for m in 0..k {
                        let candidate = to_pivot[i * p + m] + from_pivot[m * n + i];
                        spread = spread.min(candidate);
                    }
                    if spread > best_spread {
                        best_spread = spread;
                        best_index = i;
                    }
                }
                best_index
            };
            pivots.push(chosen);
            for i in 0..n {
                to_pivot[i * p + k] = quasipseudometric.value(&points[i], &points[chosen]);
                from_pivot[k * n + i] = quasipseudometric.value(&points[chosen], &points[i]);
            }
        }
        Ok(Self {
            points,
            pivots,
            relaxed_constant,
            to_pivot,
            from_pivot,
        })
    }

    /// Returns the dataset points tied to this index.
    pub fn points(&self) -> &[T] {
        &self.points
    }

    /// Consumes the index and returns its points.
    pub fn into_points(self) -> Vec<T> {
        self.points
    }

    /// Returns the number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns whether the index has no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Returns the selected pivot indices.
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// Returns the asserted relaxed triangle constant.
    pub fn relaxed_constant(&self) -> f64 {
        self.relaxed_constant
    }

    /// Returns the number of quasipseudometric evaluations performed at build.
    pub fn build_evaluations(&self) -> usize {
        2 * self.points.len() * self.pivots.len()
    }

    /// Computes induced radii and reports how many quasipseudometric
    /// evaluations were needed for induction.
    pub fn induced_radii_with_evaluations<Q>(
        &self,
        points: &[T],
        quasipseudometric: &Q,
    ) -> Result<(Vec<f64>, usize), BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let n = points.len();
        if n != self.points.len() {
            return Err(BallError::LengthMismatch {
                points: n,
                radii: self.points.len(),
            });
        }
        if n < 2 {
            return Err(BallError::NoNeighbors);
        }
        let p = self.pivots.len();
        let k = self.relaxed_constant;
        let mut radii = Vec::with_capacity(n);
        let mut evaluations = 0_usize;

        for i in 0..n {
            let mut ordered: Vec<(f64, usize)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let mut lower = f64::NEG_INFINITY;
                    for m in 0..p {
                        // From d(i, p) <= K * (d(i, j) + d(j, p)).
                        let forward = self.to_pivot[i * p + m] / k - self.to_pivot[j * p + m];
                        // From d(p, j) <= K * (d(p, i) + d(i, j)).
                        let backward = self.from_pivot[m * n + j] / k - self.from_pivot[m * n + i];
                        let bound = forward.max(backward);
                        if bound.is_nan() {
                            lower = f64::NEG_INFINITY;
                            break;
                        }
                        lower = lower.max(bound);
                    }
                    (lower, j)
                })
                .collect();
            ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut best = f64::INFINITY;
            for (lower, j) in ordered {
                if best.is_finite() && lower >= best {
                    break;
                }
                let value = quasipseudometric.value(&points[i], &points[j]);
                evaluations += 1;
                if value < best {
                    best = value;
                }
            }
            radii.push(best);
        }
        Ok((radii, evaluations))
    }

    /// Checks whether the asserted relaxed triangle bound yields exactly the
    /// same induced radii as brute-force induction on `points`.
    pub fn verify<Q>(&self, points: &[T], quasipseudometric: &Q) -> Result<bool, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let (pruned, _) = self.induced_radii_with_evaluations(points, quasipseudometric)?;
        Ok(pruned == induced_radii(points, quasipseudometric)?)
    }
}

impl<T> RadiusIndex<T> for PivotIndex<T> {
    fn induced_radii<Q>(&self, points: &[T], quasipseudometric: &Q) -> Result<Vec<f64>, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        self.induced_radii_with_evaluations(points, quasipseudometric)
            .map(|(radii, _)| radii)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BallCover, EuclideanQp, Quasipseudometric};

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn pivot_index_matches_brute_force_for_metrics() {
        let points: Vec<i64> = (0..30).map(|i| i * 3 - 40).collect();
        let index = PivotIndex::build(points.clone(), &abs_qp, 4, 1.0).unwrap();
        assert_eq!(index.pivots().len(), 4);
        assert!(index.verify(&points, &abs_qp).unwrap());
        let cover = BallCover::induce_with(points.clone(), &index, &abs_qp).unwrap();
        assert_eq!(cover, BallCover::induce(points, &abs_qp).unwrap());
    }

    #[test]
    fn pivot_index_handles_asymmetric_relaxed_triangle_qp() {
        // Forward cost adds a penalty for increasing x; |.| and max(0, .)
        // are subadditive, so d(a, c) <= d(a, b) + d(b, c) despite asymmetry.
        let qp = |a: &[f64; 2], b: &[f64; 2]| {
            (a[0] - b[0]).abs() + 0.4 * (a[0] - b[0]).max(0.0) + 1.5 * (a[1] - b[1]).abs()
        };
        let points: Vec<[f64; 2]> = (0..20)
            .map(|i| [(i as f64 * 2.3).sin() * 5.0, (i as f64 * 1.7).cos() * 5.0])
            .collect();
        assert_ne!(
            qp.value(&points[0], &points[1]),
            qp.value(&points[1], &points[0])
        );
        let index = PivotIndex::build(points.clone(), &qp, 5, 1.0).unwrap();
        assert!(index.verify(&points, &qp).unwrap());
        assert_eq!(
            BallCover::induce_with(points.clone(), &index, &qp).unwrap(),
            BallCover::induce(points, &qp).unwrap()
        );
    }

    #[test]
    fn pivot_index_reports_evaluation_count_and_validates_constant() {
        let abs_f64 = |a: &f64, b: &f64| (a - b).abs();
        let points: Vec<f64> = (0..40).map(|i| i as f64 * 0.5).collect();
        let index = PivotIndex::build(points.clone(), &abs_f64, 4, 1.0).unwrap();
        let (radii, evaluations) = index
            .induced_radii_with_evaluations(&points, &abs_f64)
            .unwrap();
        assert_eq!(radii, induced_radii(&points, &abs_f64).unwrap());
        assert_eq!(index.build_evaluations(), 2 * 40 * 4);
        assert!(evaluations < 40 * 39);
        assert_eq!(
            PivotIndex::build(points, &abs_f64, 4, 0.5).unwrap_err(),
            ParameterError::InvalidRelaxedConstant { constant: 0.5 }
        );
    }

    #[test]
    fn euclidean_points_work_with_pivot_index() {
        let points: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 4.0]];
        let qp = EuclideanQp;
        let index = PivotIndex::build(points.clone(), &qp, 2, 1.0).unwrap();
        assert_eq!(
            index.induced_radii(&points, &qp).unwrap(),
            induced_radii(&points, &qp).unwrap()
        );
        assert_eq!(qp.value(&points[0], &points[3]), 5.0);
    }
}
