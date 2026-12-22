//! Observation-error handling for noisy targets.
//!
//! Targets can carry an observation variance via [`NoisyTarget`]. Under a
//! convex combination with weights `w_i`, the mixed mean is `sum w_i * y_i` and
//! (assuming independent observation errors) the mixed variance is
//! `sum w_i^2 * var_i`. [`VarianceWeighting`] decorates any [`Weighting`] so
//! that more reliable (lower-variance) observations receive larger weights,
//! while the final weights remain a validated convex combination.

use crate::error::ParameterError;
use crate::predict::WeightedMix;
use crate::weight::{Candidate, Weighting};

/// A target value together with its observation variance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoisyTarget {
    /// Observed target value (mean/estimate).
    pub value: f64,
    /// Observation variance (finite and non-negative).
    pub variance: f64,
}

impl NoisyTarget {
    /// Constructs a noisy target, validating that `value` is finite and
    /// `variance` is finite and non-negative.
    pub fn new(value: f64, variance: f64) -> Result<Self, ParameterError> {
        if !value.is_finite() {
            return Err(ParameterError::InvalidValue { value });
        }
        if !variance.is_finite() || variance < 0.0 {
            return Err(ParameterError::InvalidVariance { index: 0, variance });
        }
        Ok(Self { value, variance })
    }

    /// Standard deviation of the observation (square root of variance).
    pub fn standard_deviation(&self) -> f64 {
        self.variance.sqrt()
    }
}

impl WeightedMix for NoisyTarget {
    /// Mixes means linearly and variances quadratically:
    /// `value = sum w_i * value_i`, `variance = sum w_i^2 * variance_i`.
    ///
    /// Returns `None` for empty items, non-convex weights, or invalid target
    /// values/variances. Assumes independent observation errors.
    fn weighted_mix(items: &[(f64, &Self)]) -> Option<Self> {
        if items.is_empty() {
            return None;
        }
        let mut value = 0.0_f64;
        let mut variance = 0.0_f64;
        let mut sum = 0.0_f64;
        for (w, item) in items {
            if !w.is_finite()
                || *w < 0.0
                || !item.value.is_finite()
                || !item.variance.is_finite()
                || item.variance < 0.0
            {
                return None;
            }
            value += *w * item.value;
            variance += *w * *w * item.variance;
            sum += *w;
        }
        if (sum - 1.0).abs() > 1e-12 {
            return None;
        }
        Some(Self { value, variance })
    }
}

/// Decorates a base [`Weighting`] with per-observation variance.
///
/// Candidate `i` (dataset index `c.index`) receives base weight `b_i`,
/// modified by its precision `1 / variance[c.index]` and renormalized to a
/// convex combination. Zero-variance observations are treated as infinitely
/// precise: among candidates with positive base weight, all weight is given
/// to zero-variance ones (split proportionally to their base weights).
/// Candidates whose dataset index is out of range or whose variance is invalid
/// receive zero weight.
#[derive(Debug, Clone)]
pub struct VarianceWeighting<W> {
    base: W,
    variances: Vec<f64>,
}

impl<W> VarianceWeighting<W> {
    /// Validates `variances` (finite and non-negative) and wraps `base`.
    pub fn new(base: W, variances: Vec<f64>) -> Result<Self, ParameterError> {
        for (index, &variance) in variances.iter().enumerate() {
            if !variance.is_finite() || variance < 0.0 {
                return Err(ParameterError::InvalidVariance { index, variance });
            }
        }
        Ok(Self { base, variances })
    }

    /// Returns the per-observation variances.
    pub fn variances(&self) -> &[f64] {
        &self.variances
    }

    /// Returns the underlying base weighting strategy.
    pub fn base(&self) -> &W {
        &self.base
    }
}

impl<T, W> Weighting<T> for VarianceWeighting<W>
where
    W: Weighting<T>,
{
    fn weights(&self, query: &T, candidates: &[Candidate<'_, T>]) -> Vec<f64> {
        let base = self.base.weights(query, candidates);
        if base.len() != candidates.len() || candidates.is_empty() {
            return base;
        }
        // Propagate invalid base weights so `weight_candidates` reports them.
        if base.iter().any(|&b| !b.is_finite() || b < 0.0) {
            return base;
        }

        let mut raw = vec![0.0_f64; candidates.len()];
        let mut has_exact = false;
        for (&b, candidate) in base.iter().zip(candidates) {
            if b > 0.0
                && self
                    .variances
                    .get(candidate.index)
                    .is_some_and(|&v| v == 0.0)
            {
                has_exact = true;
                break;
            }
        }

        for (i, (&b, candidate)) in base.iter().zip(candidates).enumerate() {
            if b == 0.0 {
                continue;
            }
            let Some(&variance) = self.variances.get(candidate.index) else {
                continue;
            };
            raw[i] = if has_exact {
                if variance == 0.0 {
                    b
                } else {
                    0.0
                }
            } else {
                b / variance
            };
        }

        let sum: f64 = raw.iter().sum();
        if !sum.is_finite() || sum == 0.0 {
            // Downstream validation raises WeightingError::NotNormalized.
            return vec![0.0; candidates.len()];
        }
        raw.into_iter().map(|w| w / sum).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{weight_candidates, InverseDistanceWeighting};

    #[derive(Debug)]
    struct UniformWeighting;

    impl<T> Weighting<T> for UniformWeighting {
        fn weights(&self, _query: &T, candidates: &[Candidate<'_, T>]) -> Vec<f64> {
            if candidates.is_empty() {
                Vec::new()
            } else {
                vec![1.0 / candidates.len() as f64; candidates.len()]
            }
        }
    }

    fn abs_qp(a: &f64, b: &f64) -> f64 {
        (a - b).abs()
    }

    fn candidates<'a>(points: &'a [f64], query: &f64) -> Vec<Candidate<'a, f64>> {
        points
            .iter()
            .enumerate()
            .map(|(index, point)| Candidate {
                index,
                point,
                quasipseudometric: abs_qp(query, point),
            })
            .collect()
    }

    #[test]
    fn noisy_target_mixes_mean_and_independent_variance() {
        let a = NoisyTarget::new(2.0, 1.0).unwrap();
        let b = NoisyTarget::new(6.0, 4.0).unwrap();
        let mixed = NoisyTarget::weighted_mix(&[(0.75, &a), (0.25, &b)]).unwrap();
        assert!((mixed.value - 3.0).abs() < 1e-12);
        assert!((mixed.variance - (0.75 * 0.75 * 1.0 + 0.25 * 0.25 * 4.0)).abs() < 1e-12);
        assert!((mixed.standard_deviation() - 0.8125_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn noisy_target_validates_parameters() {
        assert!(matches!(
            NoisyTarget::new(f64::NAN, 1.0),
            Err(ParameterError::InvalidValue { value }) if value.is_nan()
        ));
        assert_eq!(
            NoisyTarget::new(1.0, -0.5),
            Err(ParameterError::InvalidVariance {
                index: 0,
                variance: -0.5
            })
        );
        assert_eq!(NoisyTarget::weighted_mix(&[]), None);
    }

    #[test]
    fn variance_weighting_favors_precise_observations() {
        let points = [0.0_f64, 1.0, 2.0];
        let query = 1.0_f64;
        let cs = candidates(&points, &query);
        // Equal base weights for the two symmetric neighbors at 0 and 2;
        // the one with lower variance (point 0) should dominate.
        let base = UniformWeighting;
        let weighting = VarianceWeighting::new(base, vec![0.25, 100.0, 1.0]).unwrap();
        let weighted = weight_candidates(&query, cs, &weighting).unwrap();
        assert!(weighted[0].weight > weighted[2].weight);
        let sum: f64 = weighted.iter().map(|w| w.weight).sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn zero_variance_observation_takes_all_positive_base_weight() {
        let points = [0.0_f64, 1.0, 2.0];
        let query = 1.0_f64;
        let cs = candidates(&points, &query);
        let weighting =
            VarianceWeighting::new(InverseDistanceWeighting::default(), vec![0.1, 0.0, 0.1])
                .unwrap();
        // IDW gives zero base weight to point 1 (exact match), so zero variance
        // there does not pull weight away from points 0 and 2.
        let weighted = weight_candidates(&query, cs, &weighting).unwrap();
        assert_eq!(weighted[1].weight, 1.0);

        let cs2 = candidates(&points, &0.5_f64);
        let weighting2 = VarianceWeighting::new(UniformWeighting, vec![1.0, 0.0, 1.0]).unwrap();
        let weighted2 = weight_candidates(&0.5_f64, cs2, &weighting2).unwrap();
        assert_eq!(weighted2[1].weight, 1.0);
    }

    #[test]
    fn invalid_variances_are_rejected() {
        assert_eq!(
            VarianceWeighting::new(UniformWeighting, vec![1.0, -1.0]).unwrap_err(),
            ParameterError::InvalidVariance {
                index: 1,
                variance: -1.0
            }
        );
    }
}
