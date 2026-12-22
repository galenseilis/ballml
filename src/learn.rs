//! Learning quasipseudometric parameters from labeled dissimilarity pairs.
//!
//! All learned parameters respect the library's constraints: feature weights
//! are coefficients of a convex combination, and powers are finite and
//! positive. Optimization is deterministic and dependency-free.

use crate::error::{LearningError, ParameterError};
use crate::quasipseudometric::Quasipseudometric;

/// A pair of numeric feature vectors with a desired forward dissimilarity.
#[derive(Debug, Clone, PartialEq)]
pub struct DissimilarityPair {
    /// First feature vector.
    pub a: Vec<f64>,
    /// Second feature vector (same dimension as `a`).
    pub b: Vec<f64>,
    /// Desired non-negative dissimilarity between `a` and `b`.
    pub target: f64,
}

/// Configuration for convex feature-weight optimization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeatureWeightConfig {
    /// Maximum number of projected gradient steps.
    pub max_iterations: usize,
    /// Stopping threshold on the L1 change in weights between steps.
    pub tolerance: f64,
}

impl Default for FeatureWeightConfig {
    fn default() -> Self {
        Self {
            max_iterations: 2000,
            tolerance: 1e-10,
        }
    }
}

fn validate_targets_and_features(pairs: &[DissimilarityPair]) -> Result<(), LearningError> {
    if pairs.is_empty() {
        return Err(LearningError::Empty);
    }
    for (pair_index, pair) in pairs.iter().enumerate() {
        if !pair.target.is_finite() || pair.target < 0.0 {
            return Err(LearningError::InvalidTarget {
                index: pair_index,
                target: pair.target,
            });
        }
        for (coordinate, &value) in pair.a.iter().chain(pair.b.iter()).enumerate() {
            if !value.is_finite() {
                return Err(LearningError::NonFiniteFeature {
                    pair: pair_index,
                    coordinate: if coordinate < pair.a.len() {
                        coordinate
                    } else {
                        coordinate - pair.a.len()
                    },
                });
            }
        }
    }
    Ok(())
}

fn validate_pairs(pairs: &[DissimilarityPair]) -> Result<usize, LearningError> {
    validate_targets_and_features(pairs)?;
    let first = &pairs[0];
    let dim = first.a.len().max(first.b.len());
    for pair in pairs {
        let pair_dim = pair.a.len().max(pair.b.len());
        if pair_dim != dim {
            return Err(LearningError::DimensionMismatch {
                expected: dim,
                found: pair_dim,
            });
        }
    }
    Ok(dim)
}

/// Euclidean projection onto the probability simplex
/// `{ w >= 0 : sum_i w_i = 1 }`.
fn project_simplex(mut v: Vec<f64>) -> Vec<f64> {
    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let mut cumulative = 0.0_f64;
    let mut rho = 0_usize;
    let mut tau = 0.0_f64;
    for (i, &x) in sorted.iter().enumerate() {
        cumulative += x;
        let candidate = (cumulative - 1.0) / (i + 1) as f64;
        if x - candidate > 0.0 {
            rho = i + 1;
            tau = candidate;
        }
    }
    if rho == 0 {
        // Degenerate input: fall back to uniform weights.
        let uniform = 1.0 / v.len() as f64;
        return vec![uniform; v.len()];
    }
    for x in &mut v {
        *x = (*x - tau).max(0.0);
    }
    v
}

/// Learns convex per-feature weights for an L1-style dissimilarity
/// `sum_j w_j * |a_j - b_j|` minimizing mean squared error to pair targets.
///
/// Uses projected gradient descent with a step size derived from the
/// Frobenius-norm Lipschitz bound of the quadratic objective. Returns
/// [`LearningError::InvalidConfig`] if `max_iterations == 0` or `tolerance` is
/// not finite and non-negative.
pub fn learn_feature_weights(
    pairs: &[DissimilarityPair],
    config: FeatureWeightConfig,
) -> Result<Vec<f64>, LearningError> {
    let dim = validate_pairs(pairs)?;
    if config.max_iterations == 0 || !config.tolerance.is_finite() || config.tolerance < 0.0 {
        return Err(LearningError::InvalidConfig);
    }

    let n = pairs.len() as f64;
    let differences: Vec<Vec<f64>> = pairs
        .iter()
        .map(|p| {
            (0..dim)
                .map(|j| {
                    let x = p.a.get(j).copied().unwrap_or(0.0);
                    let y = p.b.get(j).copied().unwrap_or(0.0);
                    (x - y).abs()
                })
                .collect()
        })
        .collect();
    let frobenius_sq: f64 = differences
        .iter()
        .flat_map(|row| row.iter().map(|&d| d * d))
        .sum();

    let mut weights = vec![1.0 / dim as f64; dim];
    if frobenius_sq == 0.0 {
        // All pairs are identical in every feature; uniform weights are optimal.
        return Ok(weights);
    }
    let lipschitz = 2.0 * frobenius_sq / n;
    let step = 1.0 / lipschitz;

    for _ in 0..config.max_iterations {
        let mut gradient = vec![0.0_f64; dim];
        for (row, pair) in differences.iter().zip(pairs) {
            let prediction: f64 = row.iter().zip(&weights).map(|(&d, &w)| d * w).sum();
            let error = prediction - pair.target;
            for (j, &d) in row.iter().enumerate() {
                gradient[j] += error * d;
            }
        }
        for g in &mut gradient {
            *g *= 2.0 / n;
        }
        let next = project_simplex(
            weights
                .iter()
                .zip(&gradient)
                .map(|(&w, &g)| w - step * g)
                .collect(),
        );
        let change: f64 = next
            .iter()
            .zip(&weights)
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        weights = next;
        if change <= config.tolerance {
            break;
        }
    }
    Ok(weights)
}

/// Weighted L1 quasipseudometric with convex feature weights.
///
/// Shorter vectors are zero-padded to `weights.len()`; vectors longer than
/// `weights` are a domain violation and yield `f64::NAN`.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedL1Qp {
    weights: Vec<f64>,
}

impl WeightedL1Qp {
    /// Constructs a weighted L1 quasipseudometric from convex feature weights.
    pub fn new(weights: Vec<f64>) -> Result<Self, ParameterError> {
        if weights.is_empty()
            || weights.iter().any(|&w| !w.is_finite() || w < 0.0)
            || (weights.iter().sum::<f64>() - 1.0).abs() > 1e-12
        {
            return Err(ParameterError::InvalidFeatureWeights);
        }
        Ok(Self { weights })
    }

    /// Learns convex feature weights from `pairs` and returns the fitted
    /// quasipseudometric.
    pub fn from_pairs(
        pairs: &[DissimilarityPair],
        config: FeatureWeightConfig,
    ) -> Result<Self, LearningError> {
        let weights = learn_feature_weights(pairs, config)?;
        Ok(Self { weights })
    }

    /// Returns the convex feature weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

impl<T> Quasipseudometric<T> for WeightedL1Qp
where
    T: AsRef<[f64]> + ?Sized,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        let a = a.as_ref();
        let b = b.as_ref();
        if a.len() > self.weights.len() || b.len() > self.weights.len() {
            return f64::NAN;
        }
        let mut total = 0.0_f64;
        for (j, &w) in self.weights.iter().enumerate() {
            let x = a.get(j).copied().unwrap_or(0.0);
            let y = b.get(j).copied().unwrap_or(0.0);
            if !x.is_finite() || !y.is_finite() {
                return f64::NAN;
            }
            total += w * (x - y).abs();
        }
        total
    }
}

/// Learns the exponent `p > 0` of an `L^p` quasipseudometric from labeled pairs
/// by golden-section minimization of mean squared error on `[lower, upper]`.
///
/// Returns [`LearningError::InvalidBounds`] if bounds are not finite, positive,
/// and strictly ordered.
pub fn learn_lp_power(
    pairs: &[DissimilarityPair],
    lower: f64,
    upper: f64,
) -> Result<f64, LearningError> {
    validate_targets_and_features(pairs)?;
    if !lower.is_finite() || !upper.is_finite() || lower <= 0.0 || upper <= lower {
        return Err(LearningError::InvalidBounds { lower, upper });
    }

    let objective = |power: f64| -> f64 {
        let mut loss = 0.0_f64;
        for pair in pairs {
            let len = pair.a.len().max(pair.b.len());
            let mut sum = 0.0_f64;
            for j in 0..len {
                let x = pair.a.get(j).copied().unwrap_or(0.0);
                let y = pair.b.get(j).copied().unwrap_or(0.0);
                sum += (x - y).abs().powf(power);
            }
            let value = sum.powf(1.0 / power);
            if !value.is_finite() {
                return f64::MAX;
            }
            let error = value - pair.target;
            loss += error * error;
        }
        loss / pairs.len() as f64
    };

    let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut lo = lower;
    let mut hi = upper;
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = objective(c);
    let mut fd = objective(d);
    for _ in 0..200 {
        if (hi - lo).abs() <= 1e-10 * (1.0 + lo.abs() + hi.abs()) {
            break;
        }
        if fc <= fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = objective(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = objective(d);
        }
    }
    Ok((lo + hi) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LpQp;

    #[test]
    fn learn_feature_weights_recovers_convex_weights() {
        let true_weights = [0.2, 0.3, 0.5];
        let differences = [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 1.0],
            [1.0, 1.0, 1.0],
            [3.0, 0.5, 0.25],
            [0.0, 0.0, 4.0],
        ];
        let pairs: Vec<DissimilarityPair> = differences
            .iter()
            .map(|d| DissimilarityPair {
                a: d.to_vec(),
                b: vec![0.0; 3],
                target: d.iter().zip(&true_weights).map(|(&x, &w)| x * w).sum(),
            })
            .collect();
        let learned = learn_feature_weights(&pairs, FeatureWeightConfig::default()).unwrap();
        for (&got, &expected) in learned.iter().zip(&true_weights) {
            assert!(
                (got - expected).abs() < 1e-5,
                "got {got}, expected {expected}"
            );
        }
        assert!((learned.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let qp = WeightedL1Qp::from_pairs(&pairs, FeatureWeightConfig::default()).unwrap();
        assert_eq!(qp.weights(), &learned);
        assert!(qp.value(&vec![1.0, 1.0, 1.0], &vec![0.0, 0.0, 0.0]) > 0.9);
        assert!(qp.value(&vec![1.0], &vec![0.0, 0.0, 0.0, 0.0]).is_nan());
    }

    #[test]
    fn learn_lp_power_recovers_known_exponent() {
        let true_power = 2.5_f64;
        let qp = LpQp::new(true_power).unwrap();
        let vectors = [
            (vec![1.0, 0.0], vec![0.0, 0.0]),
            (vec![2.0, 3.0], vec![0.5, -1.0]),
            (vec![1.0, 2.0, 3.0], vec![0.0, 1.0]),
            (vec![-1.0, 4.0], vec![2.0, 1.0]),
        ];
        let pairs: Vec<DissimilarityPair> = vectors
            .iter()
            .map(|(a, b)| DissimilarityPair {
                a: a.clone(),
                b: b.clone(),
                target: qp.value(a, b),
            })
            .collect();
        let power = learn_lp_power(&pairs, 0.5, 4.0).unwrap();
        assert!((power - true_power).abs() < 1e-4, "learned {power}");
        assert!(LpQp::new(power).is_ok());
    }

    #[test]
    fn learning_validates_inputs() {
        assert_eq!(
            learn_feature_weights(&[], FeatureWeightConfig::default()),
            Err(LearningError::Empty)
        );
        assert_eq!(learn_lp_power(&[], 0.5, 2.0), Err(LearningError::Empty));
        let bad_target = [DissimilarityPair {
            a: vec![1.0],
            b: vec![0.0],
            target: -1.0,
        }];
        assert_eq!(
            learn_feature_weights(&bad_target, FeatureWeightConfig::default()),
            Err(LearningError::InvalidTarget {
                index: 0,
                target: -1.0
            })
        );
        let mismatched = [
            DissimilarityPair {
                a: vec![1.0, 2.0],
                b: vec![0.0, 0.0],
                target: 1.0,
            },
            DissimilarityPair {
                a: vec![1.0],
                b: vec![0.0],
                target: 1.0,
            },
        ];
        assert_eq!(
            learn_feature_weights(&mismatched, FeatureWeightConfig::default()),
            Err(LearningError::DimensionMismatch {
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            learn_lp_power(&mismatched, 0.0, 2.0),
            Err(LearningError::InvalidBounds {
                lower: 0.0,
                upper: 2.0
            })
        );
        assert_eq!(
            WeightedL1Qp::new(vec![0.5, 0.2]),
            Err(ParameterError::InvalidFeatureWeights)
        );
    }
}
