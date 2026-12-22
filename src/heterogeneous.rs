//! Quasipseudometric for heterogeneous records.
//!
//! Records are slices of [`FeatureValue`] (numeric, categorical, or text), and
//! each position has a [`FeatureSpec`] defining how it is compared and what
//! scale normalizes its contribution. Per-feature coefficients are weights of a
//! convex combination (non-negative, finite, summing to 1), so the result is a
//! bounded, scale-controlled dissimilarity over mixed domains.
//!
//! Domain violations are reported as `f64::NAN`: a record with the wrong
//! number of fields, a [`FeatureValue`] variant that does not match its
//! [`FeatureSpec`], or a non-finite numeric value yields `NAN`. Weighting
//! rejects non-finite candidate values rather than silently accepting invalid
//! records.

use crate::error::ParameterError;
use crate::quasipseudometric::{HammingQp, Quasipseudometric};

/// A value in a heterogeneous record.
#[derive(Debug, Clone, PartialEq)]
pub enum FeatureValue {
    /// A real-valued numeric coordinate.
    Numeric(f64),
    /// A categorical value compared by equality.
    Categorical(String),
    /// A UTF-8 string compared by character-position mismatch count.
    Text(String),
}

impl FeatureValue {
    /// Convenience constructor for a numeric feature value.
    pub fn numeric(value: f64) -> Self {
        Self::Numeric(value)
    }

    /// Convenience constructor for a categorical feature value.
    pub fn categorical(value: impl Into<String>) -> Self {
        Self::Categorical(value.into())
    }

    /// Convenience constructor for a text feature value.
    pub fn text(value: impl Into<String>) -> Self {
        Self::Text(value.into())
    }
}

/// Comparison rule for one feature position.
#[derive(Debug, Clone, PartialEq)]
pub enum FeatureSpec {
    /// Normalized absolute difference `|a - b| / scale` (`scale > 0`).
    Numeric { scale: f64 },
    /// `0` if equal, otherwise `mismatch` (`mismatch >= 0`).
    Categorical { mismatch: f64 },
    /// Normalized character mismatch count `Hamming(a, b) / scale` (`scale > 0`).
    Text { scale: f64 },
}

impl FeatureSpec {
    /// Validates the feature's parameters.
    pub fn validate(&self, index: usize) -> Result<(), ParameterError> {
        match *self {
            FeatureSpec::Numeric { scale } | FeatureSpec::Text { scale } => {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(ParameterError::InvalidScale { index, scale });
                }
            }
            FeatureSpec::Categorical { mismatch } => {
                if !mismatch.is_finite() || mismatch < 0.0 {
                    return Err(ParameterError::InvalidMismatch { index, mismatch });
                }
            }
        }
        Ok(())
    }

    /// Computes this feature's dissimilarity, or `f64::NAN` on a domain
    /// mismatch (wrong [`FeatureValue`] variant or non-finite numeric value).
    pub fn value(&self, a: &FeatureValue, b: &FeatureValue) -> f64 {
        match (self, a, b) {
            (
                FeatureSpec::Numeric { scale },
                FeatureValue::Numeric(x),
                FeatureValue::Numeric(y),
            ) => {
                if !x.is_finite() || !y.is_finite() {
                    f64::NAN
                } else {
                    (x - y).abs() / scale
                }
            }
            (
                FeatureSpec::Categorical { mismatch },
                FeatureValue::Categorical(x),
                FeatureValue::Categorical(y),
            ) => {
                if x == y {
                    0.0
                } else {
                    *mismatch
                }
            }
            (FeatureSpec::Text { scale }, FeatureValue::Text(x), FeatureValue::Text(y)) => {
                HammingQp.value(x, y) / scale
            }
            _ => f64::NAN,
        }
    }
}

/// Convex combination of per-feature dissimilarities over heterogeneous records.
#[derive(Debug, Clone, PartialEq)]
pub struct HeterogeneousQp {
    features: Vec<FeatureSpec>,
    weights: Vec<f64>,
}

impl HeterogeneousQp {
    /// Constructs a heterogeneous quasipseudometric from feature rules and
    /// convex-combination weights.
    ///
    /// Returns [`ParameterError::InvalidScale`],
    /// [`ParameterError::InvalidMismatch`], or
    /// [`ParameterError::InvalidFeatureWeights`] when parameters are invalid.
    pub fn new(features: Vec<FeatureSpec>, weights: Vec<f64>) -> Result<Self, ParameterError> {
        if features.is_empty() || weights.len() != features.len() {
            return Err(ParameterError::InvalidFeatureWeights);
        }
        for (index, spec) in features.iter().enumerate() {
            spec.validate(index)?;
        }
        let sum: f64 = weights.iter().sum();
        if weights.iter().any(|&w| !w.is_finite() || w < 0.0) || (sum - 1.0).abs() > 1e-12 {
            return Err(ParameterError::InvalidFeatureWeights);
        }
        Ok(Self { features, weights })
    }

    /// Constructs a heterogeneous quasipseudometric with equal weights.
    pub fn uniform(features: Vec<FeatureSpec>) -> Result<Self, ParameterError> {
        let weights = vec![1.0 / features.len() as f64; features.len()];
        Self::new(features, weights)
    }

    /// Returns the feature rules.
    pub fn features(&self) -> &[FeatureSpec] {
        &self.features
    }

    /// Returns the convex-combination feature weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

impl<T> Quasipseudometric<T> for HeterogeneousQp
where
    T: AsRef<[FeatureValue]> + ?Sized,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        let a = a.as_ref();
        let b = b.as_ref();
        if a.len() != self.features.len() || b.len() != self.features.len() {
            return f64::NAN;
        }
        let mut total = 0.0_f64;
        for (i, spec) in self.features.iter().enumerate() {
            let v = spec.value(&a[i], &b[i]);
            if !v.is_finite() {
                return f64::NAN;
            }
            total += self.weights[i] * v;
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qp() -> HeterogeneousQp {
        HeterogeneousQp::new(
            vec![
                FeatureSpec::Numeric { scale: 10.0 },
                FeatureSpec::Categorical { mismatch: 1.0 },
                FeatureSpec::Text { scale: 4.0 },
            ],
            vec![0.5, 0.3, 0.2],
        )
        .unwrap()
    }

    fn record(x: f64, cat: &str, text: &str) -> Vec<FeatureValue> {
        vec![
            FeatureValue::numeric(x),
            FeatureValue::categorical(cat),
            FeatureValue::text(text),
        ]
    }

    #[test]
    fn heterogeneous_value_combines_normalized_features() {
        let a = record(0.0, "red", "cat");
        let b = record(5.0, "blue", "car");
        // numeric: 5/10 = 0.5, categorical: 1, text: 1/4 = 0.25
        let expected = 0.5 * 0.5 + 0.3 * 1.0 + 0.2 * 0.25;
        assert!((qp().value(&a, &b) - expected).abs() < 1e-12);
        assert_eq!(qp().value(&a, &a), 0.0);
        assert_eq!(qp().value(&a, &b), qp().value(&b, &a));
    }

    #[test]
    fn domain_mismatches_yield_nan() {
        let a = record(0.0, "red", "cat");
        let wrong_variant = vec![
            FeatureValue::numeric(0.0),
            FeatureValue::text("red"),
            FeatureValue::text("cat"),
        ];
        let wrong_length = vec![FeatureValue::numeric(0.0)];
        let non_finite = record(f64::NAN, "red", "cat");
        assert!(qp().value(&a, &wrong_variant).is_nan());
        assert!(qp().value(&a, &wrong_length).is_nan());
        assert!(qp().value(&a, &non_finite).is_nan());
        let slice: &[FeatureValue] = &a;
        assert!(qp().value(&slice, &slice).is_finite());
    }

    #[test]
    fn uniform_weights_are_convex() {
        let uniform = HeterogeneousQp::uniform(vec![
            FeatureSpec::Numeric { scale: 2.0 },
            FeatureSpec::Categorical { mismatch: 0.5 },
        ])
        .unwrap();
        assert_eq!(uniform.weights(), &[0.5, 0.5]);
        let a = vec![FeatureValue::numeric(1.0), FeatureValue::categorical("x")];
        let b = vec![FeatureValue::numeric(3.0), FeatureValue::categorical("y")];
        assert!((uniform.value(&a, &b) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        assert!(matches!(
            HeterogeneousQp::new(vec![FeatureSpec::Numeric { scale: 0.0 }], vec![1.0]),
            Err(ParameterError::InvalidScale {
                index: 0,
                scale: 0.0
            })
        ));
        assert!(matches!(
            HeterogeneousQp::new(vec![FeatureSpec::Categorical { mismatch: -1.0 }], vec![1.0]),
            Err(ParameterError::InvalidMismatch { .. })
        ));
        assert_eq!(
            HeterogeneousQp::new(vec![FeatureSpec::Numeric { scale: 1.0 }], vec![2.0]),
            Err(ParameterError::InvalidFeatureWeights)
        );
        assert_eq!(
            HeterogeneousQp::new(vec![], vec![]),
            Err(ParameterError::InvalidFeatureWeights)
        );
    }
}
