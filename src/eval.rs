//! Evaluation utilities for regression and classification predictions.

use crate::error::EvalError;

/// Common regression error metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegressionMetrics {
    /// Mean squared error.
    pub mse: f64,
    /// Mean absolute error.
    pub mae: f64,
    /// Root mean squared error.
    pub rmse: f64,
}

/// Computes regression metrics from predicted and actual scalar values.
///
/// Returns [`EvalError::LengthMismatch`] if lengths differ or
/// [`EvalError::Empty`] if both are empty.
pub fn regression_metrics(
    predicted: &[f64],
    actual: &[f64],
) -> Result<RegressionMetrics, EvalError> {
    if predicted.len() != actual.len() {
        return Err(EvalError::LengthMismatch {
            predicted: predicted.len(),
            actual: actual.len(),
        });
    }
    if predicted.is_empty() {
        return Err(EvalError::Empty);
    }
    let n = predicted.len() as f64;
    let mut se = 0.0;
    let mut ae = 0.0;
    for (&p, &a) in predicted.iter().zip(actual) {
        let diff = p - a;
        se += diff * diff;
        ae += diff.abs();
    }
    let mse = se / n;
    Ok(RegressionMetrics {
        mse,
        mae: ae / n,
        rmse: mse.sqrt(),
    })
}

/// Fraction of predictions equal to the corresponding actual values.
///
/// Returns [`EvalError::LengthMismatch`] if lengths differ or
/// [`EvalError::Empty`] if both are empty.
pub fn classification_accuracy<C>(predicted: &[C], actual: &[C]) -> Result<f64, EvalError>
where
    C: PartialEq,
{
    if predicted.len() != actual.len() {
        return Err(EvalError::LengthMismatch {
            predicted: predicted.len(),
            actual: actual.len(),
        });
    }
    if predicted.is_empty() {
        return Err(EvalError::Empty);
    }
    let correct = predicted.iter().zip(actual).filter(|(p, a)| p == a).count();
    Ok(correct as f64 / predicted.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_metrics_are_computed() {
        let metrics = regression_metrics(&[1.0, 2.0, 3.0], &[1.0, 4.0, 3.0]).unwrap();
        assert!((metrics.mse - 4.0 / 3.0).abs() < 1e-12);
        assert!((metrics.mae - 2.0 / 3.0).abs() < 1e-12);
        assert!((metrics.rmse - (4.0 / 3.0_f64).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn classification_accuracy_is_computed() {
        assert_eq!(
            classification_accuracy(&["a", "b", "a"], &["a", "a", "a"]),
            Ok(2.0 / 3.0)
        );
    }

    #[test]
    fn evaluation_validates_inputs() {
        assert_eq!(
            regression_metrics(&[1.0], &[1.0, 2.0]),
            Err(EvalError::LengthMismatch {
                predicted: 1,
                actual: 2
            })
        );
        assert_eq!(regression_metrics(&[], &[]), Err(EvalError::Empty));
        assert_eq!(
            classification_accuracy::<i64>(&[], &[]),
            Err(EvalError::Empty)
        );
    }
}
