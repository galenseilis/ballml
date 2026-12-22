//! Error types for ball construction, cover induction, and weighting.

use std::fmt;

/// Errors returned by ball construction and radius induction.
#[derive(Debug, Clone, PartialEq)]
pub enum BallError {
    /// Radius must be non-negative.
    NegativeRadius { radius: f64 },
    /// An induced radius requires at least one other point.
    NoNeighbors,
    /// Point and radius counts do not match.
    LengthMismatch { points: usize, radii: usize },
}

impl fmt::Display for BallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BallError::NegativeRadius { radius } => {
                write!(f, "radius must be non-negative, got {radius}")
            }
            BallError::NoNeighbors => {
                write!(f, "cannot induce a radius without neighboring points")
            }
            BallError::LengthMismatch { points, radii } => {
                write!(
                    f,
                    "points and radii length mismatch: {points} points vs {radii} radii"
                )
            }
        }
    }
}

impl std::error::Error for BallError {}

/// Errors returned when constructing a labeled ball cover.
#[derive(Debug, Clone, PartialEq)]
pub enum LabeledCoverError {
    /// Point and target counts do not match.
    LengthMismatch { points: usize, targets: usize },
    /// Radius induction failed for the given points.
    Induction(BallError),
}

impl fmt::Display for LabeledCoverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LabeledCoverError::LengthMismatch { points, targets } => write!(
                f,
                "points and targets length mismatch: {points} points vs {targets} targets"
            ),
            LabeledCoverError::Induction(err) => write!(f, "failed to induce balls: {err}"),
        }
    }
}

impl std::error::Error for LabeledCoverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LabeledCoverError::LengthMismatch { .. } => None,
            LabeledCoverError::Induction(err) => Some(err),
        }
    }
}

impl From<BallError> for LabeledCoverError {
    fn from(err: BallError) -> Self {
        LabeledCoverError::Induction(err)
    }
}

/// Errors returned when a quasipseudometric or target parameter is invalid.
#[derive(Debug, Clone, PartialEq)]
pub enum ParameterError {
    /// The exponent of an `L^p` quasipseudometric must be finite and positive.
    InvalidPower { power: f64 },
    /// A feature scale must be finite and positive.
    InvalidScale { index: usize, scale: f64 },
    /// A categorical mismatch cost must be finite and non-negative.
    InvalidMismatch { index: usize, mismatch: f64 },
    /// Feature weights must form a convex combination matching the features.
    InvalidFeatureWeights,
    /// An observation variance must be finite and non-negative.
    InvalidVariance { index: usize, variance: f64 },
    /// A target value must be finite.
    InvalidValue { value: f64 },
}

impl fmt::Display for ParameterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParameterError::InvalidPower { power } => {
                write!(f, "power must be finite and positive, got {power}")
            }
            ParameterError::InvalidScale { index, scale } => {
                write!(
                    f,
                    "scale at feature {index} must be finite and positive, got {scale}"
                )
            }
            ParameterError::InvalidMismatch { index, mismatch } => write!(
                f,
                "mismatch cost at feature {index} must be finite and non-negative, got {mismatch}"
            ),
            ParameterError::InvalidFeatureWeights => {
                write!(f, "feature weights must be finite, non-negative, sum to 1, and match the number of features")
            }
            ParameterError::InvalidVariance { index, variance } => write!(
                f,
                "variance at index {index} must be finite and non-negative, got {variance}"
            ),
            ParameterError::InvalidValue { value } => {
                write!(f, "target value must be finite, got {value}")
            }
        }
    }
}

impl std::error::Error for ParameterError {}

/// Errors returned when candidate weights are invalid.
#[derive(Debug, Clone, PartialEq)]
pub enum WeightingError {
    /// No candidates were provided.
    NoCandidates,
    /// The weighting returned a different number of weights than candidates.
    LengthMismatch { candidates: usize, weights: usize },
    /// A weight was not finite or was negative.
    InvalidWeight { index: usize, weight: f64 },
    /// Weights did not form a convex combination (sum was not 1).
    NotNormalized { sum: f64 },
}

impl fmt::Display for WeightingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WeightingError::NoCandidates => write!(f, "no candidates to weight"),
            WeightingError::LengthMismatch {
                candidates,
                weights,
            } => write!(
                f,
                "weighting returned {weights} weights for {candidates} candidates"
            ),
            WeightingError::InvalidWeight { index, weight } => {
                write!(f, "invalid weight at index {index}: {weight}")
            }
            WeightingError::NotNormalized { sum } => {
                write!(f, "weights must sum to 1.0, got {sum}")
            }
        }
    }
}

impl std::error::Error for WeightingError {}

/// Errors returned by evaluation utilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    /// Prediction and actual slices have different lengths.
    LengthMismatch { predicted: usize, actual: usize },
    /// At least one slice is empty.
    Empty,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::LengthMismatch { predicted, actual } => write!(
                f,
                "predicted and actual length mismatch: {predicted} vs {actual}"
            ),
            EvalError::Empty => write!(f, "cannot evaluate empty predictions"),
        }
    }
}

impl std::error::Error for EvalError {}
