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
    /// A relaxed triangle constant must be finite and at least 1.
    InvalidRelaxedConstant { constant: f64 },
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
            ParameterError::InvalidRelaxedConstant { constant } => write!(
                f,
                "relaxed triangle constant must be finite and at least 1, got {constant}"
            ),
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

/// Errors returned by parameter learning and ensemble construction.
#[derive(Debug, Clone, PartialEq)]
pub enum LearningError {
    /// No training pairs or points were provided.
    Empty,
    /// Feature vectors in the training pairs have inconsistent dimensions.
    DimensionMismatch { expected: usize, found: usize },
    /// A desired dissimilarity target must be finite and non-negative.
    InvalidTarget { index: usize, target: f64 },
    /// A feature value was not finite.
    NonFiniteFeature { pair: usize, coordinate: usize },
    /// Power search bounds must be finite, positive, and strictly ordered.
    InvalidBounds { lower: f64, upper: f64 },
    /// Optimizer configuration was invalid.
    InvalidConfig,
    /// Fewer than two points are available to induce balls.
    InsufficientPoints { available: usize, required: usize },
}

impl fmt::Display for LearningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LearningError::Empty => write!(f, "training data must not be empty"),
            LearningError::DimensionMismatch { expected, found } => write!(
                f,
                "feature dimension mismatch: expected {expected}, got {found}"
            ),
            LearningError::InvalidTarget { index, target } => write!(
                f,
                "dissimilarity target at pair {index} must be finite and non-negative, got {target}"
            ),
            LearningError::NonFiniteFeature { pair, coordinate } => write!(
                f,
                "non-finite feature at pair {pair}, coordinate {coordinate}"
            ),
            LearningError::InvalidBounds { lower, upper } => write!(
                f,
                "power bounds must be finite, positive, and ordered, got [{lower}, {upper}]"
            ),
            LearningError::InvalidConfig => write!(f, "invalid optimizer configuration"),
            LearningError::InsufficientPoints {
                available,
                required,
            } => write!(
                f,
                "need at least {required} points to induce balls, got {available}"
            ),
        }
    }
}

impl std::error::Error for LearningError {}
