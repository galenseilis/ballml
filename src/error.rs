//! Error types for ball construction, cover induction, and weighting.

use std::fmt;

/// Errors returned by ball construction and radius induction.
#[derive(Debug, Clone, PartialEq)]
pub enum BallError {
    /// Radius must be non-negative.
    NegativeRadius { radius: f64 },
    /// An induced radius requires at least one other point.
    NoNeighbors,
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

/// Errors returned when a quasipseudometric parameter is invalid.
#[derive(Debug, Clone, PartialEq)]
pub enum ParameterError {
    /// The exponent of an `L^p` quasipseudometric must be finite and positive.
    InvalidPower { power: f64 },
}

impl fmt::Display for ParameterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParameterError::InvalidPower { power } => {
                write!(f, "power must be finite and positive, got {power}")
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
