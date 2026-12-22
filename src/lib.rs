//! `ballml`: ball-induced regions over a shared quasipseudometric.
//!
//! This crate is an early Rust-first prototype for instance-based learning over
//! points equipped with a quasipseudometric (a distance-like function that is
//! not assumed to satisfy all metric axioms).
//!
//! # Core idea
//!
//! Given a dataset of points and a shared quasipseudometric `d(a, b) -> f64`,
//! each point can induce a ball whose radius is determined by its nearest
//! neighbor under the forward quasipseudometric:
//!
//! `r(x_i) = min_{j != i} d(x_i, x_j)`
//!
//! The induced ball is a local region around a borrowed center point. Boundary
//! handling is explicit via [`Boundary`] (`Include` for closed, `Exclude` for
//! open).
//!
//! # Main pieces
//!
//! - [`Quasipseudometric`]: shared forward quasipseudometric (`value(a, b)`).
//!   Closures `Fn(&T, &T) -> f64` implement it automatically. Built-in
//!   implementations include [`EuclideanQp`], [`ManhattanQp`], [`LpQp`],
//!   [`DiscreteQp`], and [`HammingQp`].
//! - [`Ball`]: borrowed center + radius; can test containment/intersection and
//!   report raw quasipseudometric values. [`Direction`] and
//!   [`IntersectionRule`] make asymmetric behavior explicit.
//! - [`nearest_neighbor`] / [`induce_balls`] / [`BallCover`]: induce
//!   nearest-neighbor radii over a dataset, optionally via a [`RadiusIndex`]
//!   such as [`DistanceMatrix`] to cache pairwise evaluations, [`PivotIndex`]
//!   to prune under an asserted relaxed triangle bound, or
//!   `parallel_induced_radii` (with the `parallel` feature) for scoped-thread
//!   induction.
//! - [`streaming_radius`] / [`streaming_radii_chunked`]: lazy, out-of-core
//!   radius computation against a fixed or chunked reference set.
//! - [`Candidate`] / [`Weighting`] / [`InverseDistanceWeighting`]: select
//!   global or local candidates and assign convex-combination weights.
//! - [`WeightedMix`] / [`LabeledBallCover`]: mix target/"random variable" values
//!   for global or local approximation.
//! - [`BallCoverRegressor`] / [`BallCoverClassifier`] / [`PredictionMode`]:
//!   high-level prediction APIs with local or global modes.
//! - [`NoisyTarget`] / [`VarianceWeighting`]: observation-error propagation and
//!   reliability-aware convex weighting.
//! - [`HeterogeneousQp`]: convex feature weighting over numeric, categorical,
//!   and text fields.
//! - [`qp_diagnostics`] / [`cover_diagnostics`]: empirical checks of
//!   quasipseudometric properties, neighbor graphs, and ball overlap.
//! - [`DissimilarityPair`] / [`WeightedL1Qp`] / [`learn_lp_power`]: learn convex
//!   feature weights and Lp exponents from labeled dissimilarity pairs.
//! - [`data`] / [`eval`]: deterministic synthetic datasets, evaluation metrics,
//!   and evaluation metrics.
//! - Errors: [`BallError`], [`LabeledCoverError`], [`WeightingError`],
//!   [`ParameterError`], [`EvalError`], and [`LearningError`] separate
//!   construction, induction, weighting, parameter, evaluation, and learning
//!   concerns.
//!
//! # Quick example
//!
//! ```rust
//! use ballml::{BallCover, Boundary, InverseDistanceWeighting, LabeledBallCover};
//!
//! fn abs_qp(a: &f64, b: &f64) -> f64 {
//!     (a - b).abs()
//! }
//!
//! let points = vec![0.0, 1.0, 2.0, 10.0];
//! let targets = vec![0.0, 1.0, 2.0, 100.0];
//! let model = LabeledBallCover::induce(points, targets, &abs_qp).unwrap();
//!
//! // Global approximation uses all points.
//! let global = model
//!     .predict_global(&1.5, &abs_qp, &InverseDistanceWeighting::default())
//!     .unwrap()
//!     .unwrap();
//!
//! // Local approximation uses points whose induced balls contain the query.
//! let local = model
//!     .predict_local(&1.5, &abs_qp, &InverseDistanceWeighting::default(), Boundary::Exclude)
//!     .unwrap()
//!     .unwrap();
//!
//! assert!(local < global); // local is less influenced by the distant outlier
//!
//! // You can also inspect induced radii directly.
//! let cover = BallCover::induce(vec![0.0, 1.0, 2.0, 10.0], &abs_qp).unwrap();
//! assert_eq!(cover.radii(), &[1.0, 1.0, 1.0, 8.0]);
//! ```
//!
//! # Notes
//!
//! - Quasipseudometric values are treated as forward values `d(a, b)`;
//!   asymmetry is preserved.
//! - `separation_to_point` clamps to `0.0` for numerical stability, but raw
//!   quasipseudometric values are returned by [`Ball::quasipseudometric_to`].
//! - [`Weighting`] implementations must return convex-combination weights
//!   (non-negative, finite, summing to 1); invalid weights raise
//!   [`WeightingError`].
//!
//! # Examples
//!
//! The repository includes runnable examples that also write non-versioned SVG
//! plots to `examples/output/`:
//!
//! ```bash
//! cargo run --example local_vs_global
//! cargo run --example induced_balls_2d
//! cargo run --example regression_and_classification
//! cargo run --example noisy_and_heterogeneous
//! cargo run --example learning_and_ensembles
//! cargo run --example indexing_and_streaming
//! ```

pub mod ball;
pub mod cover;
pub mod data;
pub mod diagnostics;
pub mod direction;
pub mod ensemble;
pub mod error;
pub mod eval;
pub mod heterogeneous;
pub mod index;
pub mod learn;
pub mod model;
pub mod noisy;
#[cfg(feature = "parallel")]
mod parallel;
pub mod pivot;
pub mod predict;
pub mod quasipseudometric;
pub mod streaming;
pub mod weight;

pub use ball::{
    induce_balls, induced_radii, nearest_neighbor, nearest_neighbor_with, Ball, Boundary,
    NearestNeighbor,
};
pub use cover::BallCover;
pub use data::SeededRng;
pub use diagnostics::{cover_diagnostics, qp_diagnostics, CoverDiagnostics, QpDiagnostics};
pub use direction::{Direction, IntersectionRule};
pub use ensemble::{BallCoverEnsemble, EnsembleConfig, Sampling};
pub use error::{
    BallError, EvalError, LabeledCoverError, LearningError, ParameterError, WeightingError,
};
pub use eval::{classification_accuracy, regression_metrics, RegressionMetrics};
pub use heterogeneous::{FeatureSpec, FeatureValue, HeterogeneousQp};
pub use index::{BruteForceIndex, DistanceMatrix, RadiusIndex};
pub use learn::{
    learn_feature_weights, learn_lp_power, DissimilarityPair, FeatureWeightConfig, WeightedL1Qp,
};
pub use model::{BallCoverClassifier, BallCoverRegressor, ClassPrediction, PredictionMode};
pub use noisy::{NoisyTarget, VarianceWeighting};
pub use pivot::PivotIndex;
pub use predict::{LabeledBallCover, WeightedMix};
pub use quasipseudometric::{
    DiscreteQp, EuclideanQp, HammingQp, LpQp, ManhattanQp, Quasipseudometric,
};
pub use streaming::{
    streaming_radii, streaming_radii_chunked, streaming_radii_chunked_indexed, streaming_radius,
};
pub use weight::{
    global_candidates, global_candidates_batch, local_candidates, local_candidates_batch,
    weight_candidates, Candidate, InverseDistanceWeighting, WeightedCandidate, Weighting,
};
#[cfg(feature = "parallel")]
pub use weight::{global_candidates_batch_parallel, local_candidates_batch_parallel};
