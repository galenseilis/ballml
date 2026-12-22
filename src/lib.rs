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
//!   Closures `Fn(&T, &T) -> f64` implement it automatically.
//! - [`Ball`]: borrowed center + radius; can test containment/intersection and
//!   report raw quasipseudometric values.
//! - [`nearest_neighbor`] / [`induce_balls`] / [`BallCover`]: induce
//!   nearest-neighbor radii over a dataset.
//! - [`Candidate`] / [`Weighting`] / [`InverseDistanceWeighting`]: select
//!   global or local candidates and assign convex-combination weights.
//! - [`WeightedMix`] / [`LabeledBallCover`]: mix target/"random variable" values
//!   for global or local approximation.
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
//! ```

use std::fmt;

/// Policy for whether boundary contact counts as inside/intersecting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Treat boundary contact as inside/intersecting (`<=`).
    Include,
    /// Treat boundary contact as outside/disjoint (`<`).
    Exclude,
}

/// Errors returned by ball construction/induction.
#[derive(Debug, Clone, PartialEq)]
pub enum BallError {
    /// Radius must be non-negative.
    NegativeRadius { radius: f64 },
    /// An induced radius requires at least one other point.
    NoNeighbors,
    /// Point and target counts do not match.
    LengthMismatch { points: usize, targets: usize },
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
            BallError::LengthMismatch { points, targets } => {
                write!(
                    f,
                    "points and targets length mismatch: {points} points vs {targets} targets"
                )
            }
        }
    }
}

impl std::error::Error for BallError {}

/// A quasipseudometric over values of type `T`.
///
/// Implementations provide a forward value `d(a, b)`. This trait is not
/// restricted to true metrics; callers define which properties they rely on.
pub trait Quasipseudometric<T: ?Sized> {
    /// Returns the forward quasipseudometric value from `a` to `b`.
    fn value(&self, a: &T, b: &T) -> f64;
}

impl<T: ?Sized, F> Quasipseudometric<T> for F
where
    F: Fn(&T, &T) -> f64,
{
    fn value(&self, a: &T, b: &T) -> f64 {
        (self)(a, b)
    }
}

/// The nearest neighbor of a center, according to a quasipseudometric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestNeighbor<'a, T> {
    /// Index of the neighbor within the candidates slice.
    pub index: usize,
    /// Reference to the neighboring point.
    pub point: &'a T,
    /// Forward quasipseudometric value from the center to this neighbor.
    pub quasipseudometric: f64,
}

/// Finds the nearest neighbor to `center` among `candidates`.
///
/// Returns the candidate with the minimum forward quasipseudometric value
/// `d(center, candidate)`. If multiple candidates tie, the first minimum is
/// returned. Returns `None` when `candidates` is empty.
pub fn nearest_neighbor<'a, T, Q>(
    center: &T,
    candidates: &'a [T],
    quasipseudometric: &Q,
) -> Option<NearestNeighbor<'a, T>>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    candidates
        .iter()
        .enumerate()
        .map(|(index, point)| NearestNeighbor {
            index,
            point,
            quasipseudometric: quasipseudometric.value(center, point),
        })
        .min_by(|a, b| a.quasipseudometric.total_cmp(&b.quasipseudometric))
}

fn induced_radii<T, Q>(points: &[T], quasipseudometric: &Q) -> Result<Vec<f64>, BallError>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    if points.len() < 2 {
        return Err(BallError::NoNeighbors);
    }
    points
        .iter()
        .enumerate()
        .map(|(i, center)| {
            points
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, other)| quasipseudometric.value(center, other))
                .min_by(f64::total_cmp)
                .ok_or(BallError::NoNeighbors)
        })
        .collect()
}

/// Induces a ball for each point in `points`.
///
/// For each point, the radius is the minimum forward quasipseudometric value to
/// any other point (`j != i`). Returns [`BallError::NoNeighbors`] if fewer than
/// two points are provided.
pub fn induce_balls<'a, T, Q>(
    points: &'a [T],
    quasipseudometric: &Q,
) -> Result<Vec<Ball<'a, T>>, BallError>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    let radii = induced_radii(points, quasipseudometric)?;
    Ok(points
        .iter()
        .zip(radii)
        .map(|(center, radius)| Ball { center, radius })
        .collect())
}

/// A ball with a borrowed center and an induced (or explicit) radius.
///
/// The radius represents the generalized extent induced by a quasipseudometric
/// (typically the forward quasipseudometric value to the nearest neighboring
/// point). Operations that compare points/balls take the shared
/// quasipseudometric as an argument.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ball<'a, T> {
    center: &'a T,
    radius: f64,
}

impl<'a, T> Ball<'a, T> {
    /// Creates a ball with an explicit radius.
    ///
    /// Returns [`BallError::NegativeRadius`] if `radius < 0.0`.
    pub fn new(center: &'a T, radius: f64) -> Result<Self, BallError> {
        if radius < 0.0 {
            return Err(BallError::NegativeRadius { radius });
        }
        Ok(Self { center, radius })
    }

    /// Induces a ball radius from neighboring points.
    ///
    /// The induced radius is the minimum forward quasipseudometric value from
    /// `center` to any point in `neighbors`:
    ///
    /// `r(x) = min_{y in neighbors} d(x, y)`.
    ///
    /// The caller is responsible for excluding `center` from `neighbors` when
    /// appropriate. Returns [`BallError::NoNeighbors`] when `neighbors` is
    /// empty.
    pub fn induced<Q>(
        center: &'a T,
        neighbors: &[T],
        quasipseudometric: &Q,
    ) -> Result<Self, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let nearest =
            nearest_neighbor(center, neighbors, quasipseudometric).ok_or(BallError::NoNeighbors)?;
        Ok(Self {
            center,
            radius: nearest.quasipseudometric,
        })
    }

    /// Returns the borrowed center.
    pub fn center(&self) -> &'a T {
        self.center
    }

    /// Returns the radius.
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Returns the forward quasipseudometric value from this center to `point`.
    pub fn quasipseudometric_to<Q>(&self, point: &T, quasipseudometric: &Q) -> f64
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        quasipseudometric.value(self.center, point)
    }

    /// Separation from the ball to a point.
    ///
    /// Returns `0.0` when the point is inside or on the boundary. Values are
    /// clamped to `0.0` to guard against small negative results from
    /// numerically unstable quasipseudometric implementations.
    pub fn separation_to_point<Q>(&self, point: &T, quasipseudometric: &Q) -> f64
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        (self.quasipseudometric_to(point, quasipseudometric) - self.radius).max(0.0)
    }

    /// Returns whether `point` is contained in this ball under `boundary`.
    pub fn contains<Q>(&self, point: &T, quasipseudometric: &Q, boundary: Boundary) -> bool
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let value = quasipseudometric.value(self.center, point);
        match boundary {
            Boundary::Include => value <= self.radius,
            Boundary::Exclude => value < self.radius,
        }
    }

    /// Returns whether this ball intersects another ball.
    ///
    /// Uses the forward quasipseudometric value from `self.center` to
    /// `other.center`. For asymmetric quasipseudometrics this is directional.
    pub fn intersects<Q>(
        &self,
        other: &Ball<'_, T>,
        quasipseudometric: &Q,
        boundary: Boundary,
    ) -> bool
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let center_value = quasipseudometric.value(self.center, other.center);
        let sum_of_radii = self.radius + other.radius;
        match boundary {
            Boundary::Include => center_value <= sum_of_radii,
            Boundary::Exclude => center_value < sum_of_radii,
        }
    }
}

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

/// Errors returned when candidate weights are invalid.
#[derive(Debug, Clone, PartialEq)]
pub enum WeightingError {
    /// No candidates were provided.
    NoCandidates,
    /// A weight was not finite or was negative.
    InvalidWeight { index: usize, weight: f64 },
    /// Weights did not form a convex combination (sum was not 1).
    NotNormalized { sum: f64 },
}

impl fmt::Display for WeightingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WeightingError::NoCandidates => write!(f, "no candidates to weight"),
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
pub fn local_candidates<'a, T, Q>(
    query: &T,
    balls: &'a [Ball<'a, T>],
    quasipseudometric: &Q,
    boundary: Boundary,
) -> Vec<Candidate<'a, T>>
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

/// Assigns weights to candidates using `weighting` and validates convexity.
///
/// Returns an error if weights are missing, invalid, or do not sum to 1.0.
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
        return Err(WeightingError::NotNormalized { sum: f64::NAN });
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

/// A dataset of points with induced ball radii.
///
/// Stores points and their induced radii. Balls borrow points from this
/// structure, avoiding self-referential storage.
#[derive(Debug, Clone, PartialEq)]
pub struct BallCover<T> {
    points: Vec<T>,
    radii: Vec<f64>,
}

impl<T> BallCover<T> {
    /// Builds a ball cover by inducing a radius for every point.
    ///
    /// Returns [`BallError::NoNeighbors`] when fewer than two points are
    /// provided.
    pub fn induce<Q>(points: Vec<T>, quasipseudometric: &Q) -> Result<Self, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let radii = induced_radii(&points, quasipseudometric)?;
        Ok(Self { points, radii })
    }

    /// Returns the points.
    pub fn points(&self) -> &[T] {
        &self.points
    }

    /// Returns the induced radii.
    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    /// Returns the number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns whether the cover has no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Returns the induced ball for `index`.
    pub fn ball(&self, index: usize) -> Option<Ball<'_, T>> {
        let center = self.points.get(index)?;
        let radius = *self.radii.get(index)?;
        Some(Ball { center, radius })
    }

    /// Returns an iterator over induced balls.
    pub fn balls(&self) -> impl Iterator<Item = Ball<'_, T>> + '_ {
        self.points
            .iter()
            .zip(self.radii.iter().copied())
            .map(|(center, radius)| Ball { center, radius })
    }

    /// Returns global candidates for a query.
    pub fn global_candidates<Q>(&self, query: &T, quasipseudometric: &Q) -> Vec<Candidate<'_, T>>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        global_candidates(query, &self.points, quasipseudometric)
    }

    /// Returns local candidates for a query (points whose induced balls contain it).
    pub fn local_candidates<Q>(
        &self,
        query: &T,
        quasipseudometric: &Q,
        boundary: Boundary,
    ) -> Vec<Candidate<'_, T>>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        self.points
            .iter()
            .zip(self.radii.iter().copied())
            .enumerate()
            .filter_map(|(index, (point, radius))| {
                let ball = Ball {
                    center: point,
                    radius,
                };
                if ball.contains(query, quasipseudometric, boundary) {
                    Some(Candidate {
                        index,
                        point,
                        quasipseudometric: quasipseudometric.value(query, point),
                    })
                } else {
                    None
                }
            })
            .collect()
    }
}

/// Types that can be mixed by weights (e.g. random variables / targets).
pub trait WeightedMix: Sized {
    /// Mixes items `(weight, value)` into a single value.
    ///
    /// Returns `None` when mixing is not possible (for example, no items).
    fn weighted_mix(items: &[(f64, &Self)]) -> Option<Self>;
}

impl WeightedMix for f64 {
    fn weighted_mix(items: &[(f64, &Self)]) -> Option<Self> {
        if items.is_empty() {
            return None;
        }
        let total_weight: f64 = items.iter().map(|(w, _)| *w).sum();
        if total_weight == 0.0 {
            return None;
        }
        Some(items.iter().map(|(w, v)| *w * **v).sum::<f64>() / total_weight)
    }
}

impl WeightedMix for Vec<f64> {
    fn weighted_mix(items: &[(f64, &Self)]) -> Option<Self> {
        let (_, first) = items.first()?;
        let len = first.len();
        if items.iter().any(|(_, v)| v.len() != len) {
            return None;
        }
        let total_weight: f64 = items.iter().map(|(w, _)| *w).sum();
        if total_weight == 0.0 {
            return None;
        }
        let mut out = vec![0.0_f64; len];
        for (w, v) in items {
            for (o, x) in out.iter_mut().zip(v.iter()) {
                *o += *w * *x;
            }
        }
        for o in &mut out {
            *o /= total_weight;
        }
        Some(out)
    }
}

/// A ball cover with targets for supervised prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct LabeledBallCover<T, Y> {
    cover: BallCover<T>,
    targets: Vec<Y>,
}

impl<T, Y> LabeledBallCover<T, Y> {
    /// Builds a labeled ball cover.
    ///
    /// Returns [`BallError::LengthMismatch`] when point/target counts differ,
    /// or [`BallError::NoNeighbors`] when induction fails.
    pub fn induce<Q>(
        points: Vec<T>,
        targets: Vec<Y>,
        quasipseudometric: &Q,
    ) -> Result<Self, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        if points.len() != targets.len() {
            return Err(BallError::LengthMismatch {
                points: points.len(),
                targets: targets.len(),
            });
        }
        let cover = BallCover::induce(points, quasipseudometric)?;
        Ok(Self { cover, targets })
    }

    /// Returns the underlying unlabeled ball cover.
    pub fn cover(&self) -> &BallCover<T> {
        &self.cover
    }

    /// Returns the targets aligned with cover points by index.
    pub fn targets(&self) -> &[Y] {
        &self.targets
    }

    /// Predicts using all points (global approximation).
    ///
    /// Returns `Ok(None)` when there are no candidates or when the target type
    /// cannot mix the weighted values. Returns an error when weighting is invalid.
    pub fn predict_global<Q, W>(
        &self,
        query: &T,
        quasipseudometric: &Q,
        weighting: &W,
    ) -> Result<Option<Y>, WeightingError>
    where
        Q: Quasipseudometric<T> + ?Sized,
        W: Weighting<T> + ?Sized,
        Y: WeightedMix,
    {
        let candidates = self.cover.global_candidates(query, quasipseudometric);
        self.predict_from_candidates(query, candidates, weighting)
    }

    /// Predicts using points whose induced balls contain `query` (local approximation).
    ///
    /// Returns `Ok(None)` when no induced ball contains the query or when mixing
    /// fails. Returns an error when weighting is invalid.
    pub fn predict_local<Q, W>(
        &self,
        query: &T,
        quasipseudometric: &Q,
        weighting: &W,
        boundary: Boundary,
    ) -> Result<Option<Y>, WeightingError>
    where
        Q: Quasipseudometric<T> + ?Sized,
        W: Weighting<T> + ?Sized,
        Y: WeightedMix,
    {
        let candidates = self
            .cover
            .local_candidates(query, quasipseudometric, boundary);
        self.predict_from_candidates(query, candidates, weighting)
    }

    fn predict_from_candidates<W>(
        &self,
        query: &T,
        candidates: Vec<Candidate<'_, T>>,
        weighting: &W,
    ) -> Result<Option<Y>, WeightingError>
    where
        W: Weighting<T> + ?Sized,
        Y: WeightedMix,
    {
        if candidates.is_empty() {
            return Ok(None);
        }
        let weighted = weight_candidates(query, candidates, weighting)?;
        let items: Vec<(f64, &Y)> = weighted
            .into_iter()
            .map(|wc| (wc.weight, &self.targets[wc.candidate.index]))
            .collect();
        Ok(Y::weighted_mix(&items))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn rejects_negative_radius() {
        let center = 0_i64;
        let err = Ball::new(&center, -1.0).unwrap_err();
        assert_eq!(err, BallError::NegativeRadius { radius: -1.0 });
    }

    #[test]
    fn nearest_neighbor_returns_index_point_and_value() {
        let center = 0_i64;
        let points = [7_i64, 10_i64, 3_i64];
        let nn = nearest_neighbor(&center, &points, &abs_qp).unwrap();
        assert_eq!(nn.index, 2);
        assert_eq!(nn.point, &3_i64);
        assert_eq!(nn.quasipseudometric, 3.0);
    }

    #[test]
    fn induced_radius_uses_nearest_neighbor_forward_value() {
        let points = [0_i64, 7_i64, 10_i64];
        let b0 = Ball::induced(&points[0], &points[1..], &abs_qp).unwrap();
        let b1 = Ball::induced(&points[1], &[points[0], points[2]], &abs_qp).unwrap();
        let b2 = Ball::induced(&points[2], &points[..2], &abs_qp).unwrap();

        assert_eq!(b0.radius(), 7.0);
        assert_eq!(b1.radius(), 3.0);
        assert_eq!(b2.radius(), 3.0);
    }

    #[test]
    fn induced_radius_requires_neighbors() {
        let center = 0_i64;
        let err = Ball::induced(&center, &[] as &[i64], &abs_qp).unwrap_err();
        assert_eq!(err, BallError::NoNeighbors);
    }

    #[test]
    fn contains_respects_boundary_policy() {
        let center = 0_i64;
        let b = Ball::new(&center, 5.0).unwrap();
        assert!(b.contains(&2_i64, &abs_qp, Boundary::Include));
        assert!(b.contains(&2_i64, &abs_qp, Boundary::Exclude));
        assert!(b.contains(&5_i64, &abs_qp, Boundary::Include));
        assert!(!b.contains(&5_i64, &abs_qp, Boundary::Exclude));
        assert!(!b.contains(&7_i64, &abs_qp, Boundary::Include));
    }

    #[test]
    fn quasipseudometric_value_is_preserved() {
        let center = 0_i64;
        let b = Ball::new(&center, 5.0).unwrap();
        assert_eq!(b.quasipseudometric_to(&2_i64, &abs_qp), 2.0);
        assert_eq!(b.quasipseudometric_to(&7_i64, &abs_qp), 7.0);
        assert_eq!(b.quasipseudometric_to(&-3_i64, &abs_qp), 3.0);
    }

    #[test]
    fn separation_to_point_clamps_to_zero() {
        let center = 0_i64;
        let b = Ball::new(&center, 5.0).unwrap();
        assert_eq!(b.separation_to_point(&2_i64, &abs_qp), 0.0);
        assert_eq!(b.separation_to_point(&5_i64, &abs_qp), 0.0);
        assert_eq!(b.separation_to_point(&7_i64, &abs_qp), 2.0);

        // Numerically unstable quasipseudometric returning a small negative.
        let noisy = |_a: &i64, _b: &i64| -1e-12_f64;
        assert_eq!(b.separation_to_point(&1_i64, &noisy), 0.0);
    }

    #[test]
    fn intersects_respects_boundary_policy() {
        let p0 = 0_i64;
        let p1 = 7_i64;
        let p2 = 10_i64;
        let b0 = Ball::new(&p0, 7.0).unwrap();
        let b1 = Ball::new(&p1, 3.0).unwrap();
        let b2 = Ball::new(&p2, 3.0).unwrap();

        // d(0,7)=7, sum=10 => intersects
        assert!(b0.intersects(&b1, &abs_qp, Boundary::Exclude));
        // d(7,10)=3, sum=6 => intersects
        assert!(b1.intersects(&b2, &abs_qp, Boundary::Exclude));
        // d(0,10)=10, sum=10 => touches boundary
        assert!(!b0.intersects(&b2, &abs_qp, Boundary::Exclude));
        assert!(b0.intersects(&b2, &abs_qp, Boundary::Include));
    }

    #[test]
    fn induce_balls_for_all_points() {
        let points = [0_i64, 7_i64, 10_i64];
        let balls = induce_balls(&points, &abs_qp).unwrap();
        assert_eq!(balls.len(), 3);
        assert_eq!(balls[0].center(), &0_i64);
        assert_eq!(balls[0].radius(), 7.0);
        assert_eq!(balls[1].center(), &7_i64);
        assert_eq!(balls[1].radius(), 3.0);
        assert_eq!(balls[2].center(), &10_i64);
        assert_eq!(balls[2].radius(), 3.0);
    }

    #[test]
    fn asymmetry_is_preserved() {
        // directed quasipseudometric: d(a,b) = max(b-a, 0)
        let forward = |a: &i64, b: &i64| (*b - *a).max(0) as f64;
        let p0 = 0_i64;
        let p2 = 2_i64;
        let a = Ball::new(&p0, 1.0).unwrap();
        let b = Ball::new(&p2, 1.0).unwrap();

        // forward a->b: 2, sum 2 => boundary
        assert_eq!(a.quasipseudometric_to(&p2, &forward), 2.0);
        assert!(a.intersects(&b, &forward, Boundary::Include));
        assert!(!a.intersects(&b, &forward, Boundary::Exclude));

        // forward b->a: 0, sum 2 => inside/intersecting
        assert_eq!(b.quasipseudometric_to(&p0, &forward), 0.0);
        assert!(b.intersects(&a, &forward, Boundary::Exclude));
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
    fn ball_cover_induces_and_queries() {
        let cover = BallCover::induce(vec![0_i64, 7_i64, 10_i64], &abs_qp).unwrap();
        assert_eq!(cover.len(), 3);
        assert_eq!(cover.radii(), &[7.0, 3.0, 3.0]);

        let b1 = cover.ball(1).unwrap();
        assert_eq!(b1.center(), &7_i64);
        assert_eq!(b1.radius(), 3.0);

        let local = cover.local_candidates(&6_i64, &abs_qp, Boundary::Exclude);
        let mut indices: Vec<usize> = local.iter().map(|c| c.index).collect();
        indices.sort();
        assert_eq!(indices, vec![0, 1]);

        let global = cover.global_candidates(&6_i64, &abs_qp);
        assert_eq!(global.len(), 3);
    }

    #[test]
    fn labeled_ball_cover_predicts_global_and_local() {
        let points = vec![0_i64, 10_i64];
        let targets = vec![0.0_f64, 10.0_f64];
        let model = LabeledBallCover::induce(points, targets, &abs_qp).unwrap();

        let global = model
            .predict_global(&2_i64, &abs_qp, &InverseDistanceWeighting::default())
            .unwrap()
            .unwrap();
        // inverse-distance weights: (1/2)/(1/2+1/8)=0.8, (1/8)/(...)=0.2 => prediction 2.0
        assert!((global - 2.0).abs() < 1e-12);

        // local uses induced balls: both points have radius 10, so both contain query 2
        let local = model
            .predict_local(
                &2_i64,
                &abs_qp,
                &InverseDistanceWeighting::default(),
                Boundary::Exclude,
            )
            .unwrap()
            .unwrap();
        assert!((local - 2.0).abs() < 1e-12);
    }

    #[test]
    fn local_prediction_can_differ_from_global() {
        // radii: 0->7, 7->3, 10->3
        let points = vec![0_i64, 7_i64, 10_i64];
        let targets = vec![0.0_f64, 7.0_f64, 100.0_f64];
        let model = LabeledBallCover::induce(points, targets, &abs_qp).unwrap();

        // query 6: inside balls around 0 (d=6<7) and 7 (d=1<3), outside ball around 10 (d=4<3)
        let local = model
            .predict_local(
                &6_i64,
                &abs_qp,
                &InverseDistanceWeighting::default(),
                Boundary::Exclude,
            )
            .unwrap()
            .unwrap();
        let global = model
            .predict_global(&6_i64, &abs_qp, &InverseDistanceWeighting::default())
            .unwrap()
            .unwrap();

        assert!(local < global); // global is pulled toward outlier target 100
        assert!(local > 0.0 && local < 7.0);
    }
}
