//! High-level regressor and classifier APIs built on ball covers.
//!
//! Both models bundle a [`LabeledBallCover`], a [`Weighting`] strategy, and a
//! [`PredictionMode`]. The underlying quasipseudometric is passed at fit and
//! predict time, so a single model can be used with whichever shared
//! quasipseudometric defines its space.

use crate::ball::Boundary;
use crate::cover::BallCover;
use crate::error::{LabeledCoverError, WeightingError};
use crate::predict::{LabeledBallCover, WeightedMix};
use crate::quasipseudometric::Quasipseudometric;
use crate::weight::{weight_candidates, Weighting};
use std::fmt;
use std::sync::Arc;

/// Selects which points contribute to a prediction.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum PredictionMode {
    /// Use every point in the cover (global approximation).
    #[default]
    Global,
    /// Use points whose induced balls contain the query (local approximation).
    Local(Boundary),
}

impl PredictionMode {
    /// Returns the boundary policy for local modes, or `None` for global mode.
    pub fn boundary(self) -> Option<Boundary> {
        match self {
            PredictionMode::Global => None,
            PredictionMode::Local(boundary) => Some(boundary),
        }
    }
}

/// Regression over a labeled ball cover using convex-combination weights.
///
/// Targets are mixed with [`WeightedMix`], which is implemented for `f64` and
/// `Vec<f64>` (and can be extended to other target types).
pub struct BallCoverRegressor<T, Y> {
    inner: LabeledBallCover<T, Y>,
    weighting: Arc<dyn Weighting<T> + Send + Sync>,
    mode: PredictionMode,
}

impl<T: fmt::Debug, Y: fmt::Debug> fmt::Debug for BallCoverRegressor<T, Y> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BallCoverRegressor")
            .field("inner", &self.inner)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl<T, Y> BallCoverRegressor<T, Y> {
    /// Builds a regressor by inducing a ball cover from `points` and `targets`.
    pub fn new<Q, W>(
        points: Vec<T>,
        targets: Vec<Y>,
        quasipseudometric: &Q,
        weighting: W,
        mode: PredictionMode,
    ) -> Result<Self, LabeledCoverError>
    where
        Q: Quasipseudometric<T> + ?Sized,
        W: Weighting<T> + Send + Sync + 'static,
    {
        let inner = LabeledBallCover::induce(points, targets, quasipseudometric)?;
        Ok(Self::from_labeled(inner, weighting, mode))
    }

    /// Builds a regressor from an existing labeled ball cover.
    pub fn from_labeled<W>(
        inner: LabeledBallCover<T, Y>,
        weighting: W,
        mode: PredictionMode,
    ) -> Self
    where
        W: Weighting<T> + Send + Sync + 'static,
    {
        Self {
            inner,
            weighting: Arc::new(weighting),
            mode,
        }
    }

    /// Builds a regressor from stored cover and target parts (for example,
    /// loaded from a serialized model).
    pub fn from_parts<W>(
        cover: BallCover<T>,
        targets: Vec<Y>,
        weighting: W,
        mode: PredictionMode,
    ) -> Result<Self, LabeledCoverError>
    where
        W: Weighting<T> + Send + Sync + 'static,
    {
        let inner = LabeledBallCover::from_parts(cover, targets)?;
        Ok(Self::from_labeled(inner, weighting, mode))
    }

    /// Fits the same weighting strategy and prediction mode to a new dataset,
    /// reusing the shared weighting strategy without requiring it to be cloned.
    pub fn refit<Q>(
        &self,
        points: Vec<T>,
        targets: Vec<Y>,
        quasipseudometric: &Q,
    ) -> Result<Self, LabeledCoverError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let inner = LabeledBallCover::induce(points, targets, quasipseudometric)?;
        Ok(Self {
            inner,
            weighting: Arc::clone(&self.weighting),
            mode: self.mode,
        })
    }

    /// Returns the underlying labeled cover.
    pub fn labeled_cover(&self) -> &LabeledBallCover<T, Y> {
        &self.inner
    }

    /// Returns the underlying ball cover.
    pub fn cover(&self) -> &BallCover<T> {
        self.inner.cover()
    }

    /// Returns the training targets.
    pub fn targets(&self) -> &[Y] {
        self.inner.targets()
    }

    /// Returns the configured prediction mode.
    pub fn mode(&self) -> PredictionMode {
        self.mode
    }

    /// Returns the configured weighting strategy.
    pub fn weighting(&self) -> &dyn Weighting<T> {
        self.weighting.as_ref()
    }

    /// Predicts a mixed target value for `query`.
    ///
    /// Returns `Ok(None)` when no candidates are selected or mixing fails, and
    /// `Err` when weights are invalid.
    pub fn predict<Q>(&self, query: &T, quasipseudometric: &Q) -> Result<Option<Y>, WeightingError>
    where
        Q: Quasipseudometric<T> + ?Sized,
        Y: WeightedMix,
    {
        match self.mode {
            PredictionMode::Global => {
                self.inner
                    .predict_global(query, quasipseudometric, self.weighting.as_ref())
            }
            PredictionMode::Local(boundary) => self.inner.predict_local(
                query,
                quasipseudometric,
                self.weighting.as_ref(),
                boundary,
            ),
        }
    }

    /// Predicts mixed target values for a batch of queries in input order.
    pub fn predict_batch<Q>(
        &self,
        queries: &[T],
        quasipseudometric: &Q,
    ) -> Result<Vec<Option<Y>>, WeightingError>
    where
        Q: Quasipseudometric<T> + ?Sized,
        Y: WeightedMix,
    {
        queries
            .iter()
            .map(|query| self.predict(query, quasipseudometric))
            .collect()
    }

    /// Parallel batch version of [`predict_batch`](Self::predict_batch)
    /// (requires the `parallel` feature).
    #[cfg(feature = "parallel")]
    pub fn predict_batch_parallel<Q>(
        &self,
        queries: &[T],
        quasipseudometric: &Q,
    ) -> Result<Vec<Option<Y>>, WeightingError>
    where
        T: Sync,
        Y: WeightedMix + Send + Sync,
        Q: Quasipseudometric<T> + Sync + ?Sized,
    {
        crate::parallel::map(queries, |query| self.predict(query, quasipseudometric))
            .into_iter()
            .collect()
    }
}

/// A predicted class label together with its convex-combination class weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassPrediction<L> {
    /// The highest-weight class; ties keep the first-appearing candidate's class.
    pub label: L,
    /// `(class, probability)` pairs sorted by descending probability, with ties
    /// broken by first appearance among candidates. Probabilities sum to 1.
    pub probabilities: Vec<(L, f64)>,
}

/// Classification over a labeled ball cover using convex-combination weights.
///
/// Class probabilities are the sums of candidate weights per class, so they
/// already form a convex combination (no post-normalization).
pub struct BallCoverClassifier<T, L> {
    inner: LabeledBallCover<T, L>,
    weighting: Arc<dyn Weighting<T> + Send + Sync>,
    mode: PredictionMode,
}

impl<T: fmt::Debug, L: fmt::Debug> fmt::Debug for BallCoverClassifier<T, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BallCoverClassifier")
            .field("inner", &self.inner)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl<T, L> BallCoverClassifier<T, L>
where
    L: Clone + Eq,
{
    /// Builds a classifier by inducing a ball cover from `points` and `labels`.
    pub fn new<Q, W>(
        points: Vec<T>,
        labels: Vec<L>,
        quasipseudometric: &Q,
        weighting: W,
        mode: PredictionMode,
    ) -> Result<Self, LabeledCoverError>
    where
        Q: Quasipseudometric<T> + ?Sized,
        W: Weighting<T> + Send + Sync + 'static,
    {
        let inner = LabeledBallCover::induce(points, labels, quasipseudometric)?;
        Ok(Self::from_labeled(inner, weighting, mode))
    }

    /// Builds a classifier from an existing labeled ball cover.
    pub fn from_labeled<W>(
        inner: LabeledBallCover<T, L>,
        weighting: W,
        mode: PredictionMode,
    ) -> Self
    where
        W: Weighting<T> + Send + Sync + 'static,
    {
        Self {
            inner,
            weighting: Arc::new(weighting),
            mode,
        }
    }

    /// Builds a classifier from stored cover and label parts.
    pub fn from_parts<W>(
        cover: BallCover<T>,
        labels: Vec<L>,
        weighting: W,
        mode: PredictionMode,
    ) -> Result<Self, LabeledCoverError>
    where
        W: Weighting<T> + Send + Sync + 'static,
    {
        let inner = LabeledBallCover::from_parts(cover, labels)?;
        Ok(Self::from_labeled(inner, weighting, mode))
    }

    /// Returns the underlying labeled cover.
    pub fn labeled_cover(&self) -> &LabeledBallCover<T, L> {
        &self.inner
    }

    /// Returns the underlying ball cover.
    pub fn cover(&self) -> &BallCover<T> {
        self.inner.cover()
    }

    /// Returns the training labels.
    pub fn labels(&self) -> &[L] {
        self.inner.targets()
    }

    /// Returns the configured prediction mode.
    pub fn mode(&self) -> PredictionMode {
        self.mode
    }

    /// Returns the configured weighting strategy.
    pub fn weighting(&self) -> &dyn Weighting<T> {
        self.weighting.as_ref()
    }

    /// Predicts a class and class probabilities for `query`.
    ///
    /// Returns `Ok(None)` when no candidates are selected, and `Err` when
    /// weights are invalid.
    pub fn predict<Q>(
        &self,
        query: &T,
        quasipseudometric: &Q,
    ) -> Result<Option<ClassPrediction<L>>, WeightingError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let cover = self.inner.cover();
        let candidates = match self.mode {
            PredictionMode::Global => cover.global_candidates(query, quasipseudometric),
            PredictionMode::Local(boundary) => {
                cover.local_candidates(query, quasipseudometric, boundary)
            }
        };
        if candidates.is_empty() {
            return Ok(None);
        }
        let weighted = weight_candidates(query, candidates, self.weighting.as_ref())?;
        let mut probabilities: Vec<(L, f64)> = Vec::new();
        for wc in weighted {
            let label = &self.inner.targets()[wc.candidate.index];
            if let Some((_, total)) = probabilities.iter_mut().find(|(l, _)| l == label) {
                *total += wc.weight;
            } else {
                probabilities.push((label.clone(), wc.weight));
            }
        }
        // Stable sort preserves first-appearance order for tied probabilities.
        probabilities.sort_by(|a, b| b.1.total_cmp(&a.1));
        let label = probabilities[0].0.clone();
        Ok(Some(ClassPrediction {
            label,
            probabilities,
        }))
    }

    /// Predicts a class for each query in a batch, in input order.
    pub fn predict_batch<Q>(
        &self,
        queries: &[T],
        quasipseudometric: &Q,
    ) -> Result<Vec<Option<ClassPrediction<L>>>, WeightingError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        queries
            .iter()
            .map(|query| self.predict(query, quasipseudometric))
            .collect()
    }

    /// Parallel batch version of [`predict_batch`](Self::predict_batch)
    /// (requires the `parallel` feature).
    #[cfg(feature = "parallel")]
    pub fn predict_batch_parallel<Q>(
        &self,
        queries: &[T],
        quasipseudometric: &Q,
    ) -> Result<Vec<Option<ClassPrediction<L>>>, WeightingError>
    where
        T: Sync,
        L: Send + Sync,
        Q: Quasipseudometric<T> + Sync + ?Sized,
    {
        crate::parallel::map(queries, |query| self.predict(query, quasipseudometric))
            .into_iter()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Boundary, InverseDistanceWeighting};

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn regressor_respects_prediction_mode() {
        let points = vec![0_i64, 7_i64, 10_i64];
        let targets = vec![0.0_f64, 7.0_f64, 100.0_f64];
        let global = BallCoverRegressor::new(
            points.clone(),
            targets.clone(),
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Global,
        )
        .unwrap();
        let local = BallCoverRegressor::new(
            points,
            targets,
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Local(Boundary::Exclude),
        )
        .unwrap();

        let g = global.predict(&6_i64, &abs_qp).unwrap().unwrap();
        let l = local.predict(&6_i64, &abs_qp).unwrap().unwrap();
        assert!(l < g);
        assert_eq!(global.mode(), PredictionMode::Global);
        assert_eq!(local.mode(), PredictionMode::Local(Boundary::Exclude));
    }

    #[test]
    fn classifier_aggregates_convex_probabilities() {
        let points = vec![0_i64, 1_i64, 10_i64, 11_i64];
        let labels = vec!["a", "a", "b", "b"];
        let model = BallCoverClassifier::new(
            points,
            labels,
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Global,
        )
        .unwrap();

        let pred = model.predict(&0_i64, &abs_qp).unwrap().unwrap();
        assert_eq!(pred.label, "a");
        let sum: f64 = pred.probabilities.iter().map(|(_, p)| *p).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(pred.probabilities[0].1 > pred.probabilities[1].1);
    }

    #[test]
    fn classifier_local_mode_can_exclude_foreign_class() {
        let points = vec![0_i64, 2_i64, 10_i64];
        let labels = vec!["a", "a", "b"];
        // induced radii: 0->2, 2->2, 10->8
        let model = BallCoverClassifier::new(
            points,
            labels,
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Local(Boundary::Exclude),
        )
        .unwrap();

        let pred = model.predict(&1_i64, &abs_qp).unwrap().unwrap();
        assert_eq!(pred.label, "a");
        assert_eq!(pred.probabilities, vec![("a", 1.0)]);
        assert_eq!(model.predict(&100_i64, &abs_qp), Ok(None));
    }

    #[test]
    fn models_can_be_reconstructed_from_parts() {
        let cover = BallCover::from_parts(vec![0_i64, 10_i64], vec![10.0, 10.0]).unwrap();
        let regressor = BallCoverRegressor::from_parts(
            cover.clone(),
            vec![0.0_f64, 10.0_f64],
            InverseDistanceWeighting::default(),
            PredictionMode::Global,
        )
        .unwrap();
        assert_eq!(regressor.predict(&2_i64, &abs_qp), Ok(Some(2.0)));

        let classifier = BallCoverClassifier::from_parts(
            cover,
            vec!["low", "high"],
            InverseDistanceWeighting::default(),
            PredictionMode::Global,
        )
        .unwrap();
        assert_eq!(
            classifier.predict(&2_i64, &abs_qp).unwrap().unwrap().label,
            "low"
        );
    }

    #[test]
    fn predict_batch_matches_single_queries() {
        let points = vec![0_i64, 7_i64, 10_i64];
        let queries = vec![1_i64, 6_i64, 9_i64, 100_i64];
        let regressor = BallCoverRegressor::new(
            points.clone(),
            vec![0.0_f64, 7.0, 100.0],
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Local(Boundary::Exclude),
        )
        .unwrap();
        let classifier = BallCoverClassifier::new(
            points,
            vec!["a", "a", "b"],
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Local(Boundary::Exclude),
        )
        .unwrap();
        assert_eq!(
            regressor.predict_batch(&queries, &abs_qp).unwrap(),
            queries
                .iter()
                .map(|q| regressor.predict(q, &abs_qp).unwrap())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            classifier.predict_batch(&queries, &abs_qp).unwrap(),
            queries
                .iter()
                .map(|q| classifier.predict(q, &abs_qp).unwrap())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn predict_batch_parallel_matches_sequential() {
        let points: Vec<i64> = (0..20).map(|i| i * 2).collect();
        let queries: Vec<i64> = (0..30).map(|i| i * 3 - 10).collect();
        let regressor = BallCoverRegressor::new(
            points.clone(),
            points.iter().map(|&x| x as f64).collect(),
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Global,
        )
        .unwrap();
        let classifier = BallCoverClassifier::new(
            points,
            vec!["x"; 20],
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Global,
        )
        .unwrap();
        assert_eq!(
            regressor.predict_batch_parallel(&queries, &abs_qp).unwrap(),
            regressor.predict_batch(&queries, &abs_qp).unwrap()
        );
        assert_eq!(
            classifier
                .predict_batch_parallel(&queries, &abs_qp)
                .unwrap(),
            classifier.predict_batch(&queries, &abs_qp).unwrap()
        );
    }
}
