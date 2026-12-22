//! Ensemble models over deterministic random arrangements of a dataset.
//!
//! Each member is a [`BallCoverRegressor`] fitted to a subsample or bootstrap
//! replicate induced by a [`SeededRng`]. Member predictions are combined with
//! convex-combination weights, so ensemble predictions are also convex
//! mixtures of the underlying targets.

use crate::data::SeededRng;
use crate::error::{LearningError, WeightingError};
use crate::model::BallCoverRegressor;
use crate::predict::WeightedMix;
use crate::quasipseudometric::Quasipseudometric;

/// How ensemble member datasets are sampled.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Sampling {
    /// Draw `sample_size` distinct points without replacement.
    WithoutReplacement,
    /// Draw `sample_size` points with replacement (bootstrap).
    #[default]
    Bootstrap,
}

/// Configuration for constructing a [`BallCoverEnsemble`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnsembleConfig {
    /// Number of members.
    pub members: usize,
    /// Size of each member dataset; `None` uses the full dataset size.
    pub sample_size: Option<usize>,
    /// Sampling strategy.
    pub sampling: Sampling,
    /// Seed for the deterministic pseudo-random generator.
    pub seed: u64,
}

impl Default for EnsembleConfig {
    fn default() -> Self {
        Self {
            members: 8,
            sample_size: None,
            sampling: Sampling::Bootstrap,
            seed: 1,
        }
    }
}

impl EnsembleConfig {
    /// Validates that `members` and `sample_size` are non-zero.
    pub fn validate(&self) -> Result<(), LearningError> {
        if self.members == 0 || self.sample_size == Some(0) {
            return Err(LearningError::InvalidConfig);
        }
        Ok(())
    }
}

/// An ensemble of ball-cover regressors combined with convex member weights.
#[derive(Debug)]
pub struct BallCoverEnsemble<T, Y> {
    members: Vec<BallCoverRegressor<T, Y>>,
    member_weights: Vec<f64>,
}

impl<T, Y> BallCoverEnsemble<T, Y> {
    /// Fits `config.members` regressors by resampling `points`/`targets` under
    /// `config`, reusing `base`'s weighting strategy and prediction mode.
    ///
    /// Returns [`LearningError::InsufficientPoints`] if the dataset or a
    /// sampled member has fewer than two distinct points, and
    /// [`LearningError::InvalidConfig`] for invalid configuration.
    pub fn fit<Q>(
        base: &BallCoverRegressor<T, Y>,
        points: Vec<T>,
        targets: Vec<Y>,
        quasipseudometric: &Q,
        config: EnsembleConfig,
    ) -> Result<Self, LearningError>
    where
        T: Clone,
        Y: Clone,
        Q: Quasipseudometric<T> + ?Sized,
    {
        config.validate()?;
        let n = points.len();
        if n != targets.len() {
            return Err(LearningError::InvalidConfig);
        }
        if n < 2 {
            return Err(LearningError::InsufficientPoints {
                available: n,
                required: 2,
            });
        }
        let sample_size = config.sample_size.unwrap_or(n).min(n);
        if sample_size < 2 {
            return Err(LearningError::InsufficientPoints {
                available: sample_size,
                required: 2,
            });
        }

        let mut rng = SeededRng::new(config.seed);
        let mut members = Vec::with_capacity(config.members);
        for _ in 0..config.members {
            let indices = match config.sampling {
                Sampling::WithoutReplacement => rng.sample_indices(n, sample_size),
                Sampling::Bootstrap => {
                    let mut indices: Vec<usize> = (0..sample_size)
                        .map(|_| (rng.unit() * n as f64) as usize)
                        .collect();
                    indices.sort_unstable();
                    indices
                }
            };
            let distinct = indices
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>();
            if distinct.len() < 2 {
                return Err(LearningError::InsufficientPoints {
                    available: distinct.len(),
                    required: 2,
                });
            }
            let sub_points = indices.iter().map(|&i| points[i].clone()).collect();
            let sub_targets = indices.iter().map(|&i| targets[i].clone()).collect();
            let member = base
                .refit(sub_points, sub_targets, quasipseudometric)
                .map_err(|_| LearningError::InsufficientPoints {
                    available: distinct.len(),
                    required: 2,
                })?;
            members.push(member);
        }

        let member_weights = vec![1.0 / config.members as f64; config.members];
        Ok(Self {
            members,
            member_weights,
        })
    }

    /// Returns the fitted member regressors.
    pub fn members(&self) -> &[BallCoverRegressor<T, Y>] {
        &self.members
    }

    /// Returns the convex-combination member weights.
    pub fn member_weights(&self) -> &[f64] {
        &self.member_weights
    }

    /// Sets convex-combination weights over the members.
    ///
    /// Validates length, finiteness, non-negativity, and sum `1.0` (tolerance
    /// `1e-12`); returns [`WeightingError`] otherwise.
    pub fn set_member_weights(&mut self, weights: Vec<f64>) -> Result<(), WeightingError> {
        if weights.len() != self.members.len() {
            return Err(WeightingError::LengthMismatch {
                candidates: self.members.len(),
                weights: weights.len(),
            });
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
        self.member_weights = weights;
        Ok(())
    }

    /// Predicts by forming a convex mixture of member predictions.
    ///
    /// Members that return `Ok(None)` (no local candidates) are excluded and
    /// the remaining member weights are renormalized to sum to 1; the mixture
    /// passed to [`WeightedMix`] is therefore always a convex combination.
    /// Returns `Ok(None)` when no member produces a prediction, and `Err` when
    /// a member's own weighting fails.
    pub fn predict<Q>(&self, query: &T, quasipseudometric: &Q) -> Result<Option<Y>, WeightingError>
    where
        Q: Quasipseudometric<T> + ?Sized,
        Y: WeightedMix,
    {
        let mut predictions = Vec::new();
        let mut weights = Vec::new();
        for (member, &weight) in self.members.iter().zip(&self.member_weights) {
            if let Some(value) = member.predict(query, quasipseudometric)? {
                predictions.push(value);
                weights.push(weight);
            }
        }
        if predictions.is_empty() {
            return Ok(None);
        }
        let sum: f64 = weights.iter().sum();
        let items: Vec<(f64, &Y)> = weights
            .iter()
            .zip(&predictions)
            .map(|(&w, y)| (w / sum, y))
            .collect();
        Ok(Y::weighted_mix(&items))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{InverseDistanceWeighting, PredictionMode};

    fn abs_qp(a: &f64, b: &f64) -> f64 {
        (a - b).abs()
    }

    fn base() -> BallCoverRegressor<f64, f64> {
        BallCoverRegressor::new(
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            &abs_qp,
            InverseDistanceWeighting::default(),
            PredictionMode::Global,
        )
        .unwrap()
    }

    #[test]
    fn ensemble_is_deterministic_and_predicts() {
        let points: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let targets: Vec<f64> = points.iter().map(|&x| 2.0 * x + 1.0).collect();
        let config = EnsembleConfig {
            members: 5,
            sample_size: Some(8),
            sampling: Sampling::WithoutReplacement,
            seed: 42,
        };
        let a = BallCoverEnsemble::fit(&base(), points.clone(), targets.clone(), &abs_qp, config)
            .unwrap();
        let b = BallCoverEnsemble::fit(&base(), points, targets, &abs_qp, config).unwrap();
        assert_eq!(a.members().len(), 5);
        assert_eq!(a.member_weights(), &[0.2; 5]);
        assert_eq!(a.predict(&5.5, &abs_qp), b.predict(&5.5, &abs_qp));
        assert!((a.predict(&5.5, &abs_qp).unwrap().unwrap() - 12.0).abs() < 0.5);
    }

    #[test]
    fn bootstrap_ensemble_combines_convexly() {
        let points = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let targets = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let mut ensemble = BallCoverEnsemble::fit(
            &base(),
            points,
            targets,
            &abs_qp,
            EnsembleConfig {
                members: 4,
                sample_size: Some(4),
                sampling: Sampling::Bootstrap,
                seed: 7,
            },
        )
        .unwrap();
        assert!(ensemble.predict(&2.0, &abs_qp).unwrap().is_some());
        assert_eq!(
            ensemble.set_member_weights(vec![0.5, 0.3, 0.2, 0.0]),
            Ok(())
        );
        assert_eq!(ensemble.member_weights(), &[0.5, 0.3, 0.2, 0.0]);
        assert_eq!(
            ensemble.set_member_weights(vec![1.0, 0.0]),
            Err(WeightingError::LengthMismatch {
                candidates: 4,
                weights: 2
            })
        );
        assert_eq!(
            ensemble.set_member_weights(vec![0.5, 0.5, 0.5, 0.0]),
            Err(WeightingError::NotNormalized { sum: 1.5 })
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn predict_batch_parallel_matches_sequential() {
        let points: Vec<f64> = (0..16).map(|i| i as f64).collect();
        let targets: Vec<f64> = points.iter().map(|&x| 2.0 * x).collect();
        let ensemble =
            BallCoverEnsemble::fit(&base(), points, targets, &abs_qp, EnsembleConfig::default())
                .unwrap();
        let queries: Vec<f64> = (0..20).map(|i| i as f64 * 0.75).collect();
        assert_eq!(
            ensemble.predict_batch_parallel(&queries, &abs_qp).unwrap(),
            ensemble.predict_batch(&queries, &abs_qp).unwrap()
        );
    }

    #[test]
    fn ensemble_rejects_insufficient_data() {
        assert!(matches!(
            BallCoverEnsemble::fit(
                &base(),
                vec![1.0],
                vec![1.0],
                &abs_qp,
                EnsembleConfig::default()
            ),
            Err(LearningError::InsufficientPoints {
                available: 1,
                required: 2
            })
        ));
        assert!(matches!(
            BallCoverEnsemble::fit(
                &base(),
                vec![1.0, 2.0],
                vec![1.0, 2.0],
                &abs_qp,
                EnsembleConfig {
                    members: 0,
                    ..EnsembleConfig::default()
                }
            ),
            Err(LearningError::InvalidConfig)
        ));
    }
}
