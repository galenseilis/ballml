//! Target mixing and labeled prediction.

use crate::ball::Boundary;
use crate::cover::BallCover;
use crate::error::{LabeledCoverError, WeightingError};
use crate::quasipseudometric::Quasipseudometric;
use crate::weight::{weight_candidates, Candidate, Weighting};

/// Types that can be mixed by weights (e.g. random variables / targets).
pub trait WeightedMix: Sized {
    /// Mixes items `(weight, value)` into a single value.
    ///
    /// Weights passed here have already been validated as a convex combination.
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
    /// Returns [`LabeledCoverError::LengthMismatch`] when point/target counts
    /// differ, or [`LabeledCoverError::Induction`] (wrapping
    /// [`BallError`](crate::BallError)) when radius induction fails.
    pub fn induce<Q>(
        points: Vec<T>,
        targets: Vec<Y>,
        quasipseudometric: &Q,
    ) -> Result<Self, LabeledCoverError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        if points.len() != targets.len() {
            return Err(LabeledCoverError::LengthMismatch {
                points: points.len(),
                targets: targets.len(),
            });
        }
        let cover = BallCover::induce(points, quasipseudometric)?;
        Ok(Self { cover, targets })
    }

    /// Reconstructs a labeled cover from stored parts (for example, loaded
    /// from a serialized model).
    ///
    /// Returns [`LabeledCoverError::LengthMismatch`] when point/target counts
    /// differ, or [`LabeledCoverError::Induction`] when the stored radii are
    /// invalid.
    pub fn from_parts(cover: BallCover<T>, targets: Vec<Y>) -> Result<Self, LabeledCoverError> {
        if cover.len() != targets.len() {
            return Err(LabeledCoverError::LengthMismatch {
                points: cover.len(),
                targets: targets.len(),
            });
        }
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
    use crate::{BallError, InverseDistanceWeighting};

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn labeled_cover_reports_length_mismatch() {
        let err = LabeledBallCover::induce(vec![0_i64, 1_i64], vec![0.0], &abs_qp).unwrap_err();
        assert_eq!(
            err,
            LabeledCoverError::LengthMismatch {
                points: 2,
                targets: 1
            }
        );
    }

    #[test]
    fn labeled_cover_wraps_induction_error() {
        let err = LabeledBallCover::induce(vec![0_i64], vec![0.0], &abs_qp).unwrap_err();
        assert_eq!(err, LabeledCoverError::Induction(BallError::NoNeighbors));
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

    #[test]
    fn empty_local_region_returns_none() {
        let points = vec![0_i64, 10_i64];
        let targets = vec![0.0_f64, 10.0_f64];
        let model = LabeledBallCover::induce(points, targets, &abs_qp).unwrap();
        let local = model.predict_local(
            &100_i64,
            &abs_qp,
            &InverseDistanceWeighting::default(),
            Boundary::Exclude,
        );
        assert_eq!(local, Ok(None));
    }

    #[test]
    fn vector_targets_mix_elementwise() {
        let points = vec![0_i64, 10_i64];
        let targets = vec![vec![0.0_f64, 2.0], vec![10.0_f64, 12.0]];
        let model = LabeledBallCover::induce(points, targets, &abs_qp).unwrap();
        let prediction = model
            .predict_global(&2_i64, &abs_qp, &InverseDistanceWeighting::default())
            .unwrap()
            .unwrap();
        // weights 0.8 and 0.2
        assert!((prediction[0] - 2.0).abs() < 1e-12);
        assert!((prediction[1] - 4.0).abs() < 1e-12);
    }
}
