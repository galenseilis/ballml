//! Empirical diagnostics for quasipseudometrics and induced ball covers.
//!
//! These checks are observational: they report which properties hold on a
//! finite sample without restricting the library to true metrics. In
//! particular, [`QpDiagnostics::relaxed_triangle_constant`] estimates the
//! constant `K` in the quasi-b-pseudometric condition
//! `d(x, z) <= K * (d(x, y) + d(y, z))`.

use crate::ball::Boundary;
use crate::cover::BallCover;
use crate::direction::{Direction, IntersectionRule};
use crate::error::EvalError;
use crate::quasipseudometric::Quasipseudometric;

/// Empirical properties of a forward quasipseudometric on a finite sample.
#[derive(Debug, Clone, PartialEq)]
pub struct QpDiagnostics {
    /// Number of sampled points.
    pub points: usize,
    /// `d(x, x) == 0` for every sampled point.
    pub reflexive: bool,
    /// `d(a, b) == d(b, a)` for every ordered pair of distinct sampled points.
    pub symmetric: bool,
    /// Maximum `|d(a, b) - d(b, a)|` over unordered pairs, or `NaN` if any
    /// evaluated value was non-finite.
    pub max_asymmetry: f64,
    /// Smallest `K >= 1` satisfying `d(x, z) <= K * (d(x, y) + d(y, z))` on
    /// sampled triples with positive denominator; `INFINITY` if a violation
    /// occurs with zero denominator, or `NaN` if any value is non-finite.
    pub relaxed_triangle_constant: f64,
    /// Number of ordered pairs `(a, b)` of distinct points with `d(a, b) <= 0`.
    pub degenerate_pairs: usize,
}

/// Computes [`QpDiagnostics`] over all points, pairs, and ordered triples.
///
/// The triple scan is `O(n^3)`, so pass a representative sample rather than a
/// large dataset. Returns [`EvalError::Empty`] for an empty sample.
pub fn qp_diagnostics<T, Q>(points: &[T], quasipseudometric: &Q) -> Result<QpDiagnostics, EvalError>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    let n = points.len();
    if n == 0 {
        return Err(EvalError::Empty);
    }

    let mut values = vec![0.0_f64; n * n];
    let mut finite = true;
    for (i, a) in points.iter().enumerate() {
        for (j, b) in points.iter().enumerate() {
            let v = quasipseudometric.value(a, b);
            finite &= v.is_finite();
            values[i * n + j] = v;
        }
    }

    let reflexive = finite && (0..n).all(|i| values[i * n + i] == 0.0);
    let mut symmetric = finite;
    let mut max_asymmetry = 0.0_f64;
    let mut degenerate_pairs = 0_usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let forward = values[i * n + j];
            let backward = values[j * n + i];
            if forward != backward {
                symmetric = false;
            }
            max_asymmetry = max_asymmetry.max((forward - backward).abs());
            if forward <= 0.0 {
                degenerate_pairs += 1;
            }
            if backward <= 0.0 {
                degenerate_pairs += 1;
            }
        }
    }

    let mut k = 1.0_f64;
    let invalid = !finite;
    'triples: for i in 0..n {
        for j in 0..n {
            for l in 0..n {
                let denominator = values[i * n + j] + values[j * n + l];
                let target = values[i * n + l];
                if denominator > 0.0 {
                    k = k.max(target / denominator);
                } else if target > 0.0 {
                    k = f64::INFINITY;
                    break 'triples;
                }
            }
        }
    }

    Ok(QpDiagnostics {
        points: n,
        reflexive,
        symmetric,
        max_asymmetry: if invalid { f64::NAN } else { max_asymmetry },
        relaxed_triangle_constant: if invalid { f64::NAN } else { k },
        degenerate_pairs,
    })
}

/// Structural diagnostics for an induced ball cover.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverDiagnostics {
    /// Number of points in the cover.
    pub points: usize,
    /// Induced radii in dataset order.
    pub radii: Vec<f64>,
    /// Directed neighbor graph: `neighbors[i]` lists the indices `j != i` whose
    /// induced ball contains `points[i]` under `direction` and `boundary`.
    pub neighbors: Vec<Vec<usize>>,
    /// Number of ordered pairs `(i, j)`, `i != j`, whose induced balls
    /// intersect under `rule` and `boundary`.
    pub intersecting_pairs: usize,
}

/// Computes overlap and directed neighborhood structure for `cover`.
///
/// Returns [`EvalError::Empty`] for an empty cover.
pub fn cover_diagnostics<T, Q>(
    cover: &BallCover<T>,
    quasipseudometric: &Q,
    direction: Direction,
    boundary: Boundary,
    rule: IntersectionRule,
) -> Result<CoverDiagnostics, EvalError>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    let n = cover.len();
    if n == 0 {
        return Err(EvalError::Empty);
    }
    let points = cover.points();
    let balls: Vec<_> = (0..n).map(|i| cover.ball(i).unwrap()).collect();

    let mut neighbors = vec![Vec::new(); n];
    for i in 0..n {
        for (j, ball) in balls.iter().enumerate() {
            if i != j && ball.contains_with(&points[i], quasipseudometric, boundary, direction) {
                neighbors[i].push(j);
            }
        }
    }

    let mut intersecting_pairs = 0;
    for i in 0..n {
        for j in 0..n {
            if i != j && balls[i].intersects_with(&balls[j], quasipseudometric, boundary, rule) {
                intersecting_pairs += 1;
            }
        }
    }

    Ok(CoverDiagnostics {
        points: n,
        radii: cover.radii().to_vec(),
        neighbors,
        intersecting_pairs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BallCover, DiscreteQp};

    fn abs_qp(a: &i64, b: &i64) -> f64 {
        (*a - *b).abs() as f64
    }

    #[test]
    fn symmetric_metric_has_k_one_and_no_asymmetry() {
        let points = [0_i64, 3_i64, 10_i64];
        let d = qp_diagnostics(&points, &abs_qp).unwrap();
        assert_eq!(d.points, 3);
        assert!(d.reflexive);
        assert!(d.symmetric);
        assert_eq!(d.max_asymmetry, 0.0);
        assert_eq!(d.relaxed_triangle_constant, 1.0);
        assert_eq!(d.degenerate_pairs, 0);
    }

    #[test]
    fn asymmetric_qp_reports_asymmetry_and_relaxed_constant() {
        // d(a, b) = max(b - a, 0) is reflexive and satisfies the relaxed
        // triangle inequality with K = 2: d(0,2)=2, d(0,1)+d(1,2)=1+1=2.
        let forward = |a: &i64, b: &i64| (*b - *a).max(0) as f64;
        let points = [0_i64, 1_i64, 2_i64];
        let d = qp_diagnostics(&points, &forward).unwrap();
        assert!(d.reflexive);
        assert!(!d.symmetric);
        assert_eq!(d.max_asymmetry, 2.0);
        assert_eq!(d.relaxed_triangle_constant, 1.0);
        assert_eq!(d.degenerate_pairs, 3); // all backward pairs are 0
    }

    #[test]
    fn degenerate_constant_detects_violation() {
        // d(0,2)=1 while d(0,1)+d(1,2)=0, so no finite K exists.
        let qp = |a: &i64, b: &i64| match (*a, *b) {
            (0, 2) => 1.0,
            _ => 0.0,
        };
        let d = qp_diagnostics(&[0_i64, 1_i64, 2_i64], &qp).unwrap();
        assert_eq!(d.relaxed_triangle_constant, f64::INFINITY);
    }

    #[test]
    fn non_finite_values_are_reported_as_nan() {
        let qp = |a: &i64, b: &i64| {
            if a == b {
                0.0
            } else {
                f64::NAN
            }
        };
        let d = qp_diagnostics(&[0_i64, 1_i64], &qp).unwrap();
        assert!(!d.reflexive);
        assert!(!d.symmetric);
        assert!(d.max_asymmetry.is_nan());
        assert!(d.relaxed_triangle_constant.is_nan());
    }

    #[test]
    fn discrete_qp_has_unit_triangle_constant() {
        let points = vec!["a", "b", "c"];
        let d = qp_diagnostics(&points, &DiscreteQp).unwrap();
        assert!(d.reflexive);
        assert!(d.symmetric);
        assert_eq!(d.relaxed_triangle_constant, 1.0);
        assert_eq!(d.degenerate_pairs, 0);
    }

    #[test]
    fn empty_sample_is_rejected() {
        assert_eq!(
            qp_diagnostics(&[] as &[i64], &abs_qp),
            Err(EvalError::Empty)
        );
    }

    #[test]
    fn cover_diagnostics_reports_overlap_structure() {
        let cover = BallCover::induce(vec![0_i64, 7_i64, 10_i64], &abs_qp).unwrap();
        let d = cover_diagnostics(
            &cover,
            &abs_qp,
            Direction::Forward,
            Boundary::Include,
            IntersectionRule::Forward,
        )
        .unwrap();
        assert_eq!(d.points, 3);
        assert_eq!(d.radii, &[7.0, 3.0, 3.0]);
        // Point 7 lies on the boundary of ball 0 (radius 7) and ball 2 (radius 3).
        assert!(d.neighbors[0].is_empty());
        assert_eq!(d.neighbors[1], vec![0, 2]);
        assert_eq!(d.neighbors[2], vec![1]);
        // With Include, all 6 ordered pairs of balls reach.
        assert_eq!(d.intersecting_pairs, 6);

        let open = cover_diagnostics(
            &cover,
            &abs_qp,
            Direction::Forward,
            Boundary::Exclude,
            IntersectionRule::Forward,
        )
        .unwrap();
        assert!(open.neighbors.iter().all(Vec::is_empty));
        assert_eq!(open.intersecting_pairs, 4);
    }
}
