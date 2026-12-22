//! Balls with borrowed centers and nearest-neighbor radius induction.

use crate::direction::{Direction, IntersectionRule};
use crate::error::BallError;
use crate::quasipseudometric::Quasipseudometric;

/// Policy for whether boundary contact counts as inside/intersecting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Treat boundary contact as inside/intersecting (`<=`).
    Include,
    /// Treat boundary contact as outside/disjoint (`<`).
    Exclude,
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

/// Finds the nearest neighbor to `center` among `candidates` (forward direction).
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
    nearest_neighbor_with(center, candidates, quasipseudometric, Direction::Forward)
}

/// Finds the nearest neighbor to `center` among `candidates` in `direction`.
///
/// For [`Direction::Backward`], the value `d(candidate, center)` is minimized,
/// which is useful for asymmetric quasipseudometrics. Ties keep the first
/// minimum; returns `None` when `candidates` is empty.
pub fn nearest_neighbor_with<'a, T, Q>(
    center: &T,
    candidates: &'a [T],
    quasipseudometric: &Q,
    direction: Direction,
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
            quasipseudometric: direction.value(center, point, quasipseudometric),
        })
        .min_by(|a, b| a.quasipseudometric.total_cmp(&b.quasipseudometric))
}

/// Computes the nearest-neighbor induced radius for `points[index]`.
///
/// The radius is `min_{j != index} d(points[index], points[j])`. Indices `j`
/// are scanned in order, so ties keep the first minimum. Returns
/// [`BallError::NoNeighbors`] if `index` is out of range or fewer than two
/// points are provided.
pub fn induced_radius_at<T, Q>(
    points: &[T],
    index: usize,
    quasipseudometric: &Q,
) -> Result<f64, BallError>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    if points.len() < 2 || index >= points.len() {
        return Err(BallError::NoNeighbors);
    }
    let center = &points[index];
    points
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != index)
        .map(|(_, other)| quasipseudometric.value(center, other))
        .min_by(f64::total_cmp)
        .ok_or(BallError::NoNeighbors)
}

/// Computes nearest-neighbor radius for each point in `points`.
///
/// For each index `i`, the radius is `min_{j != i} d(points[i], points[j])`.
/// Returns [`BallError::NoNeighbors`] if fewer than two points are provided.
pub fn induced_radii<T, Q>(points: &[T], quasipseudometric: &Q) -> Result<Vec<f64>, BallError>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    if points.len() < 2 {
        return Err(BallError::NoNeighbors);
    }
    (0..points.len())
        .map(|i| induced_radius_at(points, i, quasipseudometric))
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
    /// Creates a ball from an already-validated center and radius.
    pub(crate) fn from_parts(center: &'a T, radius: f64) -> Self {
        Self { center, radius }
    }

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
    ///
    /// Uses the forward value `d(self.center, point)`; see
    /// [`Ball::contains_with`] for backward checks.
    pub fn contains<Q>(&self, point: &T, quasipseudometric: &Q, boundary: Boundary) -> bool
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        self.contains_with(point, quasipseudometric, boundary, Direction::Forward)
    }

    /// Returns whether `point` is contained in this ball in `direction`.
    ///
    /// For [`Direction::Backward`], tests `d(point, self.center)` against the
    /// radius (a backward/pull-back ball).
    pub fn contains_with<Q>(
        &self,
        point: &T,
        quasipseudometric: &Q,
        boundary: Boundary,
        direction: Direction,
    ) -> bool
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let value = direction.value(self.center, point, quasipseudometric);
        match boundary {
            Boundary::Include => value <= self.radius,
            Boundary::Exclude => value < self.radius,
        }
    }

    /// Returns whether this ball intersects another ball (forward rule).
    ///
    /// Uses the forward quasipseudometric value from `self.center` to
    /// `other.center`. See [`Ball::intersects_with`] for explicit direction
    /// rules under asymmetric quasipseudometrics.
    pub fn intersects<Q>(
        &self,
        other: &Ball<'_, T>,
        quasipseudometric: &Q,
        boundary: Boundary,
    ) -> bool
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        self.intersects_with(
            other,
            quasipseudometric,
            boundary,
            IntersectionRule::Forward,
        )
    }

    /// Returns whether this ball intersects another ball under `rule`.
    ///
    /// Each direction *reaches* when the corresponding center-to-center value
    /// is at most `self.radius + other.radius` (or strictly less for
    /// [`Boundary::Exclude`]). `rule` selects which direction(s) must reach.
    pub fn intersects_with<Q>(
        &self,
        other: &Ball<'_, T>,
        quasipseudometric: &Q,
        boundary: Boundary,
        rule: IntersectionRule,
    ) -> bool
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        let sum_of_radii = self.radius + other.radius;
        let reaches = |value: f64| match boundary {
            Boundary::Include => value <= sum_of_radii,
            Boundary::Exclude => value < sum_of_radii,
        };
        let forward = || reaches(quasipseudometric.value(self.center, other.center));
        let backward = || reaches(quasipseudometric.value(other.center, self.center));
        match rule {
            IntersectionRule::Forward => forward(),
            IntersectionRule::Backward => backward(),
            IntersectionRule::Both => forward() && backward(),
            IntersectionRule::Either => forward() || backward(),
        }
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
    fn nearest_neighbor_preserves_first_tie() {
        let center = 0_i64;
        let points = [3_i64, -3_i64];
        let nn = nearest_neighbor(&center, &points, &abs_qp).unwrap();
        assert_eq!(nn.index, 0);
        assert_eq!(nn.point, &3_i64);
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
    fn direction_controls_containment_and_nearest_neighbor() {
        // directed quasipseudometric: d(a,b) = max(b-a, 0)
        let forward = |a: &i64, b: &i64| (*b - *a).max(0) as f64;
        let center = 5_i64;
        let candidates = [0_i64, 10_i64];

        // Forward: d(5,10)=5, d(5,0)=0 => nearest is 0
        let nn_fwd =
            nearest_neighbor_with(&center, &candidates, &forward, Direction::Forward).unwrap();
        assert_eq!(*nn_fwd.point, 0_i64);
        assert_eq!(nn_fwd.quasipseudometric, 0.0);

        // Backward: d(0,5)=5, d(10,5)=0 => nearest is 10
        let nn_bwd =
            nearest_neighbor_with(&center, &candidates, &forward, Direction::Backward).unwrap();
        assert_eq!(*nn_bwd.point, 10_i64);
        assert_eq!(nn_bwd.quasipseudometric, 0.0);

        let ball = Ball::new(&center, 1.0).unwrap();
        assert!(ball.contains_with(&0_i64, &forward, Boundary::Exclude, Direction::Forward));
        assert!(!ball.contains_with(&0_i64, &forward, Boundary::Exclude, Direction::Backward));
        assert!(ball.contains_with(&10_i64, &forward, Boundary::Exclude, Direction::Backward));
    }

    #[test]
    fn intersection_rules_distinguish_directions() {
        // directed quasipseudometric: d(a,b) = max(b-a, 0)
        let forward = |a: &i64, b: &i64| (*b - *a).max(0) as f64;
        let p0 = 0_i64;
        let p3 = 3_i64;
        let a = Ball::new(&p0, 1.0).unwrap();
        let b = Ball::new(&p3, 1.0).unwrap();
        // d(0,3)=3 > 2 (forward does not reach); d(3,0)=0 <= 2 (backward reaches)

        assert!(!a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Forward));
        assert!(a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Backward));
        assert!(!a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Both));
        assert!(a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Either));
    }
}
