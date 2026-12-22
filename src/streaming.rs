//! Streaming and out-of-core radius primitives.
//!
//! These functions compute forward nearest-reference radii without retaining
//! the streamed points in memory. Reference points may themselves be supplied
//! in chunks (for example, loaded sequentially from disk), so only one chunk
//! needs to fit in memory at a time.

use crate::error::BallError;
use crate::quasipseudometric::Quasipseudometric;

/// Computes the minimum forward quasipseudometric value from `point` to
/// `references`: `min_{r in references} d(point, r)`.
///
/// Returns [`BallError::NoNeighbors`] when `references` is empty. The caller is
/// responsible for excluding `point` itself from `references` (for example, by
/// using a disjoint chunk or a landmark set).
pub fn streaming_radius<T, Q>(
    point: &T,
    references: &[T],
    quasipseudometric: &Q,
) -> Result<f64, BallError>
where
    Q: Quasipseudometric<T> + ?Sized,
{
    references
        .iter()
        .map(|r| quasipseudometric.value(point, r))
        .min_by(f64::total_cmp)
        .ok_or(BallError::NoNeighbors)
}

/// Lazily computes one radius for each streamed point against a fixed slice of
/// `references`.
///
/// Each result is `Ok(radius)` or `Err(BallError::NoNeighbors)` when
/// `references` is empty. Ties keep the first minimum in `references`.
pub fn streaming_radii<'a, P, T, Q>(
    points: P,
    references: &'a [T],
    quasipseudometric: &'a Q,
) -> impl Iterator<Item = Result<f64, BallError>> + 'a
where
    P: IntoIterator<Item = T>,
    P::IntoIter: 'a,
    T: 'a,
    Q: Quasipseudometric<T> + 'a,
{
    points
        .into_iter()
        .map(move |point| streaming_radius(&point, references, quasipseudometric))
}

/// Lazily computes one radius for each streamed point against reference chunks.
///
/// `reference_chunks` is a slice of borrowed reference slices; it can be
/// rebuilt for each point from an out-of-core source. Chunks are scanned in
/// order, so ties keep the first minimum across all chunks. Empty chunks are
/// ignored, and [`BallError::NoNeighbors`] is yielded when all chunks are empty.
pub fn streaming_radii_chunked<'a, P, T, Q>(
    points: P,
    reference_chunks: &'a [&'a [T]],
    quasipseudometric: &'a Q,
) -> impl Iterator<Item = Result<f64, BallError>> + 'a
where
    P: IntoIterator<Item = T>,
    P::IntoIter: 'a,
    T: 'a,
    Q: Quasipseudometric<T> + 'a,
{
    points.into_iter().map(move |point| {
        let mut best = None;
        for chunk in reference_chunks {
            for reference in *chunk {
                let value = quasipseudometric.value(&point, reference);
                if best.is_none_or(|current: f64| value < current) {
                    best = Some(value);
                }
            }
        }
        best.ok_or(BallError::NoNeighbors)
    })
}

/// Lazily computes induced radii for globally indexed points against chunks of
/// references, skipping each point's own global index.
///
/// `points` yields `(global_index, point)` pairs. `reference_chunks` holds
/// borrowed reference slices in order, and `offsets[k]` is the global index of
/// the first element in `reference_chunks[k]`. Chunks are scanned in order, so
/// ties keep the first minimum. [`BallError::NoNeighbors`] is yielded when the
/// only reference for a point is itself (or all chunks are empty).
///
/// This supports out-of-core induction: load one chunk of query points into
/// memory, then stream reference chunks sequentially from disk while skipping
/// `global_index`.
pub fn streaming_radii_chunked_indexed<'a, P, T, Q>(
    points: P,
    reference_chunks: &'a [&'a [T]],
    offsets: &'a [usize],
    quasipseudometric: &'a Q,
) -> impl Iterator<Item = Result<f64, BallError>> + 'a
where
    P: IntoIterator<Item = (usize, T)>,
    P::IntoIter: 'a,
    T: 'a,
    Q: Quasipseudometric<T> + 'a,
{
    assert_eq!(
        reference_chunks.len(),
        offsets.len(),
        "reference_chunks and offsets must have the same length"
    );
    points.into_iter().map(move |(index, point)| {
        let mut best = None;
        for (chunk, &offset) in reference_chunks.iter().zip(offsets) {
            for (j, reference) in chunk.iter().enumerate() {
                if offset + j == index {
                    continue;
                }
                let value = quasipseudometric.value(&point, reference);
                if best.is_none_or(|current: f64| value < current) {
                    best = Some(value);
                }
            }
        }
        best.ok_or(BallError::NoNeighbors)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::induced_radii;

    fn abs_qp(a: &f64, b: &f64) -> f64 {
        (a - b).abs()
    }

    #[test]
    fn streaming_radius_matches_minimum_forward_value() {
        let references = vec![0.0_f64, 3.0, 10.0];
        assert_eq!(streaming_radius(&6.0, &references, &abs_qp), Ok(3.0));
        assert_eq!(
            streaming_radius(&6.0, &[], &abs_qp),
            Err(BallError::NoNeighbors)
        );
        let radii: Vec<_> = streaming_radii(vec![1.0_f64, 6.0], &references, &abs_qp).collect();
        assert_eq!(radii, vec![Ok(1.0), Ok(3.0)]);
    }

    #[test]
    fn chunked_references_preserve_first_minimum() {
        let first = vec![0.0_f64, 10.0];
        let second = vec![3.0_f64, 6.0];
        let chunks: &[&[f64]] = &[&first, &second, &[]];
        let radii: Vec<_> = streaming_radii_chunked(vec![2.0_f64, 7.0], chunks, &abs_qp).collect();
        assert_eq!(radii, vec![Ok(1.0), Ok(1.0)]);

        let empty: &[&[f64]] = &[&[]];
        assert_eq!(
            streaming_radii_chunked(vec![1.0_f64], empty, &abs_qp).collect::<Vec<_>>(),
            vec![Err(BallError::NoNeighbors)]
        );
    }

    #[test]
    fn indexed_chunked_radii_match_induced_radii() {
        let points: Vec<f64> = (0..12).map(|i| i as f64 * 0.75).collect();
        let chunks: &[&[f64]] = &[&points[..4], &points[4..9], &points[9..]];
        let offsets = [0_usize, 4, 9];
        let indexed = points.iter().copied().enumerate().collect::<Vec<_>>();
        let streamed: Vec<_> = streaming_radii_chunked_indexed(indexed, chunks, &offsets, &abs_qp)
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(streamed, induced_radii(&points, &abs_qp).unwrap());

        let single = vec![(0_usize, 1.0_f64)];
        let only_self: &[&[f64]] = &[&[1.0_f64]];
        assert_eq!(
            streaming_radii_chunked_indexed(single, only_self, &[0], &abs_qp).collect::<Vec<_>>(),
            vec![Err(BallError::NoNeighbors)]
        );
    }
}
