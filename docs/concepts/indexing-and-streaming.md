# Indexing, streaming, and batch queries

Radius induction and prediction are both based on the shared forward quasipseudometric `d(a, b)`. This page explains the indexing and streaming primitives that avoid recomputing or retaining every pairwise value.

## Pivot pruning under a relaxed triangle bound

[`PivotIndex`](../api.md#induce-a-ball-cover) stores forward values between dataset points and a small farthest-first set of pivots. If the quasipseudometric satisfies a relaxed triangle inequality

`d(a, c) <= K * (d(a, b) + d(b, c))`

for triples from the dataset with asserted constant `K >= 1`, then for any pivot `p`:

- `d(a, c) >= d(a, p) / K - d(c, p)`
- `d(a, c) >= d(p, c) / K - d(p, a)`

Both bounds are valid for **asymmetric** quasipseudometrics because they use the correct forward direction. For each point `i`, `PivotIndex::induced_radii_with_evaluations` sorts candidate indices `j != i` by the maximum of these lower bounds (ascending) and evaluates `d(i, j)` only until `lower >= best`, where `best` is the smallest forward value found so far. Since every remaining candidate has `d(i, j) >= lower >= best`, none can reduce the induced radius.

Two important caveats:

- `K` is an **assumption** supplied by the caller, not inferred by the index. Use `qp_diagnostics` to estimate an empirical relaxed triangle constant and [`PivotIndex::verify`](../api.md#induce-a-ball-cover) to check exact agreement with brute-force induction on your dataset. If `K` is too small, pruning can skip the true nearest neighbor.
- The pivot lower bounds can be negative; that simply means the pivot gives no useful prune for that candidate.

`PivotIndex` implements `RadiusIndex<T>`, so it plugs directly into `BallCover::induce_with`:

```rust
use ballml::{BallCover, BallError, PivotIndex, Quasipseudometric};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points: Vec<f64> = (0..40).map(|i| i as f64 * 0.5).collect();
let index = PivotIndex::build(points.clone(), &abs_qp, 4, 1.0).unwrap();
assert!(index.verify(&points, &abs_qp).unwrap());
let cover = BallCover::induce_with(points, &index, &abs_qp).unwrap();
assert_eq!(cover.len(), 40);
```

For comparison, `DistanceMatrix::build` caches all `n^2` ordered forward values and `BruteForceIndex` recomputes them on demand. `PivotIndex::build` costs `2 * n * pivots` evaluations and typically reduces induction to a fraction of `n^2`.

## Streaming and out-of-core radii

When a dataset does not fit in memory, radius computation can stream query points against fixed or chunked references without storing all points at once:

- `streaming_radius(point, references, &qp)` — minimum forward value from one point to a reference slice.
- `streaming_radii(points, references, &qp)` — lazy iterator over a fixed reference set.
- `streaming_radii_chunked(points, chunks, &qp)` — lazy iterator over reference chunks scanned in order (ties keep the first minimum).
- `streaming_radii_chunked_indexed(indexed_points, chunks, offsets, &qp)` — lazy **induced** radii that skip each point's own global index.

The indexed variant is the out-of-core analogue of `induced_radii`: load a chunk of `(global_index, point)` pairs into memory, then stream reference chunks sequentially from disk while using `offsets[k]` to map chunk-local positions back to global indices. Only one query chunk and one reference chunk need to be resident at a time.

```rust
use ballml::{induced_radii, streaming_radii_chunked_indexed};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points: Vec<f64> = (0..8).map(|i| i as f64).collect();
let chunks: &[&[f64]] = &[&points[..3], &points[3..5], &points[5..]];
let offsets = [0_usize, 3, 5];
let indexed: Vec<_> = points.iter().copied().enumerate().collect();
let streamed: Vec<f64> = streaming_radii_chunked_indexed(indexed, chunks, &offsets, &abs_qp)
    .map(|r| r.unwrap())
    .collect();
assert_eq!(streamed, induced_radii(&points, &abs_qp).unwrap());
```

## Batch and parallel queries

For multiple queries, `global_candidates_batch` and `local_candidates_batch` return one candidate list per query in input order, and `predict_batch` on `BallCoverRegressor`, `BallCoverClassifier`, and `BallCoverEnsemble` returns one prediction per query. Under the optional `parallel` feature, the `*_batch_parallel` variants process disjoint query chunks on scoped worker threads while preserving input order (`T: Sync`, `Q: Sync`, and `Send` target/label types where needed). Candidate selection and prediction results are identical to the sequential versions.

```rust
use ballml::{BallCoverRegressor, InverseDistanceWeighting, PredictionMode};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points = vec![0.0_f64, 1.0, 2.0, 3.0];
let targets = vec![0.0_f64, 1.0, 2.0, 3.0];
let model = BallCoverRegressor::new(
    points,
    targets,
    &abs_qp,
    InverseDistanceWeighting::default(),
    PredictionMode::Global,
).unwrap();
let queries = [0.25_f64, 1.75];
assert_eq!(model.predict_batch(&queries, &abs_qp).unwrap().len(), 2);
```

See [Indexing, streaming, and batch queries](../examples.md#indexing-streaming-and-batch-queries) in the Examples page for a full runnable demonstration and evaluation-count plot.
