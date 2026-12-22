# Examples

The repository includes runnable Rust examples. Each example prints diagnostics and writes a non-versioned SVG plot to `examples/output/`.

## Local vs global approximation

```bash
cargo run --example local_vs_global
```

This example builds a 1D labeled dataset with an outlier:

| x | target |
|---:|---:|
| 0.0 | 0.0 |
| 1.0 | 0.8 |
| 2.0 | 2.2 |
| 3.5 | 3.2 |
| 7.0 | 7.5 |
| 10.0 | 100.0 |

It induces a `LabeledBallCover`, then evaluates global and local predictions over a query grid.

What to look for:

- **Global** uses all points, so the outlier at `(10, 100)` pulls predictions upward.
- **Local** uses only points whose induced balls contain the query (open boundary), so it follows nearby data more closely.
- The console prints induced radii and the prediction at `x=6.0`.

Generated plot (`examples/output/local_vs_global.svg`):

![Local vs global approximation plot](assets/local_vs_global.svg)

## Induced 2D balls

```bash
cargo run --example induced_balls_2d
```

This example builds a 2D point set, computes Euclidean nearest-neighbor radii, and checks whether a query point is inside each induced ball.

Points used:

- `p0 = (1.0, 1.0)`
- `p1 = (2.0, 2.0)`
- `p2 = (4.0, 1.5)`
- `p3 = (5.0, 4.5)`
- `p4 = (7.0, 3.0)`

What to look for:

- Each radius is the forward quasipseudometric value to the nearest other point.
- The query `(2.4, 1.8)` is inside some induced balls but not others.
- Boundary policy is explicit; this example uses `Boundary::Exclude`.

Generated plot (`examples/output/induced_balls_2d.svg`):

![Induced 2D balls plot](assets/induced_balls_2d.svg)

## Regression and classification

```bash
cargo run --example regression_and_classification
```

This example exercises the high-level `BallCoverRegressor` and
`BallCoverClassifier` APIs together with deterministic synthetic datasets and
evaluation utilities:

- **Regression:** `noisy_linear_1d` generates 24 points; global and local
  regressors are compared against the true line with `regression_metrics`
  (MSE, MAE, RMSE).
- **Classification:** `two_cluster_2d` generates two 2D clusters; a local
  classifier with `EuclideanQp` is scored with `classification_accuracy`.

Generated plot (`examples/output/regression_and_classification.svg`):

![Regression and classification plot](assets/regression_and_classification.svg)

## Noisy and heterogeneous data

```bash
cargo run --example noisy_and_heterogeneous
```

This example demonstrates `NoisyTarget`, `VarianceWeighting`,
`HeterogeneousQp`, and the diagnostic APIs:

- **Noisy regression:** heteroscedastic observations are mixed into a predicted
  mean and propagated standard deviation; variance-aware weighting favors more
  precise observations.
- **Heterogeneous classification:** records combining numeric, categorical,
  and text features are compared under convex feature weights.
- **Diagnostics:** the console prints `qp_diagnostics` and `cover_diagnostics`
  reports for the 1D dataset.

Generated plot (`examples/output/noisy_and_heterogeneous.svg`):

![Noisy observations and propagated uncertainty plot](assets/noisy_and_heterogeneous.svg)

## Learning and ensembles

```bash
cargo run --example learning_and_ensembles
cargo run --features parallel --example learning_and_ensembles
```

This example fits an `L^p` exponent and convex feature weights from labeled
dissimilarity pairs, builds a bootstrap `BallCoverEnsemble`, and (with the
`parallel` feature) induces a cover on scoped worker threads:

- **Parameter learning:** recovers a known `L^p` power and convex feature
  weights with `learn_lp_power` and `WeightedL1Qp::from_pairs`.
- **Ensemble:** compares a single ball-cover regressor with a 12-member
  bootstrap ensemble on `noisy_linear_1d`.
- **Parallel induction:** prints the parallel induced cover size when compiled
  with `--features parallel`.

Generated plot (`examples/output/learning_and_ensembles.svg`):

![Single model vs bootstrap ensemble plot](assets/learning_and_ensembles.svg)

## Indexing, streaming, and batch queries

```bash
cargo run --example indexing_and_streaming
cargo run --features parallel --example indexing_and_streaming
```

This example compares brute-force radius induction with `PivotIndex` pruning,
computes induced radii from streamed reference chunks with
`streaming_radii_chunked_indexed`, and verifies batch candidate selection and
prediction:

- **Pivot pruning:** asserts a relaxed triangle constant `K = 1.0`, verifies
  exact agreement with brute force, and prints evaluation counts for increasing
  dataset sizes.
- **Out-of-core radii:** streams three reference chunks while skipping each
  point's own global index; results match `induced_radii`.
- **Batch queries:** compares `global_candidates_batch`,
  `local_candidates_batch`, and `predict_batch`; with `--features parallel`, also
  checks `predict_batch_parallel`.

Generated plot (`examples/output/indexing_and_streaming.svg`):

![Pivot pruning evaluation count plot](assets/indexing_and_streaming.svg)

## Benchmarks

```bash
cargo bench
```

Runs `benches/induction.rs`, a dependency-free timing harness that compares
brute-force radius induction, cached `DistanceMatrix` induction, and global vs
local regressor prediction.

## Notes

- Example plot files are intentionally gitignored under `examples/output/`.
- The SVG copies in `docs/assets/` are documentation assets used by this site.
