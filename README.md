# ballml

`ballml` is an early Rust-first prototype for instance-based learning over ball-induced regions and quasipseudometrics.

The current core provides:

- a shared `Quasipseudometric<T>` abstraction (closures implement it automatically), plus built-ins (`EuclideanQp`, `ManhattanQp`, `LpQp`, `DiscreteQp`, `HammingQp`)
- borrowed-center `Ball`s with induced nearest-neighbor radii, explicit asymmetric `Direction`/`IntersectionRule` controls, and pluggable/cached radius induction (`RadiusIndex`, `DistanceMatrix`)
- global/local candidate selection over induced ball covers
- pluggable weighting (`Weighting<T>`) with an inverse-distance convex-combination strategy
- generic target mixing (`WeightedMix`), `BallCoverRegressor`, and `BallCoverClassifier` with `PredictionMode`
- observation-error propagation (`NoisyTarget`, `VarianceWeighting`), heterogeneous domains (`HeterogeneousQp`), and empirical diagnostics (`qp_diagnostics`, `cover_diagnostics`)
- parameter learning from labeled dissimilarity pairs (`learn_feature_weights`, `learn_lp_power`, `WeightedL1Qp`) and deterministic ensembles (`BallCoverEnsemble`, `SeededRng`)
- pivot pruning under an asserted relaxed triangle bound (`PivotIndex`), streaming/out-of-core radius primitives (`streaming_radius`, `streaming_radii_chunked_indexed`), and batch/parallel queries
- optional `parallel` feature for scoped-thread induction and batch prediction (`parallel_induced_radii`, `BallCover::induce_parallel`, `DistanceMatrix::build_parallel`, `predict_batch_parallel`)
- deterministic synthetic datasets (`data`), evaluation metrics (`eval`), and dependency-free benchmarks

## Status

This project is experimental and the API will change. The implementation is intentionally Rust-first for now.

## Build and test

```bash
cargo test
cargo test --features parallel
```

## Run examples

Examples print diagnostics and write non-versioned SVG plots to `examples/output/`.

```bash
cargo run --example local_vs_global
cargo run --example induced_balls_2d
cargo run --example regression_and_classification
cargo run --example noisy_and_heterogeneous
cargo run --example learning_and_ensembles
cargo run --example indexing_and_streaming
```

Run dependency-free microbenchmarks:

```bash
cargo bench
```

## Documentation

Project documentation is built with [Zensical](https://zensical.org/) (`zensical.toml`, `docs/`).

```bash
pip install zensical
zensical serve
```

Generate Rust API docs locally:

```bash
cargo doc --open
```

## Concepts

- **Quasipseudometric**: a forward value `d(a, b)`; symmetry/metric axioms are not assumed.
- **Induced ball**: for a point `x_i`, radius `r(x_i) = min_{j != i} d(x_i, x_j)`.
- **Boundary policy**: `Boundary::Include` (closed) or `Boundary::Exclude` (open).
- **Local vs global**: local prediction uses candidates whose induced balls contain the query; global prediction uses all points.
