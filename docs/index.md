# ballml

`ballml` is an early Rust-first library for instance-based learning over **ball-induced regions** and **quasipseudometrics**.

It explores a simple geometric idea: use a shared quasipseudometric to induce a local region around each datapoint, then use those regions to make local or global predictions with convex-combination weights.

> **Status:** experimental prototype. The API is still evolving.

## What is implemented

The current Rust core (`src/`) provides:

- **`Quasipseudometric<T>`** — a trait for forward values `d(a, b) -> f64` (blanket-implemented for `Fn(&T, &T) -> f64` closures), with built-ins `EuclideanQp`, `ManhattanQp`, `LpQp`, `DiscreteQp`, and `HammingQp`.
- **`Ball<'a, T>`** — a borrowed center with an induced (or explicit) radius, plus explicit `Direction`/`IntersectionRule` controls for asymmetric quasipseudometrics.
- **`nearest_neighbor` / `induce_balls` / `BallCover` / `RadiusIndex` / `DistanceMatrix`** — nearest-neighbor radius induction with pluggable and cached strategies.
- **`Boundary`** — explicit open/closed boundary policy (`Exclude` / `Include`).
- **`Candidate` / `Weighting` / `InverseDistanceWeighting`** — candidate selection and convex-combination weighting.
- **`WeightedMix` / `LabeledBallCover` / `BallCoverRegressor` / `BallCoverClassifier`** — generic target mixing and local/global prediction via `PredictionMode`.
- **`NoisyTarget` / `VarianceWeighting`** — observation-error propagation and reliability-aware convex weighting.
- **`HeterogeneousQp`** — convex feature weighting over numeric, categorical, and text fields.
- **`qp_diagnostics` / `cover_diagnostics`** — empirical quasipseudometric properties, neighbor graphs, and ball overlap.
- **`learn_feature_weights` / `learn_lp_power` / `WeightedL1Qp`** — fit convex feature weights and Lp exponents from labeled dissimilarity pairs.
- **`BallCoverEnsemble`** — deterministic subsample/bootstrap ensembles with convex member weights.
- **`PivotIndex` / `streaming_radius` / `streaming_radii_chunked_indexed`** — pivot pruning under an asserted relaxed triangle bound and lazy out-of-core radius computation.
- **`parallel` feature** — scoped-thread induction and batch queries (`parallel_induced_radii`, `BallCover::induce_parallel`, `DistanceMatrix::build_parallel`, `predict_batch_parallel`).
- **`data` / `eval`** — deterministic synthetic datasets, evaluation metrics, and `SeededRng`.

## Quick example

```rust
use ballml::{Boundary, InverseDistanceWeighting, LabeledBallCover};

fn abs_qp(a: &f64, b: &f64) -> f64 {
    (a - b).abs()
}

fn main() {
    let points = vec![0.0, 1.0, 2.0, 10.0];
    let targets = vec![0.0, 1.0, 2.0, 100.0];
    let model = LabeledBallCover::induce(points, targets, &abs_qp).unwrap();

    let global = model
        .predict_global(&1.5, &abs_qp, &InverseDistanceWeighting::default())
        .unwrap()
        .unwrap();

    let local = model
        .predict_local(&1.5, &abs_qp, &InverseDistanceWeighting::default(), Boundary::Exclude)
        .unwrap()
        .unwrap();

    println!("global={global:.3}, local={local:.3}");
    // local is less influenced by the distant outlier (10.0, 100.0)
}
```

## Visual intuition

Induced balls are determined by the nearest neighbor under the shared quasipseudometric (2D Euclidean example):

![Induced 2D balls](assets/induced_balls_2d.svg)

## Where to go next

- [Getting started](getting-started.md) — build, test, and run examples.
- [Concepts](concepts/quasipseudometrics-and-balls.md) — the model behind the API.
- [API guide](api.md) — practical usage of the current Rust API.
- [Examples](examples.md) — runnable demos and generated plots.
- [Roadmap](roadmap.md) — planned direction from the project notes.
