# Learning quasipseudometrics and ensembles

`ballml` keeps the shared quasipseudometric explicit, but its parameters can be
fitted from labeled dissimilarity pairs. Random arrangements of a dataset can
also be combined into deterministic ensembles.

## Learning from dissimilarity pairs

A `DissimilarityPair` holds two feature vectors and a desired forward
dissimilarity. Two dependency-free learners are provided:

- `learn_feature_weights` fits convex per-feature coefficients for a weighted
  L1 quasipseudometric using projected gradient descent onto the probability
  simplex. `WeightedL1Qp::from_pairs` returns the fitted quasipseudometric.
- `learn_lp_power` fits the exponent `p > 0` of an `L^p` quasipseudometric by
  golden-section minimization on a caller-supplied `[lower, upper]` interval.

Both minimize mean squared error to pair targets, validate inputs with
`LearningError`, and return parameters that satisfy the library's constraints
(non-negative convex feature weights summing to 1, finite positive power).

```rust
use ballml::{
    learn_feature_weights, learn_lp_power, DissimilarityPair, FeatureWeightConfig,
    LpQp, Quasipseudometric, WeightedL1Qp,
};

let lp_pairs = vec![
    DissimilarityPair { a: vec![1.0, 0.0], b: vec![0.0, 0.0], target: 1.0 },
    DissimilarityPair { a: vec![1.0, 1.0], b: vec![0.0, 0.0], target: 2.0_f64.sqrt() },
];
let power = learn_lp_power(&lp_pairs, 0.5, 4.0).unwrap();
assert!((power - 2.0).abs() < 1e-3);
assert!(LpQp::new(power).is_ok());

let feature_pairs = vec![
    DissimilarityPair { a: vec![1.0, 0.0], b: vec![0.0, 0.0], target: 0.25 },
    DissimilarityPair { a: vec![0.0, 1.0], b: vec![0.0, 0.0], target: 0.75 },
];
let weights = learn_feature_weights(&feature_pairs, FeatureWeightConfig::default()).unwrap();
assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);

let fitted = WeightedL1Qp::new(weights.clone()).unwrap();
assert!(fitted.value(&vec![1.0, 1.0], &vec![0.0, 0.0]) > 0.9);
```

## Deterministic ensembles

`BallCoverEnsemble` fits multiple `BallCoverRegressor` members to subsamples or
bootstrap replicates drawn with a `SeededRng`, reusing the base model's
weighting strategy and prediction mode. Member predictions are combined with
convex-combination weights (uniform by default, customizable with
`set_member_weights`), so ensemble predictions remain convex mixtures of the
underlying targets.

```rust
use ballml::{
    BallCoverEnsemble, BallCoverRegressor, EnsembleConfig, InverseDistanceWeighting,
    PredictionMode, Sampling,
};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points: Vec<f64> = (0..10).map(|i| i as f64).collect();
let targets: Vec<f64> = points.iter().map(|&x| 2.0 * x + 1.0).collect();
let base = BallCoverRegressor::new(
    points.clone(),
    targets.clone(),
    &abs_qp,
    InverseDistanceWeighting::default(),
    PredictionMode::Global,
).unwrap();
let ensemble = BallCoverEnsemble::fit(
    &base,
    points,
    targets,
    &abs_qp,
    EnsembleConfig {
        members: 6,
        sample_size: Some(8),
        sampling: Sampling::WithoutReplacement,
        seed: 42,
    },
).unwrap();

let pred = ensemble.predict(&4.5, &abs_qp).unwrap().unwrap();
assert!((pred - 10.0).abs() < 0.5);
assert_eq!(ensemble.member_weights(), &[1.0 / 6.0; 6]);
```

## Optional parallel induction

Enable the `parallel` Cargo feature to use `std::thread::scope` for CPU-parallel
brute-force radius induction and `DistanceMatrix` construction:

```bash
cargo test --features parallel
cargo run --features parallel --example learning_and_ensembles
```

`parallel_induced_radii`, `BallCover::induce_parallel`, and
`DistanceMatrix::build_parallel` require `T: Sync` (and `T: Send` for
`build_parallel`, which takes ownership of the points) plus `Q: Sync`, and
produce identical results to the sequential implementations, including
first-minimum tie-breaking.
