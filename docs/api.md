# API guide

This page maps the main Rust API to common tasks. For full signatures, see `cargo doc --open`.

## Define a quasipseudometric

A quasipseudometric is any shared forward function `d(a, b) -> f64` implementing `Quasipseudometric<T>`.

```rust
use ballml::Quasipseudometric;

fn l1(a: &Vec<f64>, b: &Vec<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

fn main() {
    let a = vec![0.0, 0.0];
    let b = vec![1.0, 2.0];
    assert_eq!(l1.value(&a, &b), 3.0);
}
```

Closures work the same way:

```rust
let abs_qp = |a: &f64, b: &f64| (a - b).abs();
```

For common cases, use a built-in quasipseudometric instead of writing a closure:

```rust
use ballml::{EuclideanQp, LpQp, ManhattanQp, Quasipseudometric};

let a = vec![0.0, 0.0];
let b = vec![3.0, 4.0];
assert_eq!(EuclideanQp.value(&a, &b), 5.0);
assert_eq!(ManhattanQp.value(&a, &b), 7.0);
assert_eq!(LpQp::new(3.0).unwrap().value(&a, &b), 91.0_f64.powf(1.0 / 3.0));
```

See [Quasipseudometrics and balls](concepts/quasipseudometrics-and-balls.md) for the full list (`DiscreteQp`, `HammingQp`, zero-padding semantics, and invalid-power errors).

## Find a nearest neighbor

`nearest_neighbor` returns the index, borrowed point, and forward quasipseudometric value for the nearest candidate.

```rust
use ballml::nearest_neighbor;

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let center = 0_i64;
let candidates = [7_i64, 10_i64, 3_i64];
let nn = nearest_neighbor(&center, &candidates, &abs_qp).unwrap();

assert_eq!(nn.index, 2);
assert_eq!(*nn.point, 3);
assert_eq!(nn.quasipseudometric, 3.0);
```

The caller controls which points are candidates (for example, exclude the center by passing a slice without it).

## Work with balls

### Explicit ball

```rust
use ballml::{Ball, Boundary};

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let center = 0_i64;
let ball = Ball::new(&center, 5.0).unwrap();

assert_eq!(ball.quasipseudometric_to(&7_i64, &abs_qp), 7.0); // raw value
assert_eq!(ball.separation_to_point(&7_i64, &abs_qp), 2.0);  // clamped excess
assert!(ball.contains(&5_i64, &abs_qp, Boundary::Include));
```

### Induced ball

```rust
use ballml::Ball;

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let center = 0_i64;
let neighbors = [7_i64, 10_i64];
let ball = Ball::induced(&center, &neighbors, &abs_qp).unwrap();
assert_eq!(ball.radius(), 7.0);
```

### Intersection

Intersection uses the forward quasipseudometric from `self.center` to `other.center` and an explicit boundary policy:

```rust
use ballml::{Ball, Boundary};

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let a = 0_i64;
let b = 10_i64;
let left = Ball::new(&a, 5.0).unwrap();
let right = Ball::new(&b, 5.0).unwrap();

assert!(left.intersects(&right, &abs_qp, Boundary::Include));
assert!(!left.intersects(&right, &abs_qp, Boundary::Exclude));
```

### Asymmetric direction rules

For asymmetric quasipseudometrics, choose `Direction` for containment / nearest-neighbor search and `IntersectionRule` for intersection:

```rust
use ballml::{Ball, Boundary, Direction, IntersectionRule};

let forward = |a: &i64, b: &i64| (*b - *a).max(0) as f64;
let p0 = 0_i64;
let p3 = 3_i64;
let a = Ball::new(&p0, 1.0).unwrap();
let b = Ball::new(&p3, 1.0).unwrap();

assert!(!a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Forward));
assert!(a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Either));
assert!(a.contains_with(&p3, &forward, Boundary::Include, Direction::Backward));
```

## Induce a ball cover

For a full dataset, induce one ball per point (excluding self by index):

```rust
use ballml::BallCover;

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let cover = BallCover::induce(vec![0.0, 7.0, 10.0], &abs_qp).unwrap();
assert_eq!(cover.radii(), &[7.0, 3.0, 3.0]);

let b1 = cover.ball(1).unwrap();
assert_eq!(*b1.center(), 7.0);
```

`induce_balls(points, &qp)` is also available when you only need borrowed ball views over an existing slice.

### Cached pairwise values

`DistanceMatrix::build` computes and caches all `n^2` ordered forward values once:

```rust
use ballml::{BallCover, DistanceMatrix, EuclideanQp};

let points = vec![[0.0, 0.0], [1.0, 0.0], [4.0, 3.0]];
let matrix = DistanceMatrix::build(points, &EuclideanQp);
assert_eq!(matrix.value(0, 1), Some(1.0));
assert_eq!(matrix.value(1, 0), Some(1.0));
assert_eq!(matrix.nearest_neighbor(0).unwrap().quasipseudometric, 1.0);

// Induce a cover from cached values (no further quasipseudometric calls).
let cover = BallCover::from_matrix(matrix, &EuclideanQp).unwrap();
assert_eq!(cover.radii(), &[1.0, 1.0, 4.0]);
```

### Custom radius index

`BallCover::induce` uses `BruteForceIndex`. Implement `RadiusIndex<T>` and call `BallCover::induce_with` to plug in a specialized induction strategy:

```rust
use ballml::{BallCover, BallError, Quasipseudometric, RadiusIndex};

struct ConstantRadius(f64);

impl<T> RadiusIndex<T> for ConstantRadius {
    fn induced_radii<Q>(
        &self,
        points: &[T],
        _quasipseudometric: &Q,
    ) -> Result<Vec<f64>, BallError>
    where
        Q: Quasipseudometric<T> + ?Sized,
    {
        Ok(vec![self.0; points.len()])
    }
}

let cover = BallCover::induce_with(vec![0.0, 10.0], &ConstantRadius(2.0), &|a: &f64, b: &f64| (a - b).abs()).unwrap();
assert_eq!(cover.radii(), &[2.0, 2.0]);
```

### Pivot pruning

`PivotIndex` assumes a relaxed triangle constant `K >= 1` supplied by the
caller and prunes forward quasipseudometric evaluations using cached values to
and from farthest-first pivots. `verify` checks exact agreement with brute force:

```rust
use ballml::{BallCover, PivotIndex};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points: Vec<f64> = (0..30).map(|i| i as f64 * 0.5).collect();
let index = PivotIndex::build(points.clone(), &abs_qp, 4, 1.0).unwrap();
assert!(index.verify(&points, &abs_qp).unwrap());
let cover = BallCover::induce_with(points, &index, &abs_qp).unwrap();
assert_eq!(cover.len(), 30);
```

### Streaming radii

`streaming_radii_chunked_indexed` computes induced radii over globally indexed
points against reference chunks, skipping each point's own index:

```rust
use ballml::{induced_radii, streaming_radii_chunked_indexed};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points = vec![0.0_f64, 1.0, 3.0, 7.0];
let chunks: &[&[f64]] = &[&points[..2], &points[2..]];
let offsets = [0_usize, 2];
let indexed: Vec<_> = points.iter().copied().enumerate().collect();
let streamed: Vec<f64> = streaming_radii_chunked_indexed(indexed, chunks, &offsets, &abs_qp)
    .map(|r| r.unwrap())
    .collect();
assert_eq!(streamed, induced_radii(&points, &abs_qp).unwrap());
```

## Select candidates

```rust
use ballml::{BallCover, Boundary};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }
let cover = BallCover::induce(vec![0.0, 7.0, 10.0], &abs_qp).unwrap();

let global = cover.global_candidates(&6.0, &abs_qp); // all points
let local = cover.local_candidates(&6.0, &abs_qp, Boundary::Exclude); // containing balls
```

Each candidate contains `index`, `point`, and `quasipseudometric` (the query-to-point value).

For multiple queries, `global_candidates_batch` and `local_candidates_batch` return one candidate list per query in input order; `predict_batch` on models and ensembles returns one prediction per query. With the `parallel` feature, `global_candidates_batch_parallel`, `local_candidates_batch_parallel`, and `predict_batch_parallel` compute the same results across scoped worker threads.

## Weight candidates

```rust
use ballml::{global_candidates, weight_candidates, InverseDistanceWeighting};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }
let points = [0.0, 2.0, 4.0];
let candidates = global_candidates(&1.0, &points, &abs_qp);
let weighted = weight_candidates(&1.0, candidates, &InverseDistanceWeighting::default()).unwrap();

for w in &weighted {
    println!("index={} weight={:.3}", w.candidate.index, w.weight);
}
```

`weight_candidates` validates convex-combination weights and returns `WeightingError` on invalid output.

## Predict with labeled data

`LabeledBallCover<T, Y>` combines a cover and targets.

```rust
use ballml::{Boundary, InverseDistanceWeighting, LabeledBallCover};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let model = LabeledBallCover::induce(
    vec![0.0, 7.0, 10.0],
    vec![0.0, 7.0, 100.0],
    &abs_qp,
).unwrap();

let local = model
    .predict_local(&6.0, &abs_qp, &InverseDistanceWeighting::default(), Boundary::Exclude)
    .unwrap();
let global = model
    .predict_global(&6.0, &abs_qp, &InverseDistanceWeighting::default())
    .unwrap();
```

Return type is `Result<Option<Y>, WeightingError>`:

- `Ok(Some(y))` — mixed prediction
- `Ok(None)` — no local candidates / cannot mix
- `Err(...)` — invalid weights

## Custom weighting

Implement `Weighting<T>`:

```rust
use ballml::{Candidate, Weighting};

struct Uniform;

impl<T> Weighting<T> for Uniform {
    fn weights(&self, _query: &T, candidates: &[Candidate<'_, T>]) -> Vec<f64> {
        let w = 1.0 / candidates.len() as f64;
        vec![w; candidates.len()]
    }
}
```

The implementation must return convex-combination weights (finite, >= 0, sum = 1).

## Custom target mixing

Implement `WeightedMix` for your target type:

```rust
use ballml::WeightedMix;

#[derive(Debug, Clone, PartialEq)]
struct Scalar(f64);

impl WeightedMix for Scalar {
    fn weighted_mix(items: &[(f64, &Self)]) -> Option<Self> {
        let total: f64 = items.iter().map(|(w, _)| *w).sum();
        if total == 0.0 { return None; }
        Some(Scalar(items.iter().map(|(w, v)| *w * v.0).sum::<f64>() / total))
    }
}
```

Built-ins: `f64` and `Vec<f64>`.

## Regressors and classifiers

`BallCoverRegressor<T, Y>` and `BallCoverClassifier<T, L>` combine a labeled
cover, a `Box<dyn Weighting<T>>`, and a `PredictionMode`:

```rust
use ballml::{
    BallCoverClassifier, BallCoverRegressor, Boundary, InverseDistanceWeighting, PredictionMode,
};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points = vec![0.0, 1.0, 10.0];
let targets = vec![0.0, 1.0, 100.0];
let regressor = BallCoverRegressor::new(
    points.clone(),
    targets,
    &abs_qp,
    InverseDistanceWeighting::default(),
    PredictionMode::Local(Boundary::Exclude),
).unwrap();
assert_eq!(regressor.predict(&0.5, &abs_qp), Ok(Some(0.5)));

let classifier = BallCoverClassifier::new(
    points,
    vec!["near", "near", "far"],
    &abs_qp,
    InverseDistanceWeighting::default(),
    PredictionMode::Global,
).unwrap();
let pred = classifier.predict(&0.5, &abs_qp).unwrap().unwrap();
assert_eq!(pred.label, "near");
assert!((pred.probabilities.iter().map(|(_, p)| *p).sum::<f64>() - 1.0).abs() < 1e-12);
```

## Synthetic data and evaluation

The `data` module provides deterministic generators (`linspace`,
`noisy_linear_1d`, `two_cluster_2d`). The `eval` module computes
`regression_metrics` (MSE, MAE, RMSE) and `classification_accuracy`:

```rust
use ballml::{classification_accuracy, data::noisy_linear_1d, regression_metrics};

let (_, targets) = noisy_linear_1d(5, 2.0, 1.0, 0.0, 42);
let truth: Vec<f64> = (0..5).map(|i| 1.0 + 0.5 * i as f64).collect();
let metrics = regression_metrics(&targets, &truth).unwrap();
assert!(metrics.rmse >= 0.0);
assert_eq!(classification_accuracy(&["a", "b"], &["a", "a"]), Ok(0.5));
```

## Serialization strategy

A fitted model consists of data we can serialize (`points`, induced `radii`,
`targets`/`labels`, `PredictionMode`, and the weighting configuration) plus the
shared quasipseudometric, which is a function supplied at inference time. To
persist a model without adding a serialization dependency, store those fields
and reconstruct via the `from_parts` constructors:

```rust
use ballml::{BallCover, BallCoverRegressor, InverseDistanceWeighting, PredictionMode};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let cover = BallCover::from_parts(vec![0.0_f64, 10.0], vec![10.0, 10.0]).unwrap();
let model = BallCoverRegressor::from_parts(
    cover,
    vec![0.0_f64, 10.0],
    InverseDistanceWeighting::default(),
    PredictionMode::Global,
).unwrap();
assert_eq!(model.predict(&2.0, &abs_qp), Ok(Some(2.0)));
```

`BallCoverClassifier::from_parts` and `LabeledBallCover::from_parts` work the
same way. Full `serde` integration can be added behind a feature flag once the
public API stabilizes.

## Noisy targets and reliability weighting

`NoisyTarget` implements `WeightedMix` (mean mixed linearly, variance mixed
quadratically under independence) and `VarianceWeighting` reweights candidates
by `1 / variance` before normalizing to a convex combination:

```rust
use ballml::{
    NoisyTarget, VarianceWeighting, WeightedMix, InverseDistanceWeighting,
};

let a = NoisyTarget::new(2.0, 1.0).unwrap();
let b = NoisyTarget::new(6.0, 4.0).unwrap();
let mixed = NoisyTarget::weighted_mix(&[(0.75, &a), (0.25, &b)]).unwrap();
assert!((mixed.variance - 0.8125).abs() < 1e-12);

let weighting = VarianceWeighting::new(
    InverseDistanceWeighting::default(),
    vec![1.0, 4.0],
).unwrap();
assert_eq!(weighting.variances(), &[1.0, 4.0]);
```

## Heterogeneous records

`HeterogeneousQp` combines normalized numeric, categorical, and text features
with convex feature weights. Domain violations return `f64::NAN`:

```rust
use ballml::{FeatureSpec, FeatureValue, HeterogeneousQp, Quasipseudometric};

let qp = HeterogeneousQp::new(
    vec![
        FeatureSpec::Numeric { scale: 10.0 },
        FeatureSpec::Categorical { mismatch: 1.0 },
        FeatureSpec::Text { scale: 4.0 },
    ],
    vec![0.5, 0.3, 0.2],
).unwrap();
let a = vec![
    FeatureValue::numeric(0.0),
    FeatureValue::categorical("red"),
    FeatureValue::text("cat"),
];
let b = vec![
    FeatureValue::numeric(5.0),
    FeatureValue::categorical("blue"),
    FeatureValue::text("car"),
];
assert!((qp.value(&a, &b) - 0.6).abs() < 1e-12);
```

## Diagnostics

`qp_diagnostics` estimates the relaxed triangle constant `K` and reports
reflexivity, symmetry, asymmetry, and degenerate pairs on a sample.
`cover_diagnostics` reports induced radii, directed neighborhoods, and
reaching ordered ball pairs:

```rust
use ballml::{
    cover_diagnostics, qp_diagnostics, BallCover, Boundary, Direction, IntersectionRule,
};

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let points = vec![0_i64, 3_i64, 10_i64];
let qp_report = qp_diagnostics(&points, &abs_qp).unwrap();
assert_eq!(qp_report.relaxed_triangle_constant, 1.0);
assert_eq!(qp_report.degenerate_pairs, 0);

let cover = BallCover::induce(points, &abs_qp).unwrap();
let report = cover_diagnostics(
    &cover,
    &abs_qp,
    Direction::Forward,
    Boundary::Include,
    IntersectionRule::Forward,
).unwrap();
assert_eq!(report.points, 3);
```

See [Robustness and diagnostics](concepts/robustness-and-diagnostics.md) for
the domain-validation and variance-propagation rules.

## Learning and ensembles

`DissimilarityPair` supplies labeled forward dissimilarities for fitting
parameters. `learn_feature_weights` / `WeightedL1Qp::from_pairs` return convex
feature weights; `learn_lp_power` fits an `L^p` exponent. `BallCoverEnsemble`
combines multiple resampled `BallCoverRegressor` members with convex member
weights:

```rust
use ballml::{
    BallCoverEnsemble, BallCoverRegressor, DissimilarityPair, EnsembleConfig,
    FeatureWeightConfig, InverseDistanceWeighting, PredictionMode,
    Sampling, WeightedL1Qp,
};

let pairs = vec![
    DissimilarityPair { a: vec![1.0, 0.0], b: vec![0.0, 0.0], target: 0.25 },
    DissimilarityPair { a: vec![0.0, 1.0], b: vec![0.0, 0.0], target: 0.75 },
];
let qp = WeightedL1Qp::from_pairs(&pairs, FeatureWeightConfig::default()).unwrap();
assert!((qp.weights().iter().sum::<f64>() - 1.0).abs() < 1e-12);

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
let targets = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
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
        members: 4,
        sample_size: Some(4),
        sampling: Sampling::Bootstrap,
        seed: 7,
    },
).unwrap();
assert!(ensemble.predict(&2.0, &abs_qp).unwrap().is_some());
```

With the optional `parallel` Cargo feature, `parallel_induced_radii`,
`BallCover::induce_parallel`, `DistanceMatrix::build_parallel`, and the
`*_batch_parallel` query methods perform brute-force evaluation across scoped
worker threads. See
[Learning quasipseudometrics and ensembles](concepts/learning-and-ensembles.md)
and [Indexing, streaming, and batch queries](concepts/indexing-and-streaming.md).

## Error types

Errors are separated by concern:

| Type | Raised by |
|---|---|
| `BallError` | `Ball::new`, `Ball::induced`, `induce_balls`, `induced_radii`, `induced_radius_at`, `RadiusIndex::induced_radii`, `BallCover::from_parts` |
| `LabeledCoverError` | `LabeledBallCover::induce` / `from_parts`, model constructors (wraps `BallError` via `Induction`) |
| `ParameterError` | `LpQp::new`, `WeightedL1Qp::new`, `HeterogeneousQp::new` / `uniform`, `NoisyTarget::new`, `VarianceWeighting::new`, `PivotIndex::build` |
| `WeightingError` | `weight_candidates`, `predict_global`, `predict_local`, model `predict`, `BallCoverEnsemble::set_member_weights` / `predict` |
| `EvalError` | `regression_metrics`, `classification_accuracy`, `qp_diagnostics`, `cover_diagnostics` |
| `LearningError` | `learn_feature_weights`, `learn_lp_power`, `WeightedL1Qp::from_pairs`, `BallCoverEnsemble::fit` |

```rust
use ballml::{Ball, BallError, LabeledBallCover, LabeledCoverError};

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let center = 0_i64;
assert_eq!(Ball::new(&center, -1.0), Err(BallError::NegativeRadius { radius: -1.0 }));

let err = LabeledBallCover::induce(vec![0_i64, 1_i64], vec![0.0], &abs_qp).unwrap_err();
assert_eq!(err, LabeledCoverError::LengthMismatch { points: 2, targets: 1 });
```
