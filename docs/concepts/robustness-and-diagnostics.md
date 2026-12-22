# Robustness and diagnostics

`ballml` does not force every quasipseudometric to be a true metric, nor does it
require every target to be a clean scalar. This page covers observation-error
handling, heterogeneous domains, and empirical diagnostics for both the
quasipseudometric and the induced cover.

## Noisy targets and reliability

A `NoisyTarget` pairs a target value with a finite, non-negative observation
variance. Under a convex combination of independent observations with weights
`w_i`, `WeightedMix` propagates the mean and variance as:

```text
value    = sum_i w_i * value_i
variance = sum_i w_i^2 * variance_i
```

```rust
use ballml::{NoisyTarget, WeightedMix};

let a = NoisyTarget::new(2.0, 1.0).unwrap();
let b = NoisyTarget::new(6.0, 4.0).unwrap();
let mixed = NoisyTarget::weighted_mix(&[(0.75, &a), (0.25, &b)]).unwrap();
assert!((mixed.value - 3.0).abs() < 1e-12);
assert!((mixed.variance - 0.8125).abs() < 1e-12);
```

`VarianceWeighting` decorates any `Weighting<T>` and reweights candidates by
their precision `1 / variance` before renormalizing to a convex combination.
Zero-variance observations are treated as infinitely precise among candidates
that the base weighting did not already exclude:

```rust
use ballml::{
    BallCoverRegressor, InverseDistanceWeighting, NoisyTarget, PredictionMode,
    VarianceWeighting,
};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let points = vec![0.0_f64, 1.0, 2.0];
let targets = vec![
    NoisyTarget::new(0.0, 0.01).unwrap(),
    NoisyTarget::new(1.0, 0.25).unwrap(),
    NoisyTarget::new(4.0, 4.0).unwrap(),
];
let variances: Vec<f64> = targets.iter().map(|t| t.variance).collect();
let weighting = VarianceWeighting::new(InverseDistanceWeighting::default(), variances).unwrap();
let model = BallCoverRegressor::new(
    points,
    targets,
    &abs_qp,
    weighting,
    PredictionMode::Global,
).unwrap();

let pred = model.predict(&0.5, &abs_qp).unwrap().unwrap();
assert!(pred.variance > 0.0);
```

## Heterogeneous domains

`HeterogeneousQp` compares records made of `FeatureValue` variants
(`Numeric`, `Categorical`, `Text`). Each position has a `FeatureSpec` with a
normalization scale (or mismatch cost), and the per-feature coefficients are
convex-combination weights summing to 1:

```rust
use ballml::{
    BallCoverClassifier, FeatureSpec, FeatureValue, HeterogeneousQp,
    InverseDistanceWeighting, PredictionMode,
};

let qp = HeterogeneousQp::new(
    vec![
        FeatureSpec::Numeric { scale: 4.0 },
        FeatureSpec::Categorical { mismatch: 1.0 },
        FeatureSpec::Text { scale: 5.0 },
    ],
    vec![0.6, 0.3, 0.1],
).unwrap();

let records = vec![
    vec![FeatureValue::numeric(0.5), FeatureValue::categorical("red"), FeatureValue::text("cat")],
    vec![FeatureValue::numeric(5.0), FeatureValue::categorical("blue"), FeatureValue::text("car")],
];
let labels = vec!["warm", "cool"];
let model = BallCoverClassifier::new(
    records.clone(),
    labels,
    &qp,
    InverseDistanceWeighting::default(),
    PredictionMode::Global,
).unwrap();
assert_eq!(model.predict(&records[0], &qp).unwrap().unwrap().label, "warm");
```

Invalid parameters (non-positive scales, negative mismatch costs, or
non-convex weights) are rejected with `ParameterError`. Domain violations at
query time—wrong field count, mismatched variant, or non-finite numeric
value—produce `f64::NAN`, which weighting rejects with `WeightingError` rather
than silently treating incompatible records as close.

## Empirical diagnostics

`qp_diagnostics` inspects a finite sample and reports reflexivity, symmetry,
maximum asymmetry, degenerate (non-positive) forward pairs, and the smallest
observed `K` for the relaxed triangle inequality
`d(x, z) <= K * (d(x, y) + d(y, z))`. The triple scan is `O(n^3)`, so use a
representative sample.

`cover_diagnostics` reports induced radii, the directed neighbor graph of
which balls contain each point, and the number of reaching ordered ball pairs
under a chosen `Direction`, `Boundary`, and `IntersectionRule`.

```rust
use ballml::{
    cover_diagnostics, qp_diagnostics, BallCover, Boundary, Direction, IntersectionRule,
};

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let points = vec![0_i64, 3_i64, 10_i64];
let qp_report = qp_diagnostics(&points, &abs_qp).unwrap();
assert!(qp_report.reflexive);
assert!(qp_report.symmetric);
assert_eq!(qp_report.relaxed_triangle_constant, 1.0);

let cover = BallCover::induce(points, &abs_qp).unwrap();
let report = cover_diagnostics(
    &cover,
    &abs_qp,
    Direction::Forward,
    Boundary::Include,
    IntersectionRule::Forward,
).unwrap();
assert_eq!(report.points, 3);
assert_eq!(report.radii.len(), 3);
```
