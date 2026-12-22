# Local and global approximation

`ballml` is aimed at instance-based approximation of random fields/targets over a quasipseudometric space.

For each datapoint we know its point `x_i` and an associated target/random variable value `y_i`. A query point `u` is predicted by mixing target values from selected candidates.

## Ball cover

A `BallCover<T>` stores points and their induced radii:

```rust
use ballml::BallCover;

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let cover = BallCover::induce(vec![0.0, 7.0, 10.0], &abs_qp).unwrap();
assert_eq!(cover.radii(), &[7.0, 3.0, 3.0]);
```

Each ball borrows its center from the cover, so the dataset remains owned by `BallCover` while balls are lightweight views.

### Radius induction strategies

`BallCover::induce` uses `BruteForceIndex` by default (`O(n^2)` quasipseudometric evaluations for arbitrary forward quasipseudometrics). To supply a specialized strategy, implement `RadiusIndex<T>` and pass it to `BallCover::induce_with`:

```rust
use ballml::{BallCover, BruteForceIndex};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }

let cover = BallCover::induce_with(
    vec![0.0, 7.0, 10.0],
    &BruteForceIndex,
    &abs_qp,
).unwrap();
assert_eq!(cover.radii(), &[7.0, 3.0, 3.0]);
```

## Candidates

A `Candidate` is a point selected for prediction:

- `index` — source dataset index
- `point` — borrowed reference to the point
- `quasipseudometric` — forward value `d(query, point)`

There are two built-in selection modes.

### Global approximation

Global approximation uses **all points** as candidates:

```rust
# use ballml::BallCover;
# fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }
# let cover = BallCover::induce(vec![0.0, 7.0, 10.0], &abs_qp).unwrap();
let global = cover.global_candidates(&6.0, &abs_qp);
assert_eq!(global.len(), 3);
```

### Local approximation

Local approximation uses points whose **induced balls contain the query** (using the chosen boundary policy):

```rust
# use ballml::{BallCover, Boundary};
# fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }
# let cover = BallCover::induce(vec![0.0, 7.0, 10.0], &abs_qp).unwrap();
let local = cover.local_candidates(&6.0, &abs_qp, Boundary::Exclude);
let indices: Vec<usize> = local.iter().map(|c| c.index).collect();
assert_eq!(indices, vec![0, 1]);
```

For query `6.0`:

- ball around `0.0` has radius `7.0` and contains `6.0`
- ball around `7.0` has radius `3.0` and contains `6.0`
- ball around `10.0` has radius `3.0` does **not** contain `6.0`

So local prediction can ignore distant/outlier points that global prediction would include.

## Local vs global example

The plot below is produced by `cargo run --example local_vs_global`.

- Blue: global approximation (all points)
- Red: local approximation (induced balls, open boundary)
- Black points: training samples, including an outlier at `(10, 100)`

![Local vs global approximation](../assets/local_vs_global.svg)

The local curve stays near the nearby data around `x=6`, while global is still influenced by the outlier because it uses every point.

## Prediction API

`LabeledBallCover<T, Y>` pairs a `BallCover<T>` with targets and mixes selected targets through `WeightedMix`:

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
    .unwrap()
    .unwrap();

let global = model
    .predict_global(&6.0, &abs_qp, &InverseDistanceWeighting::default())
    .unwrap()
    .unwrap();

assert!(local < global);
```

`predict_*` returns `Result<Option<Y>, WeightingError>`:

- `Ok(Some(y))` — prediction produced.
- `Ok(None)` — no candidates selected, or the `WeightedMix` impl could not mix.
- `Err(WeightingError)` — weighting strategy returned invalid/non-convex weights.

## High-level models and prediction modes

`BallCoverRegressor` and `BallCoverClassifier` bundle a labeled cover, a
`Weighting<T>` strategy, and a `PredictionMode`:

- `PredictionMode::Global` — use all points.
- `PredictionMode::Local(Boundary)` — use points whose induced balls contain the query.

Regressors mix scalar or vector targets via `WeightedMix`. Classifiers sum
candidate weights by class; because the weights form a convex combination, the
resulting class probabilities already sum to 1 (no post-normalization) and ties
are broken deterministically by first candidate appearance.

```rust
use ballml::{
    BallCoverClassifier, Boundary, InverseDistanceWeighting, PredictionMode,
};

let points = vec![0.0_f64, 1.0, 10.0];
let labels = vec!["near", "near", "far"];
let model = BallCoverClassifier::new(
    points,
    labels,
    &|a: &f64, b: &f64| (a - b).abs(),
    InverseDistanceWeighting::default(),
    PredictionMode::Local(Boundary::Exclude),
).unwrap();

let pred = model.predict(&0.5, &|a: &f64, b: &f64| (a - b).abs()).unwrap().unwrap();
assert_eq!(pred.label, "near");
assert_eq!(pred.probabilities, vec![("near", 1.0)]);
```

## Caching pairwise evaluations

`DistanceMatrix::build` evaluates the forward quasipseudometric for every
ordered pair once and stores the values. Pass it to `BallCover::from_matrix` to
induce radii with zero additional quasipseudometric calls, or call
`matrix.nearest_neighbor(i)` / `matrix.value(i, j)` directly. This is useful
when the same dataset is reused across multiple radius policies or experiments.
