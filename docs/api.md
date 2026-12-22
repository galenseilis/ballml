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

## Select candidates

```rust
use ballml::{BallCover, Boundary};

fn abs_qp(a: &f64, b: &f64) -> f64 { (a - b).abs() }
let cover = BallCover::induce(vec![0.0, 7.0, 10.0], &abs_qp).unwrap();

let global = cover.global_candidates(&6.0, &abs_qp); // all points
let local = cover.local_candidates(&6.0, &abs_qp, Boundary::Exclude); // containing balls
```

Each candidate contains `index`, `point`, and `quasipseudometric` (the query-to-point value).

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
