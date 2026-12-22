# Weighting

Candidates are turned into predictions by assigning weights and mixing target values.

## Convex-combination requirement

Weights must form a **convex combination**:

- one weight per candidate
- `w_i >= 0`
- finite values
- `sum_i w_i = 1`

There is **no post-normalization** step. If a weighting strategy returns invalid weights, `weight_candidates` returns `WeightingError`.

This requirement is enforced by the library:

```rust
use ballml::{global_candidates, weight_candidates, Candidate, Weighting, WeightingError};

struct Bad;

impl Weighting<i64> for Bad {
    fn weights(&self, _query: &i64, candidates: &[Candidate<'_, i64>]) -> Vec<f64> {
        vec![1.0; candidates.len()] // sums to n, not 1
    }
}

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }
let points = [0_i64, 2_i64];
let candidates = global_candidates(&1_i64, &points, &abs_qp);
let err = weight_candidates(&1_i64, candidates, &Bad).unwrap_err();
assert_eq!(err, WeightingError::NotNormalized { sum: 2.0 });
```

## Weighting trait

```rust
use ballml::Candidate;

pub trait Weighting<T> {
    fn weights(&self, query: &T, candidates: &[Candidate<'_, T>]) -> Vec<f64>;
}
```

The returned vector must be in the same order as `candidates`.

## Built-in: inverse-distance weighting

`InverseDistanceWeighting` is the built-in default strategy.

For candidates with forward quasipseudometric values `d_i = d(query, x_i)`:

```text
w_i = (1 / d_i^p) / sum_j (1 / d_j^p),    p > 0
```

Exact-match rule: if one or more candidates have `d_i == 0`, those candidates receive equal weight `1/m` and all others receive `0`.

```rust
use ballml::{global_candidates, weight_candidates, InverseDistanceWeighting};

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let points = [0_i64, 2_i64, 4_i64];
let query = 1_i64;
let candidates = global_candidates(&query, &points, &abs_qp);
let weighted = weight_candidates(&query, candidates, &InverseDistanceWeighting::default()).unwrap();

let sum: f64 = weighted.iter().map(|w| w.weight).sum();
assert!((sum - 1.0).abs() < 1e-12);
```

`InverseDistanceWeighting::default()` uses `power = 1.0`.

## Mixing targets

Weights are applied to targets through `WeightedMix`:

```rust
pub trait WeightedMix: Sized {
    fn weighted_mix(items: &[(f64, &Self)]) -> Option<Self>;
}
```

Built-in implementations:

- `f64` — weighted mean.
- `Vec<f64>` — elementwise weighted mean (all vectors must have the same length).

This keeps the approximation layer generic: targets can be scalars, vectors, or future random-variable/distribution types. `BallCoverClassifier` aggregates candidate weights per class instead, so its class probabilities also sum to 1 without renormalization.

## Why not the old formula?

An earlier project note proposed:

```text
w_i = 1 - d(u, x_i) / sum(d(u, x_i))
```

This is not a convex combination for `n > 2` (it sums to `n - 1`) and it becomes very flat as the number of candidates grows. The note has been corrected; the library validates convexity instead of silently renormalizing.
