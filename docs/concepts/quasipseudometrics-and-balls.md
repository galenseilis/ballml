# Quasipseudometrics and balls

## Quasipseudometric

`ballml` uses the term **quasipseudometric** for the function that measures how far one point is from another. The API treats it as a forward value:

```text
d(a, b) -> f64
```

It is intentionally **not** called a metric. The implementation does not assume symmetry, the strict triangle inequality, or other metric axioms. The motivating requirement from the project notes is the weaker relaxed-triangle form (quasi-b-pseudometric):

```text
d(x, z) <= K * (d(x, y) + d(y, z))  for some K >= 1
```

In code, a quasipseudometric is any shared implementation of `Quasipseudometric<T>`:

```rust
pub trait Quasipseudometric<T: ?Sized> {
    fn value(&self, a: &T, b: &T) -> f64;
}
```

Closures `Fn(&T, &T) -> f64` implement this trait automatically, so simple cases do not need a custom type:

```rust
fn abs_qp(a: &f64, b: &f64) -> f64 {
    (a - b).abs()
}
```

### Built-in quasipseudometrics

The crate provides named implementations for common domains:

| Type | Domain | Definition |
|---|---|---|
| `EuclideanQp` | `T: AsRef<[f64]>` | `sqrt(sum (a_i - b_i)^2)` |
| `ManhattanQp` | `T: AsRef<[f64]>` | `sum |a_i - b_i|` |
| `LpQp { power }` | `T: AsRef<[f64]>` | `(sum |a_i - b_i|^p)^(1/p)`, `p > 0` |
| `DiscreteQp` | `T: PartialEq` | `0` if equal, `1` otherwise |
| `HammingQp` | `T: AsRef<str>` | number of differing character positions |

The numeric sequence quasipseudometrics zero-pad shorter sequences, so values are well-defined even for unequal lengths. `LpQp::new(power)` returns `ParameterError::InvalidPower` for non-finite or non-positive `power`.

```rust
use ballml::{DiscreteQp, EuclideanQp, HammingQp, LpQp, ManhattanQp, Quasipseudometric};

let a = vec![0.0, 0.0];
let b = vec![3.0, 4.0];
assert_eq!(EuclideanQp.value(&a, &b), 5.0);
assert_eq!(ManhattanQp.value(&a, &b), 7.0);
assert_eq!(LpQp::new(3.0).unwrap().value(&a, &b), 91.0_f64.powf(1.0 / 3.0));
assert_eq!(DiscreteQp.value(&"cat", &"dog"), 1.0);
assert_eq!(HammingQp.value(&"cat", &"car"), 1.0);
```

Custom quasipseudometrics can be closures or structs implementing `Quasipseudometric<T>`.

### Asymmetry is preserved

The default direction is **forward**: `d(center, point)`. For asymmetric quasipseudometrics this means a ball is a forward ball, and intersection checks are directional by default (they use `self`'s forward value toward the other center).

Explicit direction control is available via `Direction` (`Forward` / `Backward`) and `IntersectionRule` (`Forward`, `Backward`, `Both`, `Either`):

```rust
use ballml::{Ball, Boundary, Direction, IntersectionRule, nearest_neighbor_with};

// Directed quasipseudometric: d(a, b) = max(b - a, 0)
let forward = |a: &i64, b: &i64| (*b - *a).max(0) as f64;
let p0 = 0_i64;
let p3 = 3_i64;
let a = Ball::new(&p0, 1.0).unwrap();
let b = Ball::new(&p3, 1.0).unwrap();

// d(0,3)=3 > 2 (forward misses), d(3,0)=0 <= 2 (backward reaches)
assert!(!a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Forward));
assert!(a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Backward));
assert!(a.intersects_with(&b, &forward, Boundary::Include, IntersectionRule::Either));

assert!(a.contains_with(&p3, &forward, Boundary::Include, Direction::Backward));
let candidates = [p3];
let nn = nearest_neighbor_with(&p0, &candidates, &forward, Direction::Backward).unwrap();
assert_eq!(nn.quasipseudometric, 0.0);
```

## Induced balls

A `Ball<'a, T>` is a borrowed center plus a radius:

```rust
pub struct Ball<'a, T> {
    center: &'a T,
    radius: f64,
}
```

The radius is normally **induced from data**, not chosen independently. For a point `x_i` in a dataset, the induced radius is the minimum forward quasipseudometric value to any other point:

```text
r(x_i) = min_{j != i} d(x_i, x_j)
```

This corresponds to the largest region around `x_i` whose interior contains no other dataset point (under the chosen boundary policy).

```rust
use ballml::{induce_balls, nearest_neighbor, Ball};

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let points = [0_i64, 7_i64, 10_i64];
let nn = nearest_neighbor(&points[0], &points[1..], &abs_qp).unwrap();
assert_eq!(nn.index, 0);      // index in candidates slice
assert_eq!(*nn.point, 7_i64);  // nearest neighbor
assert_eq!(nn.quasipseudometric, 7.0); // induced radius

let balls = induce_balls(&points, &abs_qp).unwrap();
assert_eq!(balls[0].radius(), 7.0);
```

The center is borrowed (`&T`) so the original datapoint can still be used elsewhere at runtime.

## Boundary policy

Open vs. closed boundaries are explicit via `Boundary`:

- `Boundary::Exclude` — strict (`<`), boundary does not count.
- `Boundary::Include` — closed (`<=`), boundary counts.

```rust
use ballml::{Ball, Boundary};

fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }

let center = 0_i64;
let ball = Ball::new(&center, 5.0).unwrap();

assert!(ball.contains(&5_i64, &abs_qp, Boundary::Include));
assert!(!ball.contains(&5_i64, &abs_qp, Boundary::Exclude));
```

The same policy is used for ball intersection:

```rust
# use ballml::{Ball, Boundary};
# fn abs_qp(a: &i64, b: &i64) -> f64 { (*a - *b).abs() as f64 }
# let a = 0_i64; let b = 10_i64;
# let ba = Ball::new(&a, 5.0).unwrap();
# let bb = Ball::new(&b, 5.0).unwrap();
assert!(ba.intersects(&bb, &abs_qp, Boundary::Include));  // touching
assert!(!ba.intersects(&bb, &abs_qp, Boundary::Exclude)); // disjoint by open rule
```

## Raw values and separation

`Ball::quasipseudometric_to` returns the raw forward value `d(center, point)`.

`Ball::separation_to_point` returns `max(d(center, point) - radius, 0.0)`. The clamp to `0.0` is a numerical-stability guard for unstable quasipseudometric implementations that may produce small negative values; it is not intended to discard meaningful quasipseudometric information.
