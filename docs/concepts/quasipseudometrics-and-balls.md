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

### Asymmetry is preserved

The library uses the **forward** value `d(center, point)`. For asymmetric quasipseudometrics this means a ball is a forward ball, and intersection checks are directional (they use `self`'s quasipseudometric value toward the other center).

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
