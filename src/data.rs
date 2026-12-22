//! Small deterministic synthetic datasets for examples, tests, and evaluation.
//!
//! All generators use a simple internal pseudo-random number generator seeded
//! by the caller so results are reproducible without external dependencies.

/// Returns `n` evenly spaced values from `start` to `stop` (inclusive).
///
/// For `n == 0` returns an empty vector; for `n == 1` returns `[start]`.
pub fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    match n {
        0 => Vec::new(),
        1 => vec![start],
        _ => {
            let step = (stop - start) / (n - 1) as f64;
            (0..n).map(|i| start + i as f64 * step).collect()
        }
    }
}

/// A deterministic SplitMix64-style pseudo-random generator.
///
/// Exposed so callers (for example, ensemble constructors) can reproduce
/// sampling without adding a dependency. `seed == 0` is remapped to a fixed
/// non-zero constant.
#[derive(Debug, Clone)]
pub struct SeededRng(u64);

impl SeededRng {
    /// Creates a generator from `seed`.
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    /// Returns the next pseudo-random `f64` in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        // SplitMix64-style step; keep 53 bits of mantissa.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// Returns a pseudo-random `f64` in `[low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    /// Shuffles a slice in place using Fisher-Yates.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.unit() * (i + 1) as f64) as usize;
            slice.swap(i, j);
        }
    }

    /// Returns `count` indices in `[0, len)` sampled without replacement.
    ///
    /// Clamps `count` to `len` and returns them in ascending order (so the
    /// sampled subset preserves the original dataset order).
    pub fn sample_indices(&mut self, len: usize, count: usize) -> Vec<usize> {
        let count = count.min(len);
        let mut indices: Vec<usize> = (0..len).collect();
        self.shuffle(&mut indices);
        indices.truncate(count);
        indices.sort_unstable();
        indices
    }
}

type Rng = SeededRng;

/// Generates a noisy 1D linear dataset `(points, targets)`.
///
/// Points are evenly spaced on `[0, 1]`; targets are `slope * x + intercept`
/// plus uniform noise in `[-noise_amplitude, noise_amplitude]`.
pub fn noisy_linear_1d(
    n: usize,
    slope: f64,
    intercept: f64,
    noise_amplitude: f64,
    seed: u64,
) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let points = linspace(0.0, 1.0, n);
    let targets = points
        .iter()
        .map(|&x| slope * x + intercept + rng.uniform(-noise_amplitude, noise_amplitude))
        .collect();
    (points, targets)
}

/// Generates two 2D clusters labeled `0` and `1` with a deterministic seed.
///
/// Cluster `0` is centered at `(-separation / 2, 0)` and cluster `1` at
/// `(separation / 2, 0)`; coordinates are perturbed by uniform noise in
/// `[-spread, spread]`. Returns `(points, labels)` with `n_per_cluster` points
/// per cluster.
pub fn two_cluster_2d(
    n_per_cluster: usize,
    separation: f64,
    spread: f64,
    seed: u64,
) -> (Vec<[f64; 2]>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let mut points = Vec::with_capacity(2 * n_per_cluster);
    let mut labels = Vec::with_capacity(2 * n_per_cluster);
    for class in 0..2 {
        let center_x = (class as f64 - 0.5) * separation;
        for _ in 0..n_per_cluster {
            points.push([
                center_x + rng.uniform(-spread, spread),
                rng.uniform(-spread, spread),
            ]);
            labels.push(class);
        }
    }
    (points, labels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_endpoints() {
        assert_eq!(linspace(0.0, 1.0, 0), Vec::<f64>::new());
        assert_eq!(linspace(2.0, 3.0, 1), vec![2.0]);
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn datasets_are_deterministic() {
        let a = noisy_linear_1d(10, 2.0, 1.0, 0.1, 42);
        let b = noisy_linear_1d(10, 2.0, 1.0, 0.1, 42);
        assert_eq!(a, b);
        assert_eq!(a.0.len(), 10);
        assert_eq!(a.1.len(), 10);

        let c = two_cluster_2d(5, 4.0, 0.5, 7);
        let d = two_cluster_2d(5, 4.0, 0.5, 7);
        assert_eq!(c, d);
        assert_eq!(c.0.len(), 10);
        assert_eq!(c.1, vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
    }
}
