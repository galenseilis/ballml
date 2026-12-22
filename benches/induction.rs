//! Dependency-free microbenchmarks for radius induction and prediction.
//!
//! Run with `cargo bench`. Each benchmark repeats an operation and prints the
//! mean wall-clock duration per call; numbers are indicative rather than
//! statistically rigorous.

use ballml::{
    data::linspace, induced_radii, BallCover, BallCoverRegressor, Boundary, DistanceMatrix,
    EuclideanQp, InverseDistanceWeighting, PredictionMode,
};
use std::hint::black_box;
use std::time::Instant;

fn grid_2d(side: usize) -> Vec<[f64; 2]> {
    let xs = linspace(0.0, 1.0, side);
    xs.iter()
        .flat_map(|&x| xs.iter().map(move |&y| [x, y]))
        .collect()
}

fn bench<F, R>(name: &str, iterations: usize, mut op: F)
where
    F: FnMut() -> R,
{
    // Warm up once, then time `iterations` calls.
    black_box(op());
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(op());
    }
    let elapsed = start.elapsed();
    println!(
        "{name:<48} {:>8.1} µs/op  ({iterations} iters)",
        elapsed.as_secs_f64() * 1e6 / iterations as f64
    );
}

fn main() {
    let small = grid_2d(8); // 64 points
    let medium = grid_2d(12); // 144 points

    println!("-- radius induction (EuclideanQp, forward) --");
    bench("induced_radii n=64 (brute force)", 20, || {
        induced_radii(black_box(&small), &EuclideanQp)
    });
    bench("induced_radii n=144 (brute force)", 5, || {
        induced_radii(black_box(&medium), &EuclideanQp)
    });
    bench("BallCover::induce n=144", 5, || {
        BallCover::induce(black_box(medium.clone()), &EuclideanQp)
    });

    println!("-- cached pairwise values (DistanceMatrix) --");
    let matrix = DistanceMatrix::build(medium.clone(), &EuclideanQp);
    bench("DistanceMatrix::build n=144", 5, || {
        DistanceMatrix::build(black_box(medium.clone()), &EuclideanQp)
    });
    bench("BallCover::from_matrix n=144 (no qp calls)", 200, || {
        BallCover::from_matrix(black_box(matrix.clone()), &EuclideanQp)
    });

    println!("-- prediction over a 1D cover (n=64) --");
    let points = linspace(0.0, 10.0, 64);
    let targets: Vec<f64> = points.iter().map(|x| x.sin() + 0.1 * x).collect();
    let global = BallCoverRegressor::new(
        points.clone(),
        targets.clone(),
        &|a: &f64, b: &f64| (a - b).abs(),
        InverseDistanceWeighting::default(),
        PredictionMode::Global,
    )
    .unwrap();
    let local = BallCoverRegressor::new(
        points,
        targets,
        &|a: &f64, b: &f64| (a - b).abs(),
        InverseDistanceWeighting::default(),
        PredictionMode::Local(Boundary::Exclude),
    )
    .unwrap();
    let query = 3.25_f64;
    bench("regressor global predict (n=64)", 200, || {
        global.predict(black_box(&query), &|a: &f64, b: &f64| (a - b).abs())
    });
    bench("regressor local predict (n=64)", 200, || {
        local.predict(black_box(&query), &|a: &f64, b: &f64| (a - b).abs())
    });
}
