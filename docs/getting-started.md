# Getting started

## Prerequisites

- A Rust toolchain (`cargo`, `rustc`). The crate currently uses edition 2021.
- Python is only needed if you want to build this documentation site with Zensical.

## Clone and test

```bash
git clone https://github.com/galenseilis/ballml.git
cd ballml
cargo test
cargo test --features parallel
```

The test suite includes unit tests and a crate-level doctest. Enable the
`parallel` Cargo feature to also test scoped-thread radius and distance-matrix
induction.

## Run the examples

The repository includes runnable examples that print diagnostics and write SVG plots to `examples/output/` (gitignored).

```bash
cargo run --example local_vs_global
cargo run --example induced_balls_2d
cargo run --example regression_and_classification
cargo run --example noisy_and_heterogeneous
cargo run --example learning_and_ensembles
```

See [Examples](examples.md) for what each example demonstrates, and run
`cargo bench` for dependency-free microbenchmarks. CI checks formatting,
clippy, tests, rustdoc, and all examples on Rust changes.

## Build API docs (rustdoc)

```bash
cargo doc --open
```

## Build this documentation site

This documentation is written for [Zensical](https://zensical.org/).

```bash
python -m venv .venv
source .venv/bin/activate
pip install zensical
zensical serve
```

Then open `http://localhost:8000`.

To build static files:

```bash
zensical build
```

The generated site is written to `site/` (configured in `zensical.toml`).

## Current project layout

```text
.
├── Cargo.toml
├── src/
│   ├── lib.rs          # crate docs and flat public re-exports
│   ├── ball.rs         # Ball, Boundary, nearest neighbor, radius induction
│   ├── cover.rs        # BallCover
│   ├── data.rs         # deterministic synthetic datasets
│   ├── direction.rs    # Direction and IntersectionRule
│   ├── ensemble.rs     # BallCoverEnsemble, EnsembleConfig, Sampling
│   ├── error.rs        # separated error types
│   ├── eval.rs         # regression and classification metrics
│   ├── heterogeneous.rs  # FeatureValue, FeatureSpec, HeterogeneousQp
│   ├── index.rs        # RadiusIndex, BruteForceIndex, DistanceMatrix, parallel helpers
│   ├── learn.rs        # DissimilarityPair, parameter learners, WeightedL1Qp
│   ├── model.rs        # BallCoverRegressor, BallCoverClassifier, PredictionMode
│   ├── noisy.rs        # NoisyTarget and VarianceWeighting
│   ├── diagnostics.rs  # qp_diagnostics and cover_diagnostics
│   ├── predict.rs      # WeightedMix and LabeledBallCover
│   ├── quasipseudometric.rs  # Quasipseudometric trait and built-in implementations
│   └── weight.rs       # candidates, Weighting, InverseDistanceWeighting
├── examples/           # runnable examples (plots go to examples/output/)
├── benches/            # dependency-free induction/prediction benchmarks
├── docs/               # Zensical documentation
├── zensical.toml       # docs site configuration
├── .github/workflows/  # Rust CI and GitHub Pages docs deployment
├── idea.md             # design notes / working ideas
└── notes.txt           # reference links
```
