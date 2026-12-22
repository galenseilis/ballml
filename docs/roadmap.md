# Roadmap

This roadmap reflects the current repository state and the design notes in `idea.md`.

## Current state

Implemented (Rust prototype):

- Quasipseudometric trait (`Fn(&T,&T)->f64` supported) plus built-ins (`EuclideanQp`, `ManhattanQp`, `LpQp`, `DiscreteQp`, `HammingQp`)
- Borrowed-center `Ball` with explicit or induced radius
- Nearest-neighbor search and radius induction (brute force, pluggable via `RadiusIndex`)
- Ball cover induction for datasets
- Global and local candidate selection
- Pluggable convex-combination weighting (`InverseDistanceWeighting` default)
- Generic target mixing (`WeightedMix` for `f64`, `Vec<f64>`)
- Labeled local/global prediction (`LabeledBallCover`)
- Separated error types (`BallError`, `LabeledCoverError`, `ParameterError`, `WeightingError`)
- Modular Rust source layout with flat root re-exports
- Runnable examples with SVG plots
- Rust tests, crate-level doctest, and CI

Not implemented yet:

- classification/regression model APIs
- metric/quasipseudometric learning
- missing/erroneous data handling
- indexing beyond brute force
- parallelism, GPU, out-of-core
- stable public API / packaging

## Phase 0 — Foundation (complete)

- [x] Rust-first crate scaffold
- [x] Core ball/quasipseudometric primitives
- [x] Local/global candidate selection
- [x] Convex-combination weighting validation
- [x] Basic labeled prediction
- [x] Runnable examples and docs
- [x] Split `src/lib.rs` into modules (`ball`, `quasipseudometric`, `cover`, `weight`, `predict`, `index`, `error`)
- [x] Improve error types (`BallError`, `LabeledCoverError`, `ParameterError`, `WeightingError`)
- [x] Add CI (fmt, clippy, test, docs, examples)

## Phase 1 — Core geometry and indexing (in progress)

- [x] Named built-in quasipseudometrics (L1/L2/Lp, discrete, string-oriented)
- [ ] Efficient nearest-neighbor / radius induction (avoid unnecessary recomputation)
- [x] Brute-force index API with trait abstraction (`RadiusIndex` / `BruteForceIndex`)
- [ ] Explicit handling for asymmetric quasipseudometrics in neighbor/intersection queries
- [ ] Benchmarks for induction and query cost

## Phase 2 — Usable prediction models

- [ ] `BallCoverRegressor`-style API (scalar/vector targets)
- [ ] `BallCoverClassifier`-style API (class probabilities / labels)
- [ ] Local and global prediction modes as first-class model options
- [ ] Evaluation utilities and small synthetic datasets
- [ ] Model serialization strategy

## Phase 3 — Robustness and richer data

- [ ] Missing-data strategy (missing symbol + quasipseudometric semantics)
- [ ] Observation-error / noisy-target strategy
- [ ] Domain constraints on quasipseudometrics and targets
- [ ] Support for heterogeneous domains (numeric, categorical, strings, graphs)

## Phase 4 — Learning and analysis

- [ ] Learn quasipseudometric parameters from data
- [ ] Diagnostics for induced covers / neighbor graphs / overlap structure
- [ ] Ensemble/random-arrangement models
- [ ] Uncertainty-aware predictions

## Phase 5 — Performance and interoperability

- [ ] Parallel CPU induction/query
- [ ] Smart metric/quasipseudometric indexing
- [ ] Out-of-core workflows
- [ ] GPU acceleration experiments (NVIDIA/AMD)
- [ ] Stable FFI bindings (Python/R) after Rust API stabilizes

## Open design questions

- **Asymmetry policy:** when should APIs use forward, backward, or joint quasipseudometric checks?
- **Empty local region:** should local prediction return `None`, fall back to global, or use a configurable policy?
- **Target semantics:** are targets plain values, distributions, or random-variable objects with explicit mix/compose rules?
- **Weighting defaults:** inverse-distance is the current default; which other built-ins should be first-class?
- **Induction scope:** should induction support streaming/out-of-core datasets and cached neighbor structures?
