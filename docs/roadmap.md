# Roadmap

This roadmap reflects the current repository state and the design notes in `idea.md`.

## Current state

Implemented (Rust prototype):

- Quasipseudometric trait (`Fn(&T,&T)->f64` supported) plus built-ins (`EuclideanQp`, `ManhattanQp`, `LpQp`, `DiscreteQp`, `HammingQp`)
- Borrowed-center `Ball` with explicit or induced radius and explicit `Direction`/`IntersectionRule` handling for asymmetric quasipseudometrics
- Nearest-neighbor search and radius induction (brute force, pluggable via `RadiusIndex`, cached via `DistanceMatrix`)
- Ball cover induction for datasets
- Global and local candidate selection
- Pluggable convex-combination weighting (`InverseDistanceWeighting` default)
- Generic target mixing (`WeightedMix` for `f64`, `Vec<f64>`)
- Labeled local/global prediction (`LabeledBallCover`), `BallCoverRegressor`, `BallCoverClassifier`, and `PredictionMode`
- Observation-error propagation (`NoisyTarget`) and variance-aware convex weighting (`VarianceWeighting`)
- Heterogeneous records (`FeatureValue`, `FeatureSpec`, `HeterogeneousQp`) with domain validation
- Empirical diagnostics for quasipseudometric properties and induced cover overlap (`qp_diagnostics`, `cover_diagnostics`)
- Quasipseudometric parameter learning (`learn_feature_weights`, `learn_lp_power`, `WeightedL1Qp`)
- Deterministic subsample/bootstrap ensembles (`BallCoverEnsemble`, `SeededRng`)
- Optional CPU-parallel brute-force induction and batch queries (`parallel` feature)
- Pivot-based pruning index under an asserted relaxed triangle constant (`PivotIndex`)
- Streaming/out-of-core radius primitives (`streaming_radius`, `streaming_radii_chunked`, `streaming_radii_chunked_indexed`)
- Batch global/local candidate selection and model `predict_batch`
- Deterministic synthetic datasets (`data`) and evaluation metrics (`eval`)
- `from_parts` reconstruction for serialized cover/model state
- Separated error types (`BallError`, `LabeledCoverError`, `ParameterError`, `WeightingError`, `EvalError`, `LearningError`)
- Modular Rust source layout with flat root re-exports
- Runnable examples with SVG plots and dependency-free benchmarks
- Rust tests, crate-level doctest, and CI

Not implemented yet:

- missing/erroneous data handling (under design)
- full out-of-core model workflows (chunked cover induction and prediction from disk)
- GPU acceleration experiments (NVIDIA/AMD)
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

## Phase 1 — Core geometry and indexing (complete)

- [x] Named built-in quasipseudometrics (L1/L2/Lp, discrete, string-oriented)
- [x] Efficient nearest-neighbor / radius induction (cached `DistanceMatrix`, `BallCover::from_matrix`)
- [x] Brute-force index API with trait abstraction (`RadiusIndex` / `BruteForceIndex`)
- [x] Explicit handling for asymmetric quasipseudometrics (`Direction`, `IntersectionRule`, `nearest_neighbor_with`)
- [x] Benchmarks for induction and query cost (`benches/induction.rs`, `cargo bench`)

## Phase 2 — Usable prediction models (complete)

- [x] `BallCoverRegressor`-style API (scalar/vector targets)
- [x] `BallCoverClassifier`-style API (convex class probabilities / labels)
- [x] Local and global prediction modes as first-class model options (`PredictionMode`)
- [x] Evaluation utilities (`eval`) and small synthetic datasets (`data`)
- [x] Model serialization strategy (`from_parts` reconstruction; see [API guide](api.md#serialization-strategy))

## Phase 3 — Robustness and richer data (in progress)

- [ ] Missing-data strategy (missing symbol + quasipseudometric semantics; still under design)
- [x] Observation-error / noisy-target strategy (`NoisyTarget`, `VarianceWeighting`)
- [x] Domain constraints on quasipseudometrics and targets (`ParameterError`, NaN domain violations)
- [x] Support for heterogeneous domains (`HeterogeneousQp`: numeric, categorical, text; custom quasipseudometrics for graphs)

## Phase 4 — Learning and analysis (complete)

- [x] Learn quasipseudometric parameters from data (`learn_feature_weights`, `learn_lp_power`, `WeightedL1Qp`)
- [x] Diagnostics for induced covers / neighbor graphs / overlap structure (`qp_diagnostics`, `cover_diagnostics`)
- [x] Ensemble/random-arrangement models (`BallCoverEnsemble`, `Sampling`, `EnsembleConfig`)
- [x] Uncertainty-aware predictions (`NoisyTarget` variance propagation)

## Phase 5 — Performance and interoperability (in progress)

- [x] Parallel CPU induction (`parallel` feature: `parallel_induced_radii`, `BallCover::induce_parallel`, `DistanceMatrix::build_parallel`)
- [ ] Parallel query/candidate selection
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
