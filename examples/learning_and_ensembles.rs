//! Demonstrates quasipseudometric parameter learning, seeded ensembles, and
//! optional parallel induction.
//!
//! Run with `cargo run --example learning_and_ensembles` (or add
//! `--features parallel`). Writes an axis-labeled SVG plot to
//! `examples/output/learning_and_ensembles.svg`.

use ballml::{
    data::{linspace, noisy_linear_1d},
    learn_lp_power, regression_metrics, BallCover, BallCoverEnsemble, BallCoverRegressor,
    DissimilarityPair, EnsembleConfig, FeatureWeightConfig, InverseDistanceWeighting, LpQp,
    PredictionMode, Quasipseudometric, Sampling, WeightedL1Qp,
};
use std::fs;
use std::path::PathBuf;

fn abs_qp(a: &f64, b: &f64) -> f64 {
    (a - b).abs()
}

fn main() {
    // --- 1. Learn an Lp exponent from labeled dissimilarity pairs ---
    let true_power = 1.5;
    let known_qp = LpQp::new(true_power).unwrap();
    let pairs: Vec<DissimilarityPair> = vec![
        (vec![1.0, 0.0], vec![0.0, 0.0]),
        (vec![2.0, 1.0], vec![0.5, -1.0]),
        (vec![1.0, 2.0, 1.5], vec![0.0, 1.0, 0.0]),
        (vec![-1.0, 3.0], vec![1.0, 0.5]),
        (vec![0.5, -2.0, 2.0], vec![1.0, 0.0, -1.0]),
    ]
    .into_iter()
    .map(|(a, b)| DissimilarityPair {
        target: known_qp.value(&a, &b),
        a,
        b,
    })
    .collect();
    let learned_power = learn_lp_power(&pairs, 0.5, 4.0).unwrap();
    println!("Learned Lp exponent: {learned_power:.4} (truth {true_power:.4})");

    // --- 2. Learn convex feature weights for a weighted L1 quasipseudometric ---
    let weights = [0.2, 0.5, 0.3];
    let feature_pairs: Vec<DissimilarityPair> = [
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 1.0],
        [1.0, 1.0, 1.0],
        [3.0, 0.5, 0.25],
        [0.0, 0.0, 4.0],
        [2.0, 2.0, 0.5],
    ]
    .iter()
    .map(|d| DissimilarityPair {
        target: d.iter().zip(&weights).map(|(&x, &w)| x * w).sum(),
        a: d.to_vec(),
        b: vec![0.0; 3],
    })
    .collect();
    let weighted_qp =
        WeightedL1Qp::from_pairs(&feature_pairs, FeatureWeightConfig::default()).unwrap();
    println!(
        "Learned convex feature weights: {:?}",
        weighted_qp.weights()
    );

    // --- 3. Bootstrap ensemble of ball-cover regressors ---
    let (points, targets) = noisy_linear_1d(28, 1.5, 0.5, 0.35, 11);
    let single = BallCoverRegressor::new(
        points.clone(),
        targets.clone(),
        &abs_qp,
        InverseDistanceWeighting::default(),
        PredictionMode::Global,
    )
    .unwrap();
    let ensemble = BallCoverEnsemble::fit(
        &single,
        points.clone(),
        targets.clone(),
        &abs_qp,
        EnsembleConfig {
            members: 12,
            sample_size: Some(20),
            sampling: Sampling::Bootstrap,
            seed: 2026,
        },
    )
    .unwrap();

    let grid = linspace(0.0, 1.0, 100);
    let truth: Vec<f64> = grid.iter().map(|&x| 1.5 * x + 0.5).collect();
    let single_pred: Vec<f64> = grid
        .iter()
        .map(|&q| single.predict(&q, &abs_qp).unwrap().unwrap())
        .collect();
    let ensemble_pred: Vec<f64> = grid
        .iter()
        .map(|&q| ensemble.predict(&q, &abs_qp).unwrap().unwrap())
        .collect();

    println!(
        "Single model:  {:?}",
        regression_metrics(&single_pred, &truth).unwrap()
    );
    println!(
        "Bootstrap ensemble: {:?}",
        regression_metrics(&ensemble_pred, &truth).unwrap()
    );

    #[cfg(feature = "parallel")]
    {
        let cover = BallCover::induce_parallel(points.clone(), &abs_qp).unwrap();
        println!("Parallel induced cover: {} points", cover.len());
    }
    #[cfg(not(feature = "parallel"))]
    let _ = BallCover::induce(points.clone(), &abs_qp).unwrap();

    let svg = render_svg(
        &points,
        &targets,
        &grid,
        &truth,
        &single_pred,
        &ensemble_pred,
    );
    let out_dir = PathBuf::from("examples/output");
    fs::create_dir_all(&out_dir).unwrap();
    let out_path = out_dir.join("learning_and_ensembles.svg");
    fs::write(&out_path, svg).unwrap();
    println!("\nWrote plot to {}", out_path.display());
}

fn render_svg(
    points: &[f64],
    targets: &[f64],
    grid: &[f64],
    truth: &[f64],
    single: &[f64],
    ensemble: &[f64],
) -> String {
    let width = 840.0;
    let height = 460.0;
    let margin = 70.0;
    let plot_w = width - 2.0 * margin;
    let plot_h = height - 2.0 * margin - 10.0;
    let top = margin;
    let x_map = |x: f64| margin + x * plot_w;
    let y_map = |y: f64| top + plot_h - ((y + 0.2) / 2.7) * plot_h;

    let mut s = String::new();
    s.push_str(&format!(
        "<svg xmlns='http://www.w3.org/2000/svg' width='{width:.0}' height='{height:.0}' viewBox='0 0 {width:.0} {height:.0}'>\n"
    ));
    s.push_str(
        "<style>
      text { font-family: system-ui, sans-serif; font-size: 12px; fill: #222; }
      .title { font-size: 15px; font-weight: 600; }
      .axis { font-size: 13px; font-weight: 600; }
      .grid { stroke: #e4e4e4; stroke-width: 1; }
      .frame { fill: none; stroke: #888; stroke-width: 1; }
    </style>\n",
    );
    s.push_str("<rect width='100%' height='100%' fill='white'/>\n");
    s.push_str(
        "<text class='title' x='70' y='26'>Single ball-cover model vs bootstrap ensemble</text>\n",
    );
    s.push_str(&format!(
        "<rect class='frame' x='{margin:.1}' y='{top:.1}' width='{plot_w:.1}' height='{plot_h:.1}'/>\n"
    ));

    for i in 0..=5 {
        let x = i as f64 / 5.0;
        let xx = x_map(x);
        s.push_str(&format!(
            "<line class='grid' x1='{xx:.1}' y1='{top:.1}' x2='{xx:.1}' y2='{:.1}'/>\n",
            top + plot_h
        ));
        s.push_str(&format!(
            "<text x='{xx:.1}' y='{:.1}' text-anchor='middle'>{x:.1}</text>\n",
            top + plot_h + 18.0
        ));
    }
    for i in 0..=5 {
        let y = -0.2 + i as f64 * 0.5;
        let yy = y_map(y);
        s.push_str(&format!(
            "<line class='grid' x1='{margin:.1}' y1='{yy:.1}' x2='{:.1}' y2='{yy:.1}'/>\n",
            margin + plot_w
        ));
        s.push_str(&format!(
            "<text x='{:.1}' y='{:.1}' text-anchor='end'>{y:.1}</text>\n",
            margin - 8.0,
            yy + 4.0
        ));
    }

    for (&x, &y) in points.iter().zip(targets) {
        s.push_str(&format!(
            "<circle cx='{:.1}' cy='{:.1}' r='2.8' fill='#888' opacity='0.7'/>\n",
            x_map(x),
            y_map(y)
        ));
    }

    let polyline = |values: &[f64], color: &str, dash: &str| -> String {
        let pts: String = grid
            .iter()
            .zip(values)
            .map(|(&x, &y)| format!("{:.1},{:.1}", x_map(x), y_map(y)))
            .collect::<Vec<_>>()
            .join(" ");
        format!("<polyline fill='none' stroke='{color}' stroke-width='2' {dash} points='{pts}'/>\n")
    };
    s.push_str(&polyline(truth, "#222222", ""));
    s.push_str(&polyline(single, "#d62728", ""));
    s.push_str(&polyline(ensemble, "#1f77b4", "stroke-dasharray='6 4'"));

    s.push_str(&format!(
        "<text class='axis' x='{:.1}' y='{:.1}' text-anchor='middle'>x</text>\n",
        margin + plot_w / 2.0,
        height - 14.0
    ));
    s.push_str(&format!(
        "<text class='axis' x='18' y='{:.1}' text-anchor='middle' transform='rotate(-90 18 {:.1})'>y</text>\n",
        top + plot_h / 2.0,
        top + plot_h / 2.0
    ));

    let legend = [
        ("#888888", "observations"),
        ("#222222", "truth"),
        ("#d62728", "single model"),
        ("#1f77b4", "ensemble"),
    ];
    for (i, (color, label)) in legend.iter().enumerate() {
        let y = 44.0 + i as f64 * 18.0;
        s.push_str(&format!(
            "<line x1='{}' y1='{y:.1}' x2='{}' y2='{y:.1}' stroke='{color}' stroke-width='2.5'/>\n",
            width - 190.0,
            width - 170.0
        ));
        s.push_str(&format!(
            "<text x='{}' y='{:.1}'>{label}</text>\n",
            width - 162.0,
            y + 4.0
        ));
    }
    s.push_str("</svg>\n");
    s
}
