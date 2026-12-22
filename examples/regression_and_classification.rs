//! Demonstrates Phase 2 regressor/classifier APIs, synthetic data, and evaluation.
//!
//! Run with `cargo run --example regression_and_classification`. Writes an
//! axis-labeled SVG plot to `examples/output/regression_and_classification.svg`.

use ballml::{
    classification_accuracy,
    data::{linspace, noisy_linear_1d, two_cluster_2d},
    regression_metrics, BallCoverClassifier, BallCoverRegressor, Boundary, EuclideanQp,
    InverseDistanceWeighting, PredictionMode,
};
use std::fs;
use std::path::PathBuf;

fn abs_qp(a: &f64, b: &f64) -> f64 {
    (a - b).abs()
}

fn main() {
    // --- 1D regression with a local and a global model ---
    let (points, targets) = noisy_linear_1d(24, 2.0, 1.0, 0.4, 7);
    let grid = linspace(0.0, 1.0, 120);

    let global = BallCoverRegressor::new(
        points.clone(),
        targets.clone(),
        &abs_qp,
        InverseDistanceWeighting::default(),
        PredictionMode::Global,
    )
    .unwrap();
    let local = BallCoverRegressor::new(
        points.clone(),
        targets.clone(),
        &abs_qp,
        InverseDistanceWeighting::default(),
        PredictionMode::Local(Boundary::Exclude),
    )
    .unwrap();

    let global_pred: Vec<f64> = grid
        .iter()
        .map(|&q| global.predict(&q, &abs_qp).unwrap().unwrap())
        .collect();
    let local_pred: Vec<f64> = grid
        .iter()
        .map(|&q| local.predict(&q, &abs_qp).unwrap().unwrap_or(f64::NAN))
        .collect();
    let truth: Vec<f64> = grid.iter().map(|&x| 2.0 * x + 1.0).collect();

    println!("Regression (noisy linear data, n={}):", points.len());
    println!(
        "  global: {:?}",
        regression_metrics(&global_pred, &truth).unwrap()
    );
    println!(
        "  local:  {:?}",
        regression_metrics(&local_pred, &truth).unwrap()
    );

    // --- 2D classification on two clusters ---
    let (cluster_points, cluster_labels) = two_cluster_2d(12, 4.0, 0.6, 11);
    let classifier = BallCoverClassifier::new(
        cluster_points.clone(),
        cluster_labels.clone(),
        &EuclideanQp,
        InverseDistanceWeighting::default(),
        PredictionMode::Local(Boundary::Exclude),
    )
    .unwrap();

    let predicted: Vec<usize> = cluster_points
        .iter()
        .map(|p| classifier.predict(p, &EuclideanQp).unwrap().unwrap().label)
        .collect();
    let accuracy = classification_accuracy(&predicted, &cluster_labels).unwrap();
    println!(
        "Classification (two 2D clusters, n={}): accuracy={:.3}",
        cluster_points.len(),
        accuracy
    );

    let svg = render_svg(
        &points,
        &targets,
        &grid,
        &global_pred,
        &local_pred,
        &truth,
        &cluster_points,
        &cluster_labels,
        &classifier,
    );
    let out_dir = PathBuf::from("examples/output");
    fs::create_dir_all(&out_dir).unwrap();
    let out_path = out_dir.join("regression_and_classification.svg");
    fs::write(&out_path, svg).unwrap();
    println!("\nWrote plot to {}", out_path.display());
}

#[allow(clippy::too_many_arguments)]
fn render_svg(
    points: &[f64],
    targets: &[f64],
    grid: &[f64],
    global_pred: &[f64],
    local_pred: &[f64],
    truth: &[f64],
    cluster_points: &[[f64; 2]],
    cluster_labels: &[usize],
    classifier: &BallCoverClassifier<[f64; 2], usize>,
) -> String {
    let width = 960.0;
    let height = 460.0;
    let margin = 60.0;
    let panel_gap = 70.0;
    let panel_w = (width - 2.0 * margin - panel_gap) / 2.0;
    let panel_h = height - 2.0 * margin;
    let left_x = margin;
    let right_x = margin + panel_w + panel_gap;
    let top_y = margin;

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

    // Left panel: 1D regression.
    let rx = |x: f64| left_x + x * panel_w;
    let ry = |y: f64| top_y + panel_h - (y / 6.0) * panel_h;
    s.push_str(&format!(
        "<text class='title' x='{left_x:.0}' y='26'>Local vs global regression (1D)</text>\n"
    ));
    s.push_str(&format!(
        "<rect class='frame' x='{left_x:.1}' y='{top_y:.1}' width='{panel_w:.1}' height='{panel_h:.1}'/>\n"
    ));
    for i in 0..=6 {
        let y = i as f64;
        let yy = ry(y);
        s.push_str(&format!(
            "<line class='grid' x1='{left_x:.1}' y1='{yy:.1}' x2='{:.1}' y2='{yy:.1}'/>\n",
            left_x + panel_w
        ));
        s.push_str(&format!(
            "<text x='{:.1}' y='{:.1}' text-anchor='end'>{y:.0}</text>\n",
            left_x - 8.0,
            yy + 4.0
        ));
    }
    for i in 0..=5 {
        let x = i as f64 / 5.0;
        let xx = rx(x);
        s.push_str(&format!(
            "<line class='grid' x1='{xx:.1}' y1='{top_y:.1}' x2='{xx:.1}' y2='{:.1}'/>\n",
            top_y + panel_h
        ));
        s.push_str(&format!(
            "<text x='{xx:.1}' y='{:.1}' text-anchor='middle'>{x:.1}</text>\n",
            top_y + panel_h + 18.0
        ));
    }
    s.push_str(&format!(
        "<text class='axis' x='{:.1}' y='{:.1}' text-anchor='middle'>x</text>\n",
        left_x + panel_w / 2.0,
        height - 14.0
    ));
    s.push_str(&format!(
        "<text class='axis' x='18' y='{:.1}' text-anchor='middle' transform='rotate(-90 18 {:.1})'>y</text>\n",
        top_y + panel_h / 2.0,
        top_y + panel_h / 2.0
    ));

    let polyline = |vals: &[f64], color: &str, dash: &str| {
        let pts: String = grid
            .iter()
            .zip(vals)
            .filter(|(_, v)| v.is_finite())
            .map(|(&x, &v)| format!("{:.1},{:.1}", rx(x), ry(v)))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "<polyline fill='none' stroke='{color}' stroke-width='2' stroke-dasharray='{dash}' points='{pts}'/>\n"
        )
    };
    s.push_str(&polyline(truth, "#333", ""));
    s.push_str(&polyline(global_pred, "#1f77b4", ""));
    s.push_str(&polyline(local_pred, "#d62728", "5,3"));
    for (&x, &y) in points.iter().zip(targets) {
        s.push_str(&format!(
            "<circle cx='{:.1}' cy='{:.1}' r='3' fill='black'/>\n",
            rx(x),
            ry(y)
        ));
    }
    s.push_str(&format!(
        "<text x='{:.1}' y='{:.1}' fill='#1f77b4'>global</text>\n",
        left_x + 10.0,
        top_y + 18.0
    ));
    s.push_str(&format!(
        "<text x='{:.1}' y='{:.1}' fill='#d62728'>local</text>\n",
        left_x + 80.0,
        top_y + 18.0
    ));
    s.push_str(&format!(
        "<text x='{:.1}' y='{:.1}' fill='#333'>truth</text>\n",
        left_x + 145.0,
        top_y + 18.0
    ));

    // Right panel: 2D classification regions.
    let gx = |x: f64| right_x + ((x + 3.0) / 6.0) * panel_w;
    let gy = |y: f64| top_y + panel_h - ((y + 3.0) / 6.0) * panel_h;
    s.push_str(&format!(
        "<text class='title' x='{right_x:.0}' y='26'>Local classification regions (2D)</text>\n"
    ));
    s.push_str(&format!(
        "<rect class='frame' x='{right_x:.1}' y='{top_y:.1}' width='{panel_w:.1}' height='{panel_h:.1}'/>\n"
    ));
    let cells = 40;
    for ix in 0..cells {
        for iy in 0..cells {
            let x = -3.0 + 6.0 * (ix as f64 + 0.5) / cells as f64;
            let y = -3.0 + 6.0 * (iy as f64 + 0.5) / cells as f64;
            if let Some(pred) = classifier.predict(&[x, y], &EuclideanQp).unwrap() {
                let color = if pred.label == 0 {
                    "#c6dbef"
                } else {
                    "#fdd0a2"
                };
                let px = gx(-3.0 + 6.0 * ix as f64 / cells as f64);
                let py = gy(-3.0 + 6.0 * (iy + 1) as f64 / cells as f64);
                let cw = panel_w / cells as f64 + 0.5;
                let ch = panel_h / cells as f64 + 0.5;
                s.push_str(&format!(
                    "<rect x='{px:.1}' y='{py:.1}' width='{cw:.1}' height='{ch:.1}' fill='{color}'/>\n"
                ));
            }
        }
    }
    for v in -3..=3 {
        let xx = gx(v as f64);
        let yy = gy(v as f64);
        s.push_str(&format!(
            "<text x='{xx:.1}' y='{:.1}' text-anchor='middle'>{v}</text>\n",
            top_y + panel_h + 18.0
        ));
        s.push_str(&format!(
            "<text x='{:.1}' y='{:.1}' text-anchor='end'>{v}</text>\n",
            right_x - 8.0,
            yy + 4.0
        ));
    }
    s.push_str(&format!(
        "<text class='axis' x='{:.1}' y='{:.1}' text-anchor='middle'>x1</text>\n",
        right_x + panel_w / 2.0,
        height - 14.0
    ));
    s.push_str(&format!(
        "<text class='axis' x='{}' y='{:.1}' text-anchor='middle' transform='rotate(-90 {} {:.1})'>x2</text>\n",
        (right_x - 42.0) as i32,
        top_y + panel_h / 2.0,
        (right_x - 42.0) as i32,
        top_y + panel_h / 2.0
    ));
    for (&p, &label) in cluster_points.iter().zip(cluster_labels) {
        let color = if label == 0 { "#08519c" } else { "#a63603" };
        s.push_str(&format!(
            "<circle cx='{:.1}' cy='{:.1}' r='3.5' fill='{color}' stroke='white' stroke-width='0.7'/>\n",
            gx(p[0]),
            gy(p[1])
        ));
    }
    s.push_str("</svg>\n");
    s
}
