//! Demonstrates noisy targets, variance-aware weighting, diagnostics, and
//! heterogeneous records.
//!
//! Run with `cargo run --example noisy_and_heterogeneous`. Writes an axis-labeled
//! SVG plot to `examples/output/noisy_and_heterogeneous.svg`.

use ballml::{
    classification_accuracy, cover_diagnostics, data::linspace, qp_diagnostics,
    BallCoverClassifier, BallCoverRegressor, Boundary, Direction, FeatureSpec, FeatureValue,
    HeterogeneousQp, IntersectionRule, InverseDistanceWeighting, NoisyTarget, PredictionMode,
    VarianceWeighting,
};
use std::fs;
use std::path::PathBuf;

fn abs_qp(a: &f64, b: &f64) -> f64 {
    (a - b).abs()
}

fn main() {
    // --- 1D noisy observations with heteroscedastic observation error ---
    let x: Vec<f64> = linspace(0.0, 1.0, 16);
    let observed: Vec<NoisyTarget> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let true_y = 2.0 * xi + 1.0;
            // Deterministic pseudo-noise and variance growing with x.
            let noise = ((i as f64 * 7.0).sin() * 0.35) * (0.1 + xi);
            let sd = 0.08 + 0.25 * xi;
            NoisyTarget::new(true_y + noise, sd * sd).unwrap()
        })
        .collect();
    let variances: Vec<f64> = observed.iter().map(|t| t.variance).collect();

    let weighting =
        VarianceWeighting::new(InverseDistanceWeighting::default(), variances.clone()).unwrap();
    let model = BallCoverRegressor::new(
        x.clone(),
        observed.clone(),
        &abs_qp,
        weighting,
        PredictionMode::Global,
    )
    .unwrap();

    let grid = linspace(0.0, 1.0, 100);
    let pred: Vec<NoisyTarget> = grid
        .iter()
        .map(|&q| model.predict(&q, &abs_qp).unwrap().unwrap())
        .collect();

    println!("Quasipseudometric diagnostics (1D absolute difference):");
    println!("  {:?}", qp_diagnostics(&x, &abs_qp).unwrap());
    let cover_stats = cover_diagnostics(
        model.cover(),
        &abs_qp,
        Direction::Forward,
        Boundary::Include,
        IntersectionRule::Forward,
    )
    .unwrap();
    println!(
        "Cover diagnostics: {} points, {} reaching ordered ball pairs",
        cover_stats.points, cover_stats.intersecting_pairs
    );
    println!(
        "Noisy prediction at x=0.8: value={:.3}, std={:.3}",
        pred[80].value,
        pred[80].standard_deviation()
    );

    // --- Heterogeneous records with convex feature weights ---
    let qp = HeterogeneousQp::new(
        vec![
            FeatureSpec::Numeric { scale: 4.0 },
            FeatureSpec::Categorical { mismatch: 1.0 },
            FeatureSpec::Text { scale: 5.0 },
        ],
        vec![0.6, 0.3, 0.1],
    )
    .unwrap();
    let records: Vec<Vec<FeatureValue>> = vec![
        vec![
            FeatureValue::numeric(0.5),
            FeatureValue::categorical("red"),
            FeatureValue::text("cat"),
        ],
        vec![
            FeatureValue::numeric(1.0),
            FeatureValue::categorical("red"),
            FeatureValue::text("car"),
        ],
        vec![
            FeatureValue::numeric(0.8),
            FeatureValue::categorical("red"),
            FeatureValue::text("dog"),
        ],
        vec![
            FeatureValue::numeric(5.0),
            FeatureValue::categorical("blue"),
            FeatureValue::text("cat"),
        ],
        vec![
            FeatureValue::numeric(4.5),
            FeatureValue::categorical("blue"),
            FeatureValue::text("car"),
        ],
        vec![
            FeatureValue::numeric(5.2),
            FeatureValue::categorical("blue"),
            FeatureValue::text("dog"),
        ],
    ];
    let labels = vec![0_usize, 0, 0, 1, 1, 1];
    let classifier = BallCoverClassifier::new(
        records.clone(),
        labels.clone(),
        &qp,
        InverseDistanceWeighting::default(),
        PredictionMode::Global,
    )
    .unwrap();
    let predicted: Vec<usize> = records
        .iter()
        .map(|r| classifier.predict(r, &qp).unwrap().unwrap().label)
        .collect();
    println!(
        "Heterogeneous classification (numeric + categorical + text): accuracy={:.3}",
        classification_accuracy(&predicted, &labels).unwrap()
    );

    let svg = render_svg(&x, &observed, &grid, &pred);
    let out_dir = PathBuf::from("examples/output");
    fs::create_dir_all(&out_dir).unwrap();
    let out_path = out_dir.join("noisy_and_heterogeneous.svg");
    fs::write(&out_path, svg).unwrap();
    println!("\nWrote plot to {}", out_path.display());
}

fn render_svg(x: &[f64], observed: &[NoisyTarget], grid: &[f64], pred: &[NoisyTarget]) -> String {
    let width = 960.0;
    let height = 420.0;
    let margin = 65.0;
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

    let y_map = |y: f64| top_y + panel_h - ((y - 0.0) / 4.0) * panel_h;
    let sd_map = |sd: f64| top_y + panel_h - (sd / 0.5) * panel_h;
    let x_map_left = |xi: f64| left_x + xi * panel_w;
    let x_map_right = |xi: f64| right_x + xi * panel_w;

    // Left panel: observations with ±1 observation std and predicted mean.
    s.push_str(&format!(
        "<text class='title' x='{left_x:.0}' y='26'>Noisy observations vs predicted mean</text>\n"
    ));
    s.push_str(&format!(
        "<rect class='frame' x='{left_x:.1}' y='{top_y:.1}' width='{panel_w:.1}' height='{panel_h:.1}'/>\n"
    ));
    for i in 0..=4 {
        let y = i as f64;
        let yy = y_map(y);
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
        let xi = i as f64 / 5.0;
        let xx = x_map_left(xi);
        s.push_str(&format!(
            "<line class='grid' x1='{xx:.1}' y1='{top_y:.1}' x2='{xx:.1}' y2='{:.1}'/>\n",
            top_y + panel_h
        ));
        s.push_str(&format!(
            "<text x='{xx:.1}' y='{:.1}' text-anchor='middle'>{xi:.1}</text>\n",
            top_y + panel_h + 18.0
        ));
    }
    for (&xi, obs) in x.iter().zip(observed) {
        let sd = obs.standard_deviation();
        let xx = x_map_left(xi);
        s.push_str(&format!(
            "<line x1='{xx:.1}' y1='{:.1}' x2='{xx:.1}' y2='{:.1}' stroke='#888' stroke-width='1'/>\n",
            y_map(obs.value - sd),
            y_map(obs.value + sd)
        ));
        s.push_str(&format!(
            "<circle cx='{xx:.1}' cy='{:.1}' r='3' fill='#1f77b4'/>\n",
            y_map(obs.value)
        ));
    }
    let pts: String = grid
        .iter()
        .zip(pred)
        .map(|(&xi, p)| format!("{:.1},{:.1}", x_map_left(xi), y_map(p.value)))
        .collect::<Vec<_>>()
        .join(" ");
    s.push_str(&format!(
        "<polyline fill='none' stroke='#d62728' stroke-width='2' points='{pts}'/>\n"
    ));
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

    // Right panel: propagated prediction uncertainty (±1 std).
    s.push_str(&format!(
        "<text class='title' x='{right_x:.0}' y='26'>Propagated prediction uncertainty</text>\n"
    ));
    s.push_str(&format!(
        "<rect class='frame' x='{right_x:.1}' y='{top_y:.1}' width='{panel_w:.1}' height='{panel_h:.1}'/>\n"
    ));
    for i in 0..=5 {
        let sd = i as f64 / 10.0;
        let yy = sd_map(sd);
        s.push_str(&format!(
            "<line class='grid' x1='{right_x:.1}' y1='{yy:.1}' x2='{:.1}' y2='{yy:.1}'/>\n",
            right_x + panel_w
        ));
        s.push_str(&format!(
            "<text x='{:.1}' y='{:.1}' text-anchor='end'>{sd:.1}</text>\n",
            right_x - 8.0,
            yy + 4.0
        ));
    }
    for i in 0..=5 {
        let xi = i as f64 / 5.0;
        let xx = x_map_right(xi);
        s.push_str(&format!(
            "<line class='grid' x1='{xx:.1}' y1='{top_y:.1}' x2='{xx:.1}' y2='{:.1}'/>\n",
            top_y + panel_h
        ));
        s.push_str(&format!(
            "<text x='{xx:.1}' y='{:.1}' text-anchor='middle'>{xi:.1}</text>\n",
            top_y + panel_h + 18.0
        ));
    }
    let upper: String = grid
        .iter()
        .zip(pred)
        .map(|(&xi, p)| {
            format!(
                "{:.1},{:.1}",
                x_map_right(xi),
                sd_map(p.standard_deviation())
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let lower: String = grid
        .iter()
        .zip(pred)
        .rev()
        .map(|(&xi, p)| {
            format!(
                "{:.1},{:.1}",
                x_map_right(xi),
                sd_map(-p.standard_deviation())
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    s.push_str(&format!(
        "<polygon fill='#c6dbef' points='{upper} {lower}'/>\n"
    ));
    let sd_pts: String = grid
        .iter()
        .zip(pred)
        .map(|(&xi, p)| {
            format!(
                "{:.1},{:.1}",
                x_map_right(xi),
                sd_map(p.standard_deviation())
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    s.push_str(&format!(
        "<polyline fill='none' stroke='#08519c' stroke-width='2' points='{sd_pts}'/>\n"
    ));
    s.push_str(&format!(
        "<text class='axis' x='{:.1}' y='{:.1}' text-anchor='middle'>x</text>\n",
        right_x + panel_w / 2.0,
        height - 14.0
    ));
    s.push_str(&format!(
        "<text class='axis' x='{}' y='{:.1}' text-anchor='middle' transform='rotate(-90 {} {:.1})'>std</text>\n",
        (right_x - 42.0) as i32,
        top_y + panel_h / 2.0,
        (right_x - 42.0) as i32,
        top_y + panel_h / 2.0
    ));
    s.push_str("</svg>\n");
    s
}
