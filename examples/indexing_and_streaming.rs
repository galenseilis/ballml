//! Demonstrates pivot-based pruning, streaming/out-of-core radius primitives,
//! and batch candidate selection / prediction.
//!
//! Run with `cargo run --example indexing_and_streaming` (or add
//! `--features parallel`). Writes an axis-labeled SVG plot to
//! `examples/output/indexing_and_streaming.svg`.

use ballml::{
    global_candidates_batch, induced_radii, local_candidates_batch,
    streaming_radii_chunked_indexed, BallCover, BallCoverRegressor, Boundary, ParameterError,
    PivotIndex, PredictionMode,
};
use std::fs;
use std::path::PathBuf;

fn abs_qp(a: &f64, b: &f64) -> f64 {
    (a - b).abs()
}

fn main() {
    // --- 1. Pivot pruning against brute-force induction ---
    let sizes = [20_usize, 40, 80, 140, 200];
    let mut rows = Vec::new();
    for &n in &sizes {
        let points: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
        let brute = n * (n - 1);
        let index = PivotIndex::build(points.clone(), &abs_qp, 6, 1.0).unwrap();
        let (radii, induced_evals) = index
            .induced_radii_with_evaluations(&points, &abs_qp)
            .unwrap();
        assert_eq!(radii, induced_radii(&points, &abs_qp).unwrap());
        assert!(index.verify(&points, &abs_qp).unwrap());
        let total = index.build_evaluations() + induced_evals;
        println!(
            "n={n:3}: brute={brute:6}, pivot={total:6} (build={}, induced={induced_evals})",
            index.build_evaluations()
        );
        rows.push((n, brute, total));
    }
    assert_eq!(
        PivotIndex::build(vec![1.0_f64, 2.0], &abs_qp, 2, 0.0).unwrap_err(),
        ParameterError::InvalidRelaxedConstant { constant: 0.0 }
    );

    // --- 2. Streaming / out-of-core radius computation ---
    // Chunks stand in for reference blocks loaded sequentially from disk.
    let points: Vec<f64> = (0..24).map(|i| i as f64 * 0.5).collect();
    let chunks: &[&[f64]] = &[&points[..8], &points[8..16], &points[16..]];
    let offsets = [0_usize, 8, 16];
    let indexed = points.iter().copied().enumerate().collect::<Vec<_>>();
    let streamed: Vec<f64> = streaming_radii_chunked_indexed(indexed, chunks, &offsets, &abs_qp)
        .map(|r| r.unwrap())
        .collect();
    let sequential = induced_radii(&points, &abs_qp).unwrap();
    assert_eq!(streamed, sequential);
    println!(
        "\nStreamed chunked radii match in-memory cover for {} points",
        points.len()
    );

    // --- 3. Batch candidate selection and batch prediction ---
    let queries = [0.25_f64, 3.75, 7.25, 11.5];
    let cover = BallCover::from_parts(points.clone(), sequential).unwrap();
    let global = global_candidates_batch(&queries, &points, &abs_qp);
    let balls: Vec<_> = cover.balls().collect();
    let local = local_candidates_batch(&queries, &balls, &abs_qp, Boundary::Exclude);
    let targets: Vec<f64> = points.iter().map(|&x| 2.0 * x + 1.0).collect();
    let model = BallCoverRegressor::new(
        points.clone(),
        targets,
        &abs_qp,
        ballml::InverseDistanceWeighting::default(),
        PredictionMode::Global,
    )
    .unwrap();
    let batch = model.predict_batch(&queries, &abs_qp).unwrap();
    println!(
        "Global candidates per query: {:?}",
        global.iter().map(Vec::len).collect::<Vec<_>>()
    );
    println!(
        "Local candidates per query:  {:?}",
        local.iter().map(Vec::len).collect::<Vec<_>>()
    );
    println!("Batch predictions: {:?}", batch);

    #[cfg(feature = "parallel")]
    {
        let parallel_batch = model.predict_batch_parallel(&queries, &abs_qp).unwrap();
        assert_eq!(parallel_batch, batch);
        let parallel_index =
            PivotIndex::build((0..40).map(|i| i as f64 * 0.5).collect(), &abs_qp, 4, 1.0).unwrap();
        assert!(parallel_index
            .verify(parallel_index.points(), &abs_qp)
            .unwrap());
    }

    let svg = render_svg(&rows);
    let out_dir = PathBuf::from("examples/output");
    fs::create_dir_all(&out_dir).unwrap();
    let out_path = out_dir.join("indexing_and_streaming.svg");
    fs::write(&out_path, svg).unwrap();
    println!("\nWrote plot to {}", out_path.display());
}

fn render_svg(rows: &[(usize, usize, usize)]) -> String {
    let width = 840.0;
    let height = 460.0;
    let margin = 80.0;
    let plot_w = width - 2.0 * margin;
    let plot_h = height - 2.0 * margin - 10.0;
    let top = margin;
    let max_y = 45_000.0_f64;
    let max_x = 220.0_f64;
    let x_map = |x: usize| margin + (x as f64 / max_x) * plot_w;
    let y_map = |y: usize| top + plot_h - (y as f64 / max_y) * plot_h;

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
        "<text class='title' x='80' y='26'>Quasipseudometric evaluations: brute force vs pivot pruning</text>\n",
    );
    s.push_str(&format!(
        "<rect class='frame' x='{margin:.1}' y='{top:.1}' width='{plot_w:.1}' height='{plot_h:.1}'/>\n"
    ));

    for i in 0..=5 {
        let x = i as f64 * 40.0;
        let xx = x_map(x as usize);
        s.push_str(&format!(
            "<line class='grid' x1='{xx:.1}' y1='{top:.1}' x2='{xx:.1}' y2='{:.1}'/>\n",
            top + plot_h
        ));
        s.push_str(&format!(
            "<text x='{xx:.1}' y='{:.1}' text-anchor='middle'>{x:.0}</text>\n",
            top + plot_h + 18.0
        ));
    }
    for i in 0..=5 {
        let y = i as f64 * 9_000.0;
        let yy = y_map(y as usize);
        s.push_str(&format!(
            "<line class='grid' x1='{margin:.1}' y1='{yy:.1}' x2='{:.1}' y2='{yy:.1}'/>\n",
            margin + plot_w
        ));
        s.push_str(&format!(
            "<text x='{:.1}' y='{:.1}' text-anchor='end'>{y:.0}</text>\n",
            margin - 8.0,
            yy + 4.0
        ));
    }

    let polyline = |index: usize, color: &str| -> String {
        let pts: String = rows
            .iter()
            .map(|&(n, brute, pivot)| {
                let y = if index == 0 { brute } else { pivot };
                format!("{:.1},{:.1}", x_map(n), y_map(y))
            })
            .collect::<Vec<_>>()
            .join(" ");
        format!("<polyline fill='none' stroke='{color}' stroke-width='2' points='{pts}'/>\n")
    };
    s.push_str(&polyline(0, "#d62728"));
    s.push_str(&polyline(1, "#1f77b4"));

    for &(n, brute, pivot) in rows {
        for (y, color) in [(brute, "#d62728"), (pivot, "#1f77b4")] {
            s.push_str(&format!(
                "<circle cx='{:.1}' cy='{:.1}' r='3.2' fill='{color}'/>\n",
                x_map(n),
                y_map(y)
            ));
        }
    }

    s.push_str(&format!(
        "<text class='axis' x='{:.1}' y='{:.1}' text-anchor='middle'>dataset size n</text>\n",
        margin + plot_w / 2.0,
        height - 14.0
    ));
    s.push_str(&format!(
        "<text class='axis' x='18' y='{:.1}' text-anchor='middle' transform='rotate(-90 18 {:.1})'>quasipseudometric evaluations</text>\n",
        top + plot_h / 2.0,
        top + plot_h / 2.0
    ));

    let legend = [
        ("#d62728", "brute force"),
        ("#1f77b4", "pivot index (build + induce)"),
    ];
    for (i, (color, label)) in legend.iter().enumerate() {
        let y = 44.0 + i as f64 * 18.0;
        s.push_str(&format!(
            "<line x1='{}' y1='{y:.1}' x2='{}' y2='{y:.1}' stroke='{color}' stroke-width='2.5'/>\n",
            width - 230.0,
            width - 210.0
        ));
        s.push_str(&format!(
            "<text x='{}' y='{:.1}'>{label}</text>\n",
            width - 202.0,
            y + 4.0
        ));
    }
    s.push_str("</svg>\n");
    s
}
