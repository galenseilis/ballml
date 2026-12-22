use std::fs;
use std::path::PathBuf;

use ballml::{Boundary, InverseDistanceWeighting, LabeledBallCover};

fn abs_qp(a: &f64, b: &f64) -> f64 {
    (a - b).abs()
}

fn main() {
    // 1D dataset with an outlier-like target to show local vs global behavior.
    let points = vec![0.0, 1.0, 2.0, 3.5, 7.0, 10.0];
    let targets = vec![0.0, 0.8, 2.2, 3.2, 7.5, 100.0];

    let model = LabeledBallCover::induce(points.clone(), targets.clone(), &abs_qp)
        .expect("induce labeled cover");

    println!("Induced balls (center -> radius):");
    for (i, ball) in model.cover().balls().enumerate() {
        println!(
            "  i={i} center={:.2} target={:.2} radius={:.2}",
            model.cover().points()[i],
            model.targets()[i],
            ball.radius()
        );
    }

    let mut grid = Vec::new();
    let mut x = -1.0_f64;
    while x <= 11.0 + 1e-9 {
        grid.push((x * 100.0).round() / 100.0);
        x += 0.1;
    }

    let mut global = Vec::new();
    let mut local = Vec::new();
    for &q in &grid {
        let g = model
            .predict_global(&q, &abs_qp, &InverseDistanceWeighting::default())
            .unwrap()
            .unwrap();
        let l = model
            .predict_local(
                &q,
                &abs_qp,
                &InverseDistanceWeighting::default(),
                Boundary::Exclude,
            )
            .unwrap()
            .unwrap_or(f64::NAN);
        global.push((q, g));
        local.push((q, l));
    }

    let out_dir = PathBuf::from("examples/output");
    fs::create_dir_all(&out_dir).expect("create output dir");
    let out_path = out_dir.join("local_vs_global.svg");
    let svg = render_svg(&points, &targets, &global, &local);
    fs::write(&out_path, svg).expect("write svg");

    println!("\nWrote plot to {}", out_path.display());
    println!("Global prediction at 6.0: {:.3}", predict_at(&global, 6.0));
    println!("Local  prediction at 6.0: {:.3}", predict_at(&local, 6.0));
}

fn predict_at(series: &[(f64, f64)], x: f64) -> f64 {
    series
        .iter()
        .min_by(|a, b| (a.0 - x).abs().total_cmp(&(b.0 - x).abs()))
        .map(|(_, y)| *y)
        .unwrap_or(f64::NAN)
}

fn render_svg(
    points: &[f64],
    targets: &[f64],
    global: &[(f64, f64)],
    local: &[(f64, f64)],
) -> String {
    let width = 900.0;
    let height = 560.0;
    let margin = 50.0;
    let x_min = -1.0;
    let x_max = 11.0;
    let y_min = -5.0;
    let y_max = 105.0;

    let sx = |x: f64| margin + (x - x_min) / (x_max - x_min) * (width - 2.0 * margin);
    let sy = |y: f64| height - margin - (y - y_min) / (y_max - y_min) * (height - 2.0 * margin);

    let mut s = String::new();
    s.push_str(&format!(
        "<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>\n"
    ));
    s.push_str("<style>text{font-family:sans-serif;font-size:12px;} .axis{stroke:#333;stroke-width:1;} .grid{stroke:#ddd;stroke-width:1;} .global{fill:none;stroke:#1f77b4;stroke-width:2;} .local{fill:none;stroke:#d62728;stroke-width:2;} .point{fill:#111;} .label{font-size:13px;}</style>\n");
    s.push_str("<rect width='100%' height='100%' fill='white'/>\n");
    s.push_str(
        "<text x='50' y='24' class='label'>ballml: local vs global approximation (1D)</text>\n",
    );

    // grid / y ticks
    let mut y = 0.0;
    while y <= 100.0 {
        let yy = sy(y);
        s.push_str(&format!(
            "<line class='grid' x1='{:.1}' y1='{:.1}' x2='{:.1}' y2='{:.1}'/>\n",
            margin,
            yy,
            width - margin,
            yy
        ));
        s.push_str(&format!(
            "<text x='10' y='{:.1}'>{:.0}</text>\n",
            yy + 4.0,
            y
        ));
        y += 20.0;
    }

    // axes
    s.push_str(&format!(
        "<line class='axis' x1='{:.1}' y1='{:.1}' x2='{:.1}' y2='{:.1}'/>\n",
        margin,
        sy(0.0),
        width - margin,
        sy(0.0)
    ));
    s.push_str(&format!(
        "<line class='axis' x1='{:.1}' y1='{:.1}' x2='{:.1}' y2='{:.1}'/>\n",
        sx(0.0),
        margin,
        sx(0.0),
        height - margin
    ));
    s.push_str(&format!(
        "<text x='{:.1}' y='{:.1}' text-anchor='middle'>x (query / point)</text>\n",
        width / 2.0,
        height - 8.0
    ));
    s.push_str(&format!(
        "<text transform='translate(18,{:.1}) rotate(-90)' text-anchor='middle'>target / prediction</text>\n",
        height / 2.0
    ));

    // x ticks
    let mut xt = 0.0;
    while xt <= 10.0 {
        let xx = sx(xt);
        s.push_str(&format!(
            "<line class='axis' x1='{:.1}' y1='{:.1}' x2='{:.1}' y2='{:.1}'/>\n",
            xx,
            sy(0.0) - 4.0,
            xx,
            sy(0.0) + 4.0
        ));
        s.push_str(&format!(
            "<text x='{:.1}' y='{:.1}' text-anchor='middle'>{:.0}</text>\n",
            xx,
            sy(0.0) + 20.0,
            xt
        ));
        xt += 1.0;
    }

    // global line
    s.push_str("<polyline class='global' points='");
    for (x, y) in global {
        s.push_str(&format!("{:.2},{:.2} ", sx(*x), sy(*y)));
    }
    s.push_str("'/>\n");

    // local line (skip NaN)
    s.push_str("<polyline class='local' points='");
    for (x, y) in local {
        if y.is_finite() {
            s.push_str(&format!("{:.2},{:.2} ", sx(*x), sy(*y)));
        }
    }
    s.push_str("'/>\n");

    // points
    for (x, y) in points.iter().zip(targets.iter()) {
        s.push_str(&format!(
            "<circle class='point' cx='{:.2}' cy='{:.2}' r='4'/>\n",
            sx(*x),
            sy(*y)
        ));
        s.push_str(&format!(
            "<text x='{:.2}' y='{:.2}'>({:.1},{:.1})</text>\n",
            sx(*x) + 6.0,
            sy(*y) - 6.0,
            x,
            y
        ));
    }

    // legend
    s.push_str(&format!(
        "<line class='global' x1='{:.1}' y1='40' x2='{:.1}' y2='40'/><text x='{:.1}' y='44'>global</text>\n",
        width - 220.0,
        width - 190.0,
        width - 185.0
    ));
    s.push_str(&format!(
        "<line class='local' x1='{:.1}' y1='58' x2='{:.1}' y2='58'/><text x='{:.1}' y='62'>local (induced balls, open)</text>\n",
        width - 220.0,
        width - 190.0,
        width - 185.0
    ));

    s.push_str("</svg>\n");
    s
}
