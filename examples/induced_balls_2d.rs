use std::fs;
use std::path::PathBuf;

use ballml::{BallCover, Boundary};

#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    x: f64,
    y: f64,
}

fn l2(a: &Point, b: &Point) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

fn main() {
    let points = vec![
        Point { x: 1.0, y: 1.0 },
        Point { x: 2.0, y: 2.0 },
        Point { x: 4.0, y: 1.5 },
        Point { x: 5.0, y: 4.5 },
        Point { x: 7.0, y: 3.0 },
    ];

    let cover = BallCover::induce(points.clone(), &l2).expect("induce cover");

    println!("Induced 2D balls (Euclidean quasipseudometric):");
    for (i, ball) in cover.balls().enumerate() {
        let c = ball.center();
        println!(
            "  i={i} center=({:.2}, {:.2}) radius={:.3}",
            c.x,
            c.y,
            ball.radius()
        );
    }

    // Show a query containment check.
    let query = Point { x: 2.4, y: 1.8 };
    println!(
        "\nQuery ({:.2}, {:.2}) containment (open boundary):",
        query.x, query.y
    );
    for (i, ball) in cover.balls().enumerate() {
        let inside = ball.contains(&query, &l2, Boundary::Exclude);
        let d = ball.quasipseudometric_to(&query, &l2);
        println!(
            "  ball {i}: d={d:.3} radius={:.3} inside={inside}",
            ball.radius()
        );
    }

    let out_dir = PathBuf::from("examples/output");
    fs::create_dir_all(&out_dir).expect("create output dir");
    let out_path = out_dir.join("induced_balls_2d.svg");
    let svg = render_svg(&points, cover.radii(), &query);
    fs::write(&out_path, svg).expect("write svg");
    println!("\nWrote plot to {}", out_path.display());
}

fn render_svg(points: &[Point], radii: &[f64], query: &Point) -> String {
    let width = 700.0;
    let height = 500.0;
    let margin = 50.0;
    let x_min = 0.0;
    let x_max = 8.0;
    let y_min = 0.0;
    let y_max = 5.5;

    let sx = |x: f64| margin + (x - x_min) / (x_max - x_min) * (width - 2.0 * margin);
    let sy = |y: f64| height - margin - (y - y_min) / (y_max - y_min) * (height - 2.0 * margin);
    let scale = (width - 2.0 * margin) / (x_max - x_min);

    let colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"];

    let mut s = String::new();
    s.push_str(&format!(
        "<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>\n"
    ));
    s.push_str("<style>text{font-family:sans-serif;font-size:12px;} .axis{stroke:#444;stroke-width:1;} .grid{stroke:#eee;stroke-width:1;} .center{stroke:#111;stroke-width:1;} .query{fill:#111;} </style>\n");
    s.push_str("<rect width='100%' height='100%' fill='white'/>\n");
    s.push_str("<text x='50' y='24' font-family='sans-serif' font-size='14'>ballml: induced balls (nearest-neighbor radius, 2D)</text>\n");

    // grid
    let mut gx = 0.0;
    while gx <= 8.0 {
        let xx = sx(gx);
        s.push_str(&format!(
            "<line class='grid' x1='{xx:.1}' y1='{:.1}' x2='{xx:.1}' y2='{:.1}'/>\n",
            margin,
            height - margin
        ));
        s.push_str(&format!(
            "<text x='{xx:.1}' y='{:.1}' text-anchor='middle'>{gx:.0}</text>\n",
            height - margin + 18.0
        ));
        gx += 1.0;
    }
    let mut gy = 0.0;
    while gy <= 5.0 {
        let yy = sy(gy);
        s.push_str(&format!(
            "<line class='grid' x1='{:.1}' y1='{yy:.1}' x2='{:.1}' y2='{yy:.1}'/>\n",
            margin,
            width - margin
        ));
        s.push_str(&format!(
            "<text x='28' y='{:.1}'>{gy:.0}</text>\n",
            yy + 4.0
        ));
        gy += 1.0;
    }

    // axis labels
    s.push_str(&format!(
        "<text x='{:.1}' y='{:.1}' text-anchor='middle'>x</text>\n",
        width / 2.0,
        height - 6.0
    ));
    s.push_str(&format!(
        "<text transform='translate(14,{:.1}) rotate(-90)' text-anchor='middle'>y</text>\n",
        height / 2.0
    ));

    // balls
    for (i, (p, r)) in points.iter().zip(radii.iter()).enumerate() {
        let color = colors[i % colors.len()];
        s.push_str(&format!(
            "<circle cx='{:.2}' cy='{:.2}' r='{:.2}' fill='{color}' fill-opacity='0.08' stroke='{color}' stroke-width='2'/>\n",
            sx(p.x), sy(p.y), r * scale
        ));
    }

    // centers
    for (i, p) in points.iter().enumerate() {
        let color = colors[i % colors.len()];
        s.push_str(&format!(
            "<circle class='center' cx='{:.2}' cy='{:.2}' r='4' fill='{color}'/>\n",
            sx(p.x),
            sy(p.y)
        ));
        s.push_str(&format!(
            "<text x='{:.2}' y='{:.2}' fill='{color}'>p{i} ({:.1},{:.1}) r={:.2}</text>\n",
            sx(p.x) + 6.0,
            sy(p.y) - 8.0,
            p.x,
            p.y,
            radii[i]
        ));
    }

    // query
    s.push_str(&format!(
        "<circle class='query' cx='{:.2}' cy='{:.2}' r='4'/>\n",
        sx(query.x),
        sy(query.y)
    ));
    s.push_str(&format!(
        "<text x='{:.2}' y='{:.2}'>query ({:.1},{:.1})</text>\n",
        sx(query.x) + 6.0,
        sy(query.y) - 8.0,
        query.x,
        query.y
    ));

    s.push_str("</svg>\n");
    s
}
