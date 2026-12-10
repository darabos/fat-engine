//! Measures how bodies pressed together squish. For pairs of assets whose logic poses overlap it
//! reports, after they settle:
//! - pen: how deep the skin of one body ends up inside the other's skin (max and 90th percentile),
//! - vol: each body's skin volume relative to its rest volume,
//! - jitter: the fastest node over the last half second, and how many bodies slept,
//! - recover: how far the skin stays off its rest shape a while after the bodies are pulled apart,
//! - cost: physics time per tick.
//!
//!     cargo run --release --example squish
//!
//! Solver parameters can be overridden with environment variables: `SUBSTEPS`, `CELL`,
//! `CONTACT`, `SEP`, `ANCHOR`, `DAMP`, `VOLUME`, `SLEEP` and `MAXDEF`. Other switches:
//! - `ASSET=wall` runs a pair and rows of that asset instead,
//! - `CUBES=1` squeezes procedural cubes, `BIGROW=1 ROWN=8` a long row of the 1.5x trees,
//! - `TICKS`, `TRACE=1` (contacts and speeds over time), `SVG=dir` (front cross-sections),
//!   `SIZES=1` (asset widths and cell sizes).

use bevy::math::Vec3A;
use bevy::prelude::*;
use fat_engine::physics::solver::{SkinScratch, SolverParams};
use fat_engine::physics::{
    PHYSICS_HZ, Physics, SkinPart, SoftBody, SoftBodyShape, prepare_soft_body_shape,
    spawn_soft_body_from_shape,
};
use rayon::prelude::*;
use std::time::Instant;

struct Asset {
    parts: Vec<SkinPart>,
    shape: SoftBodyShape,
    indices: Vec<u32>,
    rest: Vec<Vec3>,
    width: f32,
}

fn load(name: &str, scale: f32) -> Asset {
    let (doc, buffers, _) = gltf::import(format!("assets/{name}.glb")).expect("asset loads");
    let mut parts = Vec::new();
    let mut indices = Vec::new();
    let mut rest: Vec<Vec3> = Vec::new();
    for mesh in doc.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|b| Some(&buffers[b.index()]));
            let positions: Vec<Vec3> = reader
                .read_positions()
                .unwrap()
                .map(|p| Vec3::from(p) * scale)
                .collect();
            let part_indices: Vec<u32> = reader.read_indices().unwrap().into_u32().collect();
            let base = rest.len() as u32;
            indices.extend(part_indices.iter().map(|i| i + base));
            rest.extend(&positions);
            parts.push(SkinPart {
                mesh: Handle::default(),
                positions,
                normals: Vec::new(),
                indices: part_indices,
            });
        }
    }
    let shape = prepare_soft_body_shape(&parts).expect("lattice builds");
    let (lo, hi) = rest
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    Asset {
        parts,
        shape,
        indices,
        rest,
        width: hi.x - lo.x,
    }
}

/// A unit cube standing on the ground, subdivided so it has vertices all over its faces.
fn cube() -> Asset {
    const N: u32 = 8;
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for axis in 0..3 {
        for side in [-1.0f32, 1.0] {
            let base = positions.len() as u32;
            for i in 0..=N {
                for j in 0..=N {
                    let u = i as f32 / N as f32 - 0.5;
                    let v = j as f32 / N as f32 - 0.5;
                    let mut p = [0.0; 3];
                    p[axis] = 0.5 * side;
                    p[(axis + 1) % 3] = u;
                    p[(axis + 2) % 3] = v;
                    positions.push(Vec3::from_array(p) + Vec3::Y * 0.5);
                }
            }
            for i in 0..N {
                for j in 0..N {
                    let a = base + i * (N + 1) + j;
                    let (b, c, d) = (a + N + 1, a + N + 2, a + 1);
                    if side > 0.0 {
                        indices.extend([a, b, c, a, c, d]);
                    } else {
                        indices.extend([a, c, b, a, d, c]);
                    }
                }
            }
        }
    }
    let parts = vec![SkinPart {
        mesh: Handle::default(),
        positions: positions.clone(),
        normals: Vec::new(),
        indices: indices.clone(),
    }];
    let shape = prepare_soft_body_shape(&parts).expect("lattice builds");
    Asset {
        parts,
        shape,
        indices,
        rest: positions,
        width: 1.0,
    }
}

fn spawn(physics: &mut Physics, asset: &Asset, at: Vec3) -> SoftBody {
    let parts = asset
        .parts
        .iter()
        .map(|p| SkinPart {
            mesh: Handle::default(),
            positions: p.positions.clone(),
            normals: Vec::new(),
            indices: p.indices.clone(),
        })
        .collect();
    spawn_soft_body_from_shape(physics, &asset.shape, parts, at, Quat::IDENTITY).unwrap()
}

fn skin(physics: &Physics, body: &SoftBody) -> Vec<Vec3> {
    let mut out = Vec::new();
    physics
        .0
        .write_skin(body.handle, 1.0, &mut SkinScratch::default(), |_, p, _| out.push(p));
    out
}

fn volume(p: &[Vec3], indices: &[u32]) -> f32 {
    indices
        .chunks_exact(3)
        .map(|t| {
            let (a, b, c) = (p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]);
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

fn solid_angle(p: Vec3A, [a, b, c]: [Vec3A; 3]) -> f32 {
    let (a, b, c) = (a - p, b - p, c - p);
    let (la, lb, lc) = (a.length(), b.length(), c.length());
    let num = a.dot(b.cross(c));
    let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    2.0 * num.atan2(den)
}

fn point_triangle_distance(p: Vec3A, [a, b, c]: [Vec3A; 3]) -> f32 {
    // Ericson, Real-Time Collision Detection 5.1.5.
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (p - (a + ab * (d1 / (d1 - d3)))).length();
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (p - (a + ac * (d2 / (d2 - d6)))).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * t)).length();
    }
    let denom = 1.0 / (va + vb + vc);
    (p - (a + ab * (vb * denom) + ac * (vc * denom))).length()
}

/// Depths of the points of `a` that are inside the mesh `b`.
fn penetration(a: &[Vec3], b: &[Vec3], indices: &[u32]) -> Vec<f32> {
    let tris: Vec<[Vec3A; 3]> = indices
        .chunks_exact(3)
        .map(|t| [0, 1, 2].map(|k| Vec3A::from(b[t[k] as usize])))
        .collect();
    let (lo, hi) = b
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    a.par_iter()
        .filter(|p| p.cmpge(lo).all() && p.cmple(hi).all())
        .filter_map(|&p| {
            let p = Vec3A::from(p);
            let w: f32 = tris.iter().map(|&t| solid_angle(p, t)).sum::<f32>()
                / (4.0 * std::f32::consts::PI);
            (w > 0.5).then(|| {
                tris.iter()
                    .map(|&t| point_triangle_distance(p, t))
                    .fold(f32::MAX, f32::min)
            })
        })
        .collect()
}

/// Draws where the meshes cut the plane z = 0, seen from the front.
fn write_svg(path: &str, meshes: &[(&Vec<Vec3>, &Vec<u32>, &str)]) {
    let scale = 300.0;
    let mut body = String::new();
    for (p, indices, color) in meshes {
        let mut d = String::new();
        for t in indices.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| p[t[k] as usize]);
            let mut cut = Vec::new();
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                if (a.z < 0.0) != (b.z < 0.0) {
                    cut.push(a + (b - a) * (a.z / (a.z - b.z)));
                }
            }
            if let [a, b] = cut[..] {
                d += &format!(
                    "M{:.1} {:.1}L{:.1} {:.1}",
                    100.0 + a.x * scale,
                    700.0 - a.y * scale,
                    100.0 + b.x * scale,
                    700.0 - b.y * scale
                );
            }
        }
        body += &format!("<path d='{d}' stroke='{color}' stroke-width='2' fill='none'/>");
    }
    std::fs::write(
        path,
        format!(
            "<svg xmlns='http://www.w3.org/2000/svg' width='800' height='750' viewBox='-200 -50 1000 800'><rect x='-200' y='-50' width='1000' height='800' fill='white'/>{body}</svg>"
        ),
    )
    .unwrap();
}

fn world() -> Physics {
    let mut physics = Physics::default();
    let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f32>().ok());
    let p: &mut SolverParams = &mut physics.0.params;
    p.ground = Some(0.0);
    if let Some(v) = env("SUBSTEPS") {
        p.substeps = v as u32;
    }
    if let Some(v) = env("CELL") {
        p.cell_stiffness = v;
    }
    if let Some(v) = env("CONTACT") {
        p.contact_stiffness = v;
    }
    if let Some(v) = env("SEP") {
        p.separation_speed = v;
    }
    if let Some(v) = env("ANCHOR") {
        p.anchor_frequency = v;
    }
    if let Some(v) = env("DAMP") {
        p.deformation_damping = v;
    }
    if let Some(v) = env("SLEEP") {
        p.sleep_speed = v;
    }
    if let Some(v) = env("MAXDEF") {
        p.max_deformation = v;
    }
    if let Some(v) = env("VOLUME") {
        p.volume_stiffness = v;
    }
    physics
}

/// Presses `b` into `a` along x until their logic centers are `gap` widths apart.
fn run(a: &Asset, b: &Asset, gap: f32, label: &str) {
    let dt = 1.0 / PHYSICS_HZ as f32;
    let mut physics = world();
    let distance = gap * (a.width + b.width) * 0.5;
    let ba = spawn(&mut physics, a, Vec3::ZERO);
    let bb = spawn(&mut physics, b, Vec3::new(a.width + b.width, 0.0, 0.0) * 0.6);
    let mut cost = 0.0;
    let mut jitter: f32 = 0.0;
    // Slide in over half a second, then hold.
    let ticks = 240;
    for tick in 0..ticks {
        let t = (tick as f32 / 30.0).min(1.0);
        let x = (a.width + b.width) * 0.6 * (1.0 - t) + distance * t;
        physics
            .0
            .set_target(bb.handle, Vec3::new(x, 0.0, 0.0), Quat::IDENTITY);
        let start = Instant::now();
        physics.0.step(dt);
        cost += start.elapsed().as_secs_f64();
        if tick >= ticks - 30 {
            for body in [&ba, &bb] {
                for v in physics.0.node_velocities(body.handle) {
                    jitter = jitter.max(v.length());
                }
            }
        }
    }
    let asleep = [&ba, &bb]
        .iter()
        .filter(|b| physics.0.is_sleeping(b.handle))
        .count();
    let (sa, sb) = (skin(&physics, &ba), skin(&physics, &bb));
    let mut depths = penetration(&sa, &sb, &b.indices);
    depths.extend(penetration(&sb, &sa, &a.indices));
    depths.sort_by(f32::total_cmp);
    let max = depths.last().copied().unwrap_or(0.0);
    let p90 = if depths.is_empty() {
        0.0
    } else {
        depths[depths.len() * 9 / 10]
    };
    let vol_a = volume(&sa, &a.indices) / volume(&a.rest, &a.indices);
    let vol_b = volume(&sb, &b.indices) / volume(&b.rest, &b.indices);
    if let Ok(dir) = std::env::var("SVG") {
        let rest_b: Vec<Vec3> = b.rest.iter().map(|p| *p + Vec3::X * distance).collect();
        let outlines = [
            (&a.rest, &a.indices, "#bbb"),
            (&rest_b, &b.indices, "#bbb"),
            (&sa, &a.indices, "#c33"),
            (&sb, &b.indices, "#33c"),
        ];
        write_svg(&format!("{dir}/{}.svg", label.replace(' ', "_")), &outlines);
    }

    // Pull apart and see that the shapes come back.
    physics.0.set_target(
        bb.handle,
        Vec3::new(a.width + b.width, 0.0, 0.0),
        Quat::IDENTITY,
    );
    for _ in 0..120 {
        physics.0.step(dt);
    }
    let recover = skin(&physics, &ba)
        .iter()
        .zip(&a.rest)
        .map(|(p, r)| (*p - *r).length())
        .fold(0.0, f32::max);
    println!(
        "{label:>22}: pen {max:.3}/{p90:.3} ({} verts)  vol {vol_a:.2}/{vol_b:.2}  jitter {jitter:.3}/{asleep}  recover {recover:.3}  cost {:.2} ms",
        depths.len(),
        cost / ticks as f64 * 1000.0,
    );
}

/// A row of three bodies spaced `spacing` apart from the start, like the trees in the demo.
fn row(a: &Asset, spacing: f32, label: &str) {
    let dt = 1.0 / PHYSICS_HZ as f32;
    let mut physics = world();
    let count = std::env::var("ROWN").ok().and_then(|n| n.parse().ok()).unwrap_or(3);
    let bodies: Vec<SoftBody> = (0..count)
        .map(|i| {
            let x = if std::env::var("SLIDE").is_ok() { 2.0 } else { 1.0 };
            spawn(&mut physics, a, Vec3::X * spacing * i as f32 * x)
        })
        .collect();
    let mut jitter: f32 = 0.0;
    let mut fastest = (0, 0);
    let mut settled = None;
    let mut worst = 0.0f64;
    let ticks = std::env::var("TICKS").ok().and_then(|t| t.parse().ok()).unwrap_or(300);
    let start = Instant::now();
    let slide = std::env::var("SLIDE").is_ok();
    for tick in 0..ticks {
        if slide {
            let t = (tick as f32 / 60.0).min(1.0);
            for (i, body) in bodies.iter().enumerate() {
                let x = spacing * i as f32 * (2.0 - t);
                physics.0.set_target(body.handle, Vec3::X * x, Quat::IDENTITY);
            }
        }
        let t0 = Instant::now();
        physics.0.step(dt);
        worst = worst.max(t0.elapsed().as_secs_f64());
        if std::env::var("TRACE").is_ok() && tick % 60 == 0 {
            let t = std::mem::take(&mut physics.0.timings);
            let speed = bodies
                .iter()
                .flat_map(|b| physics.0.node_velocities(b.handle).iter().map(|v| v.length()))
                .fold(0.0, f32::max);
            let probe = physics.0.node_positions(bodies[1].handle)[0];
            println!(
                "  tick {tick}: {} contacts, max speed {speed:.3}, a node of body 1 at {:.3} {:.3} {:.3}",
                t.contact_count / 60,
                probe.x,
                probe.y,
                probe.z
            );
        }
        if settled.is_none() && bodies.iter().all(|b| physics.0.is_sleeping(b.handle)) {
            settled = Some(tick);
        }
        if tick >= ticks - 30 {
            for (bi, body) in bodies.iter().enumerate() {
                for (i, v) in physics.0.node_velocities(body.handle).iter().enumerate() {
                    if v.length() > jitter {
                        jitter = v.length();
                        fastest = (bi, i);
                    }
                }
            }
        }
    }
    let cost = start.elapsed().as_secs_f64() / ticks as f64 * 1000.0;
    let contacts = physics.0.timings.contact_count / ticks;
    let asleep = bodies.iter().filter(|b| physics.0.is_sleeping(b.handle)).count();
    let skins: Vec<Vec<Vec3>> = bodies.iter().map(|b| skin(&physics, b)).collect();
    let mut depths = penetration(&skins[0], &skins[1], &a.indices);
    depths.extend(penetration(&skins[1], &skins[0], &a.indices));
    let max = depths.iter().copied().fold(0.0, f32::max);
    let vol = volume(&skins[1], &a.indices) / volume(&a.rest, &a.indices);
    if let Ok(dir) = std::env::var("SVG") {
        let rest: Vec<Vec<Vec3>> = (0..3)
            .map(|i| a.rest.iter().map(|p| *p + Vec3::X * spacing * i as f32).collect())
            .collect();
        let outlines = [
            (&rest[0], &a.indices, "#bbb"),
            (&rest[1], &a.indices, "#bbb"),
            (&rest[2], &a.indices, "#bbb"),
            (&skins[0], &a.indices, "#c33"),
            (&skins[1], &a.indices, "#3a3"),
            (&skins[2], &a.indices, "#33c"),
        ];
        write_svg(&format!("{dir}/{}.svg", label.replace(' ', "_")), &outlines);
    }
    let node = physics.0.node_positions(bodies[fastest.0].handle)[fastest.1];
    println!(
        "{label:>22}: pen {max:.3}  vol middle {vol:.2}  jitter {jitter:.3}/{asleep} (body {} node at {:.2} {:.2} {:.2})  settled {settled:?}  cost {cost:.2} ms (worst {:.1}), {contacts} contacts",
        fastest.0, node.x, node.y, node.z, worst * 1000.0
    );
}

fn main() {
    let tree = load("tree", 1.0);
    let pumpkin = load("pumpkin", 1.0);
    let squish = load("squish1", 1.0);
    if std::env::var("SIZES").is_ok() {
        for (n, a) in [("tree", &tree), ("pumpkin", &pumpkin), ("squish1", &squish)] {
            println!("{n}: width {:.2}, h {:.3}", a.width, a.shape.0.h);
        }
    }
    if let Ok(name) = std::env::var("ASSET") {
        let asset = load(&name, 1.0);
        println!("{name}: width {:.2}", asset.width);
        run(&asset, &asset, 0.7, &format!("{name} pair 0.7"));
        row(&asset, 1.0, &format!("{name} row 1.0"));
        row(&asset, asset.width * 0.8, &format!("{name} row 0.8w"));
        return;
    }
    if std::env::var("BIGROW").is_ok() {
        row(&load("tree", 1.5), 1.0, "tree x1.5 row 1.0");
        return;
    }
    if std::env::var("CUBES").is_ok() {
        let cube = cube();
        run(&cube, &cube, 0.6, "cube-cube 0.6");
        row(&cube, 0.6, "cube row 0.6");
        return;
    }
    row(&load("tree", 1.5), 1.0, "tree x1.5 row 1.0");
    row(&tree, 1.0, "tree row 1.0");
    row(&pumpkin, 1.0, "pumpkin row 1.0");
    if std::env::var("ROWS").is_ok() {
        return;
    }
    run(&tree, &tree, 0.7, "tree-tree 0.7");
    run(&pumpkin, &pumpkin, 0.6, "pumpkin-pumpkin 0.6");
    run(&pumpkin, &squish, 0.6, "pumpkin-squish1 0.6");
    run(&squish, &squish, 0.5, "squish1-squish1 0.5");
}
