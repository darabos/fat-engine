//! Headless benchmark of the demo scene from `assets/scripts/logic.lua`.
//!
//!     cargo run --release --example physics_bench
//!
//! Prints the time to build each asset's lattice, then per-tick physics and skinning costs while
//! the player plows through the scene, and while every body is kicked awake at once.

use bevy::prelude::*;
use fat_engine::physics::solver::SkinScratch;
use fat_engine::physics::{
    PHYSICS_HZ, Physics, SkinPart, SoftBody, spawn_soft_body_from_shape,
};
use std::collections::HashMap;
use std::time::{Duration, Instant};

fn load_parts(name: &str) -> Vec<SkinPart> {
    let (doc, buffers, _) = gltf::import(format!("assets/{name}.glb")).expect("asset loads");
    let mut parts = Vec::new();
    for mesh in doc.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|b| Some(&buffers[b.index()]));
            parts.push(SkinPart {
                mesh: Handle::default(),
                positions: reader.read_positions().unwrap().map(Vec3::from).collect(),
                normals: reader
                    .read_normals()
                    .map(|n| n.map(Vec3::from).collect())
                    .unwrap_or_default(),
                indices: reader.read_indices().unwrap().into_u32().collect(),
            });
        }
    }
    parts
}

struct Stats {
    physics: Vec<f64>,
    skin: Vec<f64>,
    awake: Vec<usize>,
}

impl Stats {
    fn report(&self, label: &str, physics: &mut Physics) {
        self.print(label);
        let t = std::mem::take(&mut physics.0.timings);
        let n = self.physics.len() as f64;
        println!(
            "            detect {:.2} ms, bodies {:.2} ms, contacts {:.2} ms; {:.0} contacts, {:.0} ground",
            t.detect / n * 1000.0,
            t.bodies / n * 1000.0,
            t.contacts / n * 1000.0,
            t.contact_count as f64 / n,
            t.ground_count as f64 / n,
        );
    }

    fn print(&self, label: &str) {
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64 * 1000.0;
        let p95 = |v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(f64::total_cmp);
            s[s.len() * 95 / 100] * 1000.0
        };
        println!(
            "{label:>10}: physics {:.2} ms (p95 {:.2}), skin {:.2} ms (p95 {:.2}), awake {:.1}",
            mean(&self.physics),
            p95(&self.physics),
            mean(&self.skin),
            p95(&self.skin),
            self.awake.iter().sum::<usize>() as f64 / self.awake.len() as f64,
        );
    }
}

fn main() {
    let mut shapes = HashMap::new();
    let mut parts_of = HashMap::new();
    // The scales `logic.lua` uses.
    for (name, scale) in [
        ("tree", 1.0),
        ("tree", 1.5),
        ("pumpkin", 1.2),
        ("beholder", 1.2),
        ("squish1", 1.5),
    ] {
        let mut parts = load_parts(name);
        for part in &mut parts {
            for p in &mut part.positions {
                *p *= scale;
            }
        }
        let start = Instant::now();
        let mut lattice = fat_engine::physics::lattice_params();
        if let Some(cells) = std::env::var("CELLS").ok().and_then(|s| s.parse().ok()) {
            lattice.cells_across = cells;
        }
        if let Some(r) = std::env::var("MAXR").ok().and_then(|s| s.parse().ok()) {
            lattice.max_node_radius = r;
        }
        let shape = fat_engine::physics::prepare_soft_body_shape_with(&parts, &lattice)
            .expect("lattice builds");
        let s = &shape.0;
        println!(
            "{name:>9} x{scale}: built in {:>4.0} ms, {} vertices, {} nodes, {} cells, {} spheres",
            start.elapsed().as_secs_f64() * 1000.0,
            s.skin.len(),
            s.rest.len(),
            s.cells.len(),
            s.colliders.len(),
        );
        shapes.insert((name, scale.to_bits()), shape);
        parts_of.insert((name, scale.to_bits()), parts);
    }

    let mut physics = Physics::default();
    physics.0.params.ground = Some(0.0);
    let env = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f32>().ok());
    if let Some(v) = env("SUBSTEPS") {
        physics.0.params.substeps = v as u32;
    }
    if let Some(v) = env("CELL") {
        physics.0.params.cell_stiffness = v;
    }
    if let Some(v) = env("CONTACT") {
        physics.0.params.contact_stiffness = v;
    }
    if let Some(v) = env("VOLUME") {
        physics.0.params.volume_stiffness = v;
    }
    if let Some(v) = env("MAXDEF") {
        physics.0.params.max_deformation = v;
    }
    let mut bodies: Vec<SoftBody> = Vec::new();
    let mut spawn = |physics: &mut Physics, name: &'static str, scale: f32, x: f32, y: f32| {
        let key = (name, f32::to_bits(scale));
        let parts = parts_of[&key]
            .iter()
            .map(|p| SkinPart {
                mesh: Handle::default(),
                positions: p.positions.clone(),
                normals: p.normals.clone(),
                indices: p.indices.clone(),
            })
            .collect();
        let body = spawn_soft_body_from_shape(
            physics,
            &shapes[&key],
            parts,
            Vec3::new(x, 0.0, y),
            Quat::IDENTITY,
        )
        .expect("body spawns");
        bodies.push(body);
    };
    const SIZE: i32 = 10;
    for i in 1..SIZE - 1 {
        let (i, end) = (i as f32, (SIZE - 1) as f32);
        spawn(&mut physics, "tree", 1.5, i, 0.0);
        spawn(&mut physics, "tree", 1.0, i, end);
        spawn(&mut physics, "tree", 1.0, 0.0, i);
        spawn(&mut physics, "tree", 1.0, end, i);
    }
    for i in 3..SIZE - 1 {
        let name = if i % 2 == 0 { "pumpkin" } else { "beholder" };
        spawn(&mut physics, name, 1.2, i as f32, i as f32);
    }
    spawn(&mut physics, "tree", 1.0, 5.0, 3.0);
    spawn(&mut physics, "squish1", 1.5, 1.0, 1.0);
    let player = bodies.len() - 1;
    println!("{} bodies", bodies.len());

    let dt = 1.0 / PHYSICS_HZ as f32;
    let mut scratch = SkinScratch::default();
    let mut sink = Vec3::ZERO;
    let mut run = |physics: &mut Physics,
                   bodies: &mut Vec<SoftBody>,
                   ticks: usize,
                   mut each: Box<dyn FnMut(usize, &mut Physics, &mut Vec<SoftBody>)>|
     -> Stats {
        let mut stats = Stats {
            physics: Vec::new(),
            skin: Vec::new(),
            awake: Vec::new(),
        };
        for tick in 0..ticks {
            each(tick, physics, bodies);
            for body in bodies.iter() {
                physics
                    .0
                    .set_target(body.handle, body.position, body.rotation);
            }
            let start = Instant::now();
            physics.0.step(dt);
            stats.physics.push(start.elapsed().as_secs_f64());
            let start = Instant::now();
            let mut awake = 0;
            for body in bodies.iter() {
                if physics.0.is_sleeping(body.handle) {
                    continue;
                }
                awake += 1;
                physics
                    .0
                    .write_skin(body.handle, 0.5, &mut scratch, |_, p, n| sink += p + n);
            }
            stats.skin.push(start.elapsed().as_secs_f64());
            stats.awake.push(awake);
        }
        stats
    };

    let settle = run(&mut physics, &mut bodies, 240, Box::new(|_, _, _| {}));
    settle.report("settle", &mut physics);
    let idle = run(&mut physics, &mut bodies, 120, Box::new(|_, _, _| {}));
    idle.report("idle", &mut physics);
    for body in &bodies {
        if !physics.0.is_sleeping(body.handle) {
            let v = physics.0.node_velocities(body.handle);
            let max = v.iter().map(|v| v.length()).fold(0.0, f32::max);
            println!("    awake at {}: max speed {max:.4}", body.position);
        }
    }

    // The player glides along the diagonal and into the trees, like the Lua script moves it.
    let mut path = vec![Vec2::new(1.0, 1.0)];
    for k in 2..=8 {
        path.push(Vec2::new(k as f32, k as f32 - 1.0));
        path.push(Vec2::new(k as f32, k as f32));
    }
    path.push(Vec2::new(8.5, 8.0));
    path.push(Vec2::new(8.0, 8.0));
    path.push(Vec2::new(8.0, 0.6));
    let mut render = Vec2::new(1.0, 1.0);
    let deepest = std::rc::Rc::new(std::cell::Cell::new(0.0f32));
    let deepest_in = deepest.clone();
    let roam = run(
        &mut physics,
        &mut bodies,
        path.len() * 30,
        Box::new(move |tick, physics, bodies| {
            if tick % 5 == 0 {
                // How deep the player's surface sits inside anything else.
                let mine = physics.0.colliders(bodies[player].handle);
                for (k, other) in bodies.iter().enumerate() {
                    if k == player {
                        continue;
                    }
                    for (c, r) in physics.0.colliders(other.handle) {
                        for &(p, rp) in &mine {
                            let depth = r + rp - (c - p).length();
                            if depth > deepest_in.get() {
                                deepest_in.set(depth);
                            }
                        }
                    }
                }
            }
            let goal = path[tick / 30];
            render = render * 0.9 + goal * 0.1;
            let body = &mut bodies[player];
            body.position = Vec3::new(render.x, 0.0, render.y);
        }),
    );
    roam.report("roam", &mut physics);
    println!("            deepest player overlap {:.3}", deepest.get());

    let kick = run(
        &mut physics,
        &mut bodies,
        240,
        Box::new(|tick, physics, bodies| {
            if tick % 30 == 0 {
                for body in bodies.iter() {
                    physics.0.apply_impulse(body.handle, Vec3::new(0.5, 1.0, -0.5));
                }
            }
        }),
    );
    kick.report("all awake", &mut physics);
    std::hint::black_box(sink);
    let _ = Duration::ZERO;
}
