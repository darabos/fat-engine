//! Scratch harness for choosing solver parameters. For each configuration it reports:
//! - sag: how far a lone tree's skin hangs off its rest pose under gravity,
//! - jitter: the fastest node of squeezed rows of trees after a few seconds, and how many slept,
//! - overlap: how deep one squeezed tree's skin ends up inside its neighbor's spheres,
//! - cost: physics time per tick for the squeezed rows.
//!
//!     cargo run --example tune

use bevy::math::Vec3A;
use bevy::prelude::*;
use fat_engine::physics::lattice::LatticeParams;
use fat_engine::physics::solver::{SkinScratch, SolverParams};
use fat_engine::physics::{
    PHYSICS_HZ, Physics, SkinPart, SoftBody, SoftBodyShape, lattice_params,
    prepare_soft_body_shape_with, spawn_soft_body_from_shape,
};
use std::time::Instant;

fn load_parts(name: &str) -> Vec<SkinPart> {
    let (doc, buffers, _) = gltf::import(format!("assets/{name}.glb")).expect("asset loads");
    let mut parts = Vec::new();
    for mesh in doc.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|b| Some(&buffers[b.index()]));
            parts.push(SkinPart {
                mesh: Handle::default(),
                positions: reader.read_positions().unwrap().map(Vec3::from).collect(),
                normals: Vec::new(),
                indices: reader.read_indices().unwrap().into_u32().collect(),
            });
        }
    }
    parts
}

fn spawn(physics: &mut Physics, shape: &SoftBodyShape, parts: &[SkinPart], at: Vec3) -> SoftBody {
    let parts = parts
        .iter()
        .map(|p| SkinPart {
            mesh: Handle::default(),
            positions: p.positions.clone(),
            normals: Vec::new(),
            indices: p.indices.clone(),
        })
        .collect();
    spawn_soft_body_from_shape(physics, shape, parts, at, Quat::IDENTITY).unwrap()
}

fn skin(physics: &Physics, body: &SoftBody) -> Vec<Vec3> {
    let mut out = Vec::new();
    physics
        .0
        .write_skin(body.handle, 1.0, &mut SkinScratch::default(), |_, p, _| out.push(p));
    out
}

fn world(params: SolverParams) -> Physics {
    let mut physics = Physics::default();
    physics.0.params = params;
    physics.0.params.ground = Some(0.0);
    physics
}

fn run(params: SolverParams, lattice: LatticeParams, label: &str, parts: &[SkinPart]) {
    let shape = prepare_soft_body_shape_with(parts, &lattice).unwrap();
    let dt = 1.0 / PHYSICS_HZ as f32;

    let mut physics = world(params);
    let lone = spawn(&mut physics, &shape, parts, Vec3::ZERO);
    for _ in 0..180 {
        physics.0.step(dt);
    }
    let sag = skin(&physics, &lone)
        .iter()
        .zip(&parts.iter().flat_map(|p| p.positions.clone()).collect::<Vec<_>>())
        .map(|(p, r)| (*p - *r).length())
        .fold(0.0, f32::max);

    let mut jitter = String::new();
    let mut cost = 0.0;
    let mut overlap = 0.0;
    for axis in [Vec3::X, Vec3::Z] {
        let mut physics = world(params);
        let bodies: Vec<_> = (0..3)
            .map(|i| spawn(&mut physics, &shape, parts, axis * i as f32))
            .collect();
        let start = Instant::now();
        let mut max: f32 = 0.0;
        for tick in 0..300 {
            physics.0.step(dt);
            if tick >= 240 {
                for b in &bodies {
                    for v in physics.0.node_velocities(b.handle) {
                        max = max.max(v.length());
                    }
                }
            }
        }
        cost += start.elapsed().as_secs_f64() / 600.0 * 1000.0;
        let asleep = bodies
            .iter()
            .filter(|b| physics.0.is_sleeping(b.handle))
            .count();
        jitter += &format!(" {max:.3}/{asleep}");
        let spheres = physics.0.colliders(bodies[1].handle);
        let deepest = skin(&physics, &bodies[0])
            .iter()
            .map(|&p| {
                spheres
                    .iter()
                    .map(|&(c, r)| r - (Vec3A::from(p) - c).length())
                    .fold(0.0, f32::max)
            })
            .fold(0.0, f32::max);
        overlap += deepest / 2.0;
    }
    println!(
        "{label:>34}: sag {sag:.3}  jitter{jitter}  overlap {overlap:.3}  cost {cost:.2} ms/tick (3 bodies)"
    );
}

fn main() {
    let parts = load_parts(&std::env::var("ASSET").unwrap_or("tree".into()));
    let base = SolverParams::default();
    let lattice = lattice_params();
    let configs: Vec<(&str, SolverParams)> = vec![
        ("default", base),
        ("contact 0.2", SolverParams { contact_stiffness: 0.2, ..base }),
    ];
    for (label, params) in configs {
        run(params, lattice, label, &parts);
    }
    for cells in [12.0, 14.0] {
        let lattice = LatticeParams { cells_across: cells, ..lattice };
        run(base, lattice, &format!("{cells} cells across"), &parts);

    }
    for spacing in [0.5, 0.9] {
        let lattice = LatticeParams { surface_spacing: spacing, ..lattice };
        run(base, lattice, &format!("surface spacing {spacing}"), &parts);
    }
}
