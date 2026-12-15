//! Soft bodies for Bevy: each mesh rides a lattice simulated by [`solver::SoftWorld`].

pub mod lattice;
pub mod solver;

use bevy::prelude::*;
use bevy::render::mesh::VertexAttributeValues;
use lattice::{LatticeParams, Shape};
use solver::{BodyHandle, SkinScratch, SoftWorld, SolverParams};
use rayon::prelude::*;
use std::sync::Arc;

/// Physics ticks per second. Rendering interpolates between ticks.
pub const PHYSICS_HZ: f64 = 60.0;

pub fn lattice_params() -> LatticeParams {
    LatticeParams {
        cells_across: 10.0,
        ..default()
    }
}

pub fn solver_params() -> SolverParams {
    SolverParams { ..default() }
}

#[derive(Resource)]
pub struct Physics(pub SoftWorld);

impl Default for Physics {
    fn default() -> Self {
        Self(SoftWorld::new(solver_params()))
    }
}

/// One render mesh of a body, with the geometry it contributes to the shared skin.
pub struct SkinPart {
    pub mesh: Handle<Mesh>,
    pub positions: Vec<Vec3>,
    /// Rest normals; recomputed from the triangles when empty.
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}

struct SkinSlice {
    mesh: Handle<Mesh>,
    start: usize,
    len: usize,
    derived: Vec<DerivedMesh>,
}

/// A mesh made of copies of a part's vertices, deformed along with it.
struct DerivedMesh {
    mesh: Handle<Mesh>,
    /// For each vertex of the mesh, the part vertex it copies.
    source: Vec<u32>,
}

#[derive(Component)]
pub struct SoftBody {
    pub handle: BodyHandle,
    pub position: Vec3,
    pub rotation: Quat,
    slices: Vec<SkinSlice>,
    /// The simulation version last written to the meshes.
    synced: Option<u64>,
    skin_positions: Vec<[f32; 3]>,
    skin_normals: Vec<[f32; 3]>,
}

impl SoftBody {
    /// Deforms `mesh` with part `part` (in the order the parts were given): vertex `i` of `mesh`
    /// gets the position and normal of the part's vertex `source[i]`. For extra geometry that
    /// rides the surface, such as fur.
    pub fn add_derived_mesh(&mut self, part: usize, mesh: Handle<Mesh>, source: Vec<u32>) {
        let slice = &mut self.slices[part];
        assert!(
            source.iter().all(|&i| (i as usize) < slice.len),
            "derived mesh copies a vertex its part does not have"
        );
        slice.derived.push(DerivedMesh { mesh, source });
        // Written at the next sync, even if the body is asleep.
        self.synced = None;
    }
}

/// Geometry-derived lattice shared by every instance of the same asset.
#[derive(Clone)]
pub struct SoftBodyShape(pub Arc<Shape>);

pub struct SoftBodyPlugin;

impl Plugin for SoftBodyPlugin {
    fn build(&self, app: &mut App) {
        let mut physics = Physics::default();
        physics.0.params.ground = Some(0.0);
        app.insert_resource(physics)
            .insert_resource(Time::<Fixed>::from_hz(PHYSICS_HZ))
            .add_systems(FixedUpdate, step_physics)
            .add_systems(PostUpdate, sync_meshes);
    }
}

fn combine_parts(parts: &[SkinPart]) -> (Vec<Vec3>, Vec<Vec3>, Vec<[u32; 3]>) {
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut triangles = Vec::new();
    let all_normals = parts
        .iter()
        .all(|p| p.normals.len() == p.positions.len());
    for part in parts {
        let offset = vertices.len() as u32;
        vertices.extend_from_slice(&part.positions);
        if all_normals {
            normals.extend_from_slice(&part.normals);
        }
        for t in part.indices.chunks_exact(3) {
            triangles.push([t[0] + offset, t[1] + offset, t[2] + offset]);
        }
    }
    (vertices, normals, triangles)
}

pub fn prepare_soft_body_shape(parts: &[SkinPart]) -> Option<SoftBodyShape> {
    prepare_soft_body_shape_with(parts, &lattice_params())
}

pub fn prepare_soft_body_shape_with(
    parts: &[SkinPart],
    params: &LatticeParams,
) -> Option<SoftBodyShape> {
    let (vertices, normals, triangles) = combine_parts(parts);
    Shape::build(&vertices, &normals, &triangles, params).map(|s| SoftBodyShape(Arc::new(s)))
}

pub fn spawn_soft_body_from_shape(
    physics: &mut Physics,
    shape: &SoftBodyShape,
    parts: Vec<SkinPart>,
    position: Vec3,
    rotation: Quat,
) -> Option<SoftBody> {
    let mut slices = Vec::with_capacity(parts.len());
    let mut start = 0;
    for part in parts {
        slices.push(SkinSlice {
            mesh: part.mesh,
            start,
            len: part.positions.len(),
            derived: Vec::new(),
        });
        start += part.positions.len();
    }
    if start != shape.0.skin.len() {
        return None;
    }
    let handle = physics.0.insert(shape.0.clone(), position, rotation);
    Some(SoftBody {
        handle,
        position,
        rotation,
        slices,
        synced: None,
        skin_positions: vec![[0.0; 3]; start],
        skin_normals: vec![[0.0; 3]; start],
    })
}

pub fn spawn_soft_body(
    physics: &mut Physics,
    parts: Vec<SkinPart>,
    position: Vec3,
    rotation: Quat,
) -> Option<SoftBody> {
    let shape = prepare_soft_body_shape(&parts)?;
    spawn_soft_body_from_shape(physics, &shape, parts, position, rotation)
}

pub fn step_physics(time: Res<Time<Fixed>>, mut physics: ResMut<Physics>, bodies: Query<&SoftBody>) {
    let world = &mut physics.0;
    for body in &bodies {
        world.set_target(body.handle, body.position, body.rotation);
    }
    world.step(time.delta_secs());
}

fn sync_meshes(
    time: Res<Time<Fixed>>,
    physics: Res<Physics>,
    mut bodies: Query<&mut SoftBody>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut drawn: Query<&mut Mesh3d>,
) {
    let alpha = time.overstep_fraction();
    let world = &physics.0;
    // Sleeping bodies that were already drawn at rest need nothing.
    let mut stale: Vec<Mut<SoftBody>> = bodies
        .iter_mut()
        .filter(|body| {
            !world.is_sleeping(body.handle) || body.synced != Some(world.version(body.handle))
        })
        .collect();
    stale
        .par_iter_mut()
        .for_each_init(SkinScratch::default, |scratch, body| {
            let body = &mut **body;
            world.write_skin_into(
                body.handle,
                alpha,
                scratch,
                &mut body.skin_positions,
                &mut body.skin_normals,
            );
            body.synced = Some(world.version(body.handle));
        });
    let mut rewritten = bevy::platform::collections::HashSet::new();
    for body in &stale {
        for slice in &body.slices {
            rewritten.insert(slice.mesh.id());
            let Some(mesh) = meshes.get_mut(&slice.mesh) else {
                continue;
            };
            let range = slice.start..slice.start + slice.len;
            let positions = &body.skin_positions[range.clone()];
            let normals = &body.skin_normals[range];
            write_attribute(mesh, Mesh::ATTRIBUTE_POSITION, positions);
            write_attribute(mesh, Mesh::ATTRIBUTE_NORMAL, normals);
            for derived in &slice.derived {
                rewritten.insert(derived.mesh.id());
                let Some(mesh) = meshes.get_mut(&derived.mesh) else {
                    continue;
                };
                gather_attribute(mesh, Mesh::ATTRIBUTE_POSITION, positions, &derived.source);
                gather_attribute(mesh, Mesh::ATTRIBUTE_NORMAL, normals, &derived.source);
            }
        }
    }
    // A rewritten mesh is uploaded again, maybe elsewhere in the GPU buffers it shares with
    // other meshes. Bevy only looks up where a mesh's vertices are when the entity drawing it
    // changes, so without this, when many bodies wake at once, they are drawn for one frame
    // with each other's vertices.
    if !rewritten.is_empty() {
        for mut mesh in &mut drawn {
            if rewritten.contains(&mesh.id()) {
                mesh.set_changed();
            }
        }
    }
}

/// Overwrites a vertex attribute in place, without reallocating it.
fn write_attribute(
    mesh: &mut Mesh,
    attribute: bevy::render::mesh::MeshVertexAttribute,
    values: &[[f32; 3]],
) {
    if let Some(VertexAttributeValues::Float32x3(existing)) = mesh.attribute_mut(attribute) {
        if existing.len() == values.len() {
            existing.copy_from_slice(values);
            return;
        }
    }
    mesh.insert_attribute(attribute, values.to_vec());
}

/// Overwrites a vertex attribute in place with `values[source[i]]` for each vertex `i`.
fn gather_attribute(
    mesh: &mut Mesh,
    attribute: bevy::render::mesh::MeshVertexAttribute,
    values: &[[f32; 3]],
    source: &[u32],
) {
    if let Some(VertexAttributeValues::Float32x3(existing)) = mesh.attribute_mut(attribute) {
        if existing.len() == source.len() {
            for (out, &i) in existing.iter_mut().zip(source) {
                *out = values[i as usize];
            }
            return;
        }
    }
    let gathered: Vec<[f32; 3]> = source.iter().map(|&i| values[i as usize]).collect();
    mesh.insert_attribute(attribute, gathered);
}

#[cfg(test)]
mod tests;
