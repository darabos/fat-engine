//! Shell and fin fur.
//!
//! Every surface gets extra geometry when it is loaded: stacked copies of itself (shells), and a
//! quad standing up from every edge (fins). All of it is made of copies of the surface's own
//! vertices, so the soft body deforms it along with the surface (see
//! [`crate::physics::SoftBody::add_derived_mesh`]). The vertex shader pushes each vertex out
//! along its deformed normal by its height in the fur, and the fragment shader cuts the strands
//! out of the layers. Shells make the fur seen from above; fins fill in the silhouettes, where
//! the gaps between shells would show.

use crate::slime::ATTRIBUTE_REST_POSITION;
use bevy::pbr::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
};
use bevy::prelude::*;
use bevy::render::mesh::{
    Indices, MeshVertexAttribute, MeshVertexBufferLayoutRef, PrimitiveTopology,
    VertexAttributeValues,
};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{
    AsBindGroup, RenderPipelineDescriptor, ShaderRef, ShaderType, SpecializedMeshPipelineError,
    VertexFormat,
};
use std::collections::{HashMap, HashSet};

/// Height in the fur (0 at the skin, 1 at the tips), position along a fin's edge in strand
/// spacings, and a random number per fin.
pub const ATTRIBUTE_FUR: MeshVertexAttribute =
    MeshVertexAttribute::new("Fur", 988_540_918, VertexFormat::Float32x3);

/// Number of shells above the skin.
pub const SHELL_COUNT: usize = 8;

pub type FurMaterial = ExtendedMaterial<StandardMaterial, FurExtension>;

mod shader_types {
    // encase_derive generates per-field `check` functions that are intentionally
    // consumed at compile time but reported as dead code by rustc.
    #![allow(dead_code)]

    use super::*;

    #[derive(Clone, Copy, Debug, Reflect, ShaderType)]
    pub struct FurParams {
        /// Length of the longest strands, in world units.
        pub length: f32,
        /// Distance between strands, in world units.
        pub strand_spacing: f32,
        /// Strand radius at the root, relative to the spacing.
        pub thickness: f32,
        /// How far the tips sag downward, relative to the length.
        pub droop: f32,
        /// Brightness at the roots, where the strands shade each other.
        pub root_shade: f32,
        /// 1 for fins, 0 for shells.
        pub is_fin: u32,
    }
}

pub use shader_types::FurParams;

impl Default for FurParams {
    fn default() -> Self {
        Self {
            length: 0.07,
            strand_spacing: 0.022,
            thickness: 0.35,
            droop: 0.35,
            root_shade: 0.45,
            is_fin: 0,
        }
    }
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct FurExtension {
    #[uniform(100)]
    pub params: FurParams,
}

impl MaterialExtension for FurExtension {
    fn vertex_shader() -> ShaderRef {
        "shaders/fur.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/fur.wgsl".into()
    }

    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let extra = layout.0.get_layout(&[
            ATTRIBUTE_REST_POSITION.at_shader_location(8),
            ATTRIBUTE_FUR.at_shader_location(9),
        ])?;
        descriptor.vertex.buffers[0].attributes.extend(extra.attributes);
        Ok(())
    }
}

/// The fur geometry of one surface. Vertex `i` of each mesh is a copy of surface vertex
/// `source[i]`.
pub struct FurGeometry {
    pub shells: Mesh,
    pub shell_source: Vec<u32>,
    pub fins: Mesh,
    pub fin_source: Vec<u32>,
}

/// Builds shells and fins for a triangle mesh. `positions` are the rest positions (as scaled for
/// the body), `normals` the rest normals, if any; the deformed ones are written later anyway.
pub fn build_fur(
    source: &Mesh,
    positions: &[Vec3],
    normals: &[Vec3],
    indices: &[u32],
    params: &FurParams,
) -> FurGeometry {
    let n = positions.len() as u32;

    let mut shell_source = Vec::with_capacity(positions.len() * SHELL_COUNT);
    let mut shell_fur = Vec::with_capacity(shell_source.capacity());
    let mut shell_indices = Vec::with_capacity(indices.len() * SHELL_COUNT);
    for layer in 1..=SHELL_COUNT {
        let height = layer as f32 / SHELL_COUNT as f32;
        let offset = shell_source.len() as u32;
        shell_source.extend(0..n);
        shell_fur.extend(std::iter::repeat_n([height, 0.0, 0.0], n as usize));
        shell_indices.extend(indices.iter().map(|&i| i + offset));
    }

    // One fin per edge. Edges are told apart by their vertex indices, so a hard edge, where the
    // surface has two copies of each vertex, gets two fins splayed along the two normals.
    let mut edges = HashSet::new();
    let mut fin_source = Vec::new();
    let mut fin_fur = Vec::new();
    let mut fin_indices = Vec::new();
    for triangle in indices.chunks_exact(3) {
        for (a, b) in [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ] {
            if a == b || !edges.insert((a.min(b), a.max(b))) {
                continue;
            }
            let along =
                positions[a as usize].distance(positions[b as usize]) / params.strand_spacing;
            let seed = hash(fin_source.len() as u32);
            let base = fin_source.len() as u32;
            fin_source.extend([a, b, b, a]);
            fin_fur.extend([
                [0.0, 0.0, seed],
                [0.0, along, seed],
                [1.0, along, seed],
                [1.0, 0.0, seed],
            ]);
            fin_indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    let make = |copy_of: &[u32], fur: Vec<[f32; 3]>, triangles: Vec<u32>| {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        let gather3 = |values: &[Vec3]| -> Vec<[f32; 3]> {
            copy_of
                .iter()
                .map(|&i| values.get(i as usize).copied().unwrap_or(Vec3::Y).to_array())
                .collect()
        };
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, gather3(positions));
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, gather3(normals));
        mesh.insert_attribute(ATTRIBUTE_REST_POSITION, gather3(positions));
        mesh.insert_attribute(ATTRIBUTE_FUR, fur);
        // The fur takes its color from wherever on the surface it grows.
        for attribute in [Mesh::ATTRIBUTE_UV_0, Mesh::ATTRIBUTE_COLOR] {
            if let Some(values) = source.attribute(attribute).and_then(|v| gather(v, copy_of)) {
                mesh.insert_attribute(attribute, values);
            }
        }
        mesh.insert_indices(Indices::U32(triangles));
        mesh
    };
    FurGeometry {
        shells: make(&shell_source, shell_fur, shell_indices),
        fins: make(&fin_source, fin_fur, fin_indices),
        shell_source,
        fin_source,
    }
}

fn gather(values: &VertexAttributeValues, source: &[u32]) -> Option<VertexAttributeValues> {
    fn pick<T: Copy>(values: &[T], source: &[u32]) -> Vec<T> {
        source.iter().map(|&i| values[i as usize]).collect()
    }
    Some(match values {
        VertexAttributeValues::Float32x2(v) => VertexAttributeValues::Float32x2(pick(v, source)),
        VertexAttributeValues::Float32x3(v) => VertexAttributeValues::Float32x3(pick(v, source)),
        VertexAttributeValues::Float32x4(v) => VertexAttributeValues::Float32x4(pick(v, source)),
        _ => return None,
    })
}

/// A number in [0, 1) from an integer.
fn hash(x: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h >> 8) as f32 / (1 << 24) as f32
}

/// Shell and fin materials, one pair per surface material, shared by every body.
#[derive(Resource, Default)]
pub struct FurMaterials {
    by_base: HashMap<AssetId<StandardMaterial>, (Handle<FurMaterial>, Handle<FurMaterial>)>,
    pub params: FurParams,
}

impl FurMaterials {
    /// The shell and fin materials for fur growing on a surface of `base`.
    pub fn get(
        &mut self,
        base: &Handle<StandardMaterial>,
        standard_materials: &Assets<StandardMaterial>,
        fur_materials: &mut Assets<FurMaterial>,
    ) -> (Handle<FurMaterial>, Handle<FurMaterial>) {
        let params = self.params;
        self.by_base
            .entry(base.id())
            .or_insert_with(|| {
                let base = standard_materials.get(base).cloned().unwrap_or_default();
                let surface = StandardMaterial {
                    perceptual_roughness: 0.85,
                    reflectance: 0.2,
                    metallic: 0.0,
                    // Strands are cut out in the shader; the layers themselves are opaque.
                    alpha_mode: AlphaMode::Opaque,
                    // The layers have no tangents, and their normals are the skin's.
                    normal_map_texture: None,
                    double_sided: false,
                    ..base
                };
                let shells = fur_materials.add(FurMaterial {
                    base: surface.clone(),
                    extension: FurExtension { params },
                });
                let fins = fur_materials.add(FurMaterial {
                    // Fins are seen from both sides, lit as the skin they grow from.
                    base: StandardMaterial {
                        cull_mode: None,
                        ..surface
                    },
                    extension: FurExtension {
                        params: FurParams { is_fin: 1, ..params },
                    },
                });
                (shells, fins)
            })
            .clone()
    }
}

pub struct FurPlugin;

impl Plugin for FurPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<FurMaterial> {
            // The skin underneath casts the shadows.
            prepass_enabled: false,
            shadows_enabled: false,
            ..default()
        })
        .init_resource::<FurMaterials>();
    }
}
