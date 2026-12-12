//! Cartoon look: three flat tones per material and black ink lines of varying width.
//!
//! The lines come from the depth and normal prepasses, so the camera needs [`ToonCamera`].
use bevy::core_pipeline::prepass::{DepthPrepass, NormalPrepass};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderRef, ShaderType};

pub type ToonMaterial = ExtendedMaterial<StandardMaterial, ToonExtension>;

mod shader_types {
    // encase_derive generates per-field `check` functions that rustc reports as dead code.
    #![allow(dead_code)]

    use super::*;

    #[derive(Clone, Copy, Debug, Reflect, ShaderType)]
    pub struct ToonParams {
        /// Multiplies the base color in shadow.
        pub shadow_color: LinearRgba,
        pub highlight_color: LinearRgba,
        pub line_color: LinearRgba,
        pub shadow_strength: f32,
        pub highlight_strength: f32,
        pub shadow_threshold: f32,
        pub highlight_threshold: f32,
        pub highlight_shininess: f32,
        /// Ink width in pixels at `reference_distance`.
        pub outline_width: f32,
        pub crease_width: f32,
        pub reference_distance: f32,
        pub depth_threshold: f32,
        pub crease_threshold: f32,
        pub shadow_side_boost: f32,
    }
}

pub use shader_types::ToonParams;

impl Default for ToonParams {
    fn default() -> Self {
        Self {
            shadow_color: LinearRgba::rgb(0.6, 0.55, 0.8),
            highlight_color: LinearRgba::rgb(1.0, 1.0, 0.95),
            line_color: LinearRgba::rgb(0.02, 0.015, 0.02),
            shadow_strength: 1.0,
            highlight_strength: 0.45,
            shadow_threshold: 0.2,
            highlight_threshold: 0.5,
            highlight_shininess: 40.0,
            outline_width: 6.0,
            crease_width: 4.0,
            reference_distance: 13.0,
            depth_threshold: 0.02,
            crease_threshold: 0.35,
            shadow_side_boost: 0.8,
        }
    }
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub struct ToonExtension {
    #[uniform(100)]
    pub params: ToonParams,
}

impl MaterialExtension for ToonExtension {
    fn fragment_shader() -> ShaderRef {
        "shaders/toon.wgsl".into()
    }
}

/// Put this on the camera that should draw cartoons. It adds the prepasses the lines need.
#[derive(Component)]
#[require(DepthPrepass, NormalPrepass, Tonemapping::None)]
pub struct ToonCamera;

/// Toon versions of standard materials, made once each.
#[derive(Resource, Default)]
pub struct ToonMaterials(HashMap<AssetId<StandardMaterial>, Handle<ToonMaterial>>);

impl ToonMaterials {
    pub fn get(
        &mut self,
        standard: &Handle<StandardMaterial>,
        standard_materials: &Assets<StandardMaterial>,
        toon_materials: &mut Assets<ToonMaterial>,
    ) -> Handle<ToonMaterial> {
        self.0
            .entry(standard.id())
            .or_insert_with(|| {
                let base = standard_materials
                    .get(standard)
                    .cloned()
                    .unwrap_or_default();
                toon_materials.add(toon_material(base))
            })
            .clone()
    }
}

pub fn toon_material(base: StandardMaterial) -> ToonMaterial {
    ToonMaterial {
        base,
        extension: ToonExtension::default(),
    }
}

pub struct ToonPlugin;

impl Plugin for ToonPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<ToonMaterial>::default())
            .init_resource::<ToonMaterials>();
    }
}
