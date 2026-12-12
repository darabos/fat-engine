// Cartoon shading: three flat tones (shadow, mid, highlight) from the sun, and ink lines found
// by looking for jumps in the depth and normal prepasses around each pixel.
#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::{view, lights},
    pbr_fragment::pbr_input_from_standard_material,
    prepass_utils::{prepass_depth, prepass_normal},
    shadows::fetch_directional_shadow,
    view_transformations::depth_ndc_to_view_z,
}

struct ToonParams {
    shadow_color: vec4<f32>,
    highlight_color: vec4<f32>,
    line_color: vec4<f32>,
    /// How much of the tone color replaces the base color.
    shadow_strength: f32,
    highlight_strength: f32,
    /// Light levels where shadow turns into mid, and mid into highlight.
    shadow_threshold: f32,
    highlight_threshold: f32,
    highlight_shininess: f32,
    /// Ink width in pixels at the reference distance, for outlines and inner creases.
    outline_width: f32,
    crease_width: f32,
    reference_distance: f32,
    /// Depth jump, relative to distance, that makes an outline.
    depth_threshold: f32,
    /// Angle between normals, as 1 - cos, that makes a crease.
    crease_threshold: f32,
    /// Lines are this much thicker on the dark side.
    shadow_side_boost: f32,
}

@group(2) @binding(100) var<uniform> toon: ToonParams;

const MAX_RADIUS: i32 = 12;

fn view_distance(coord: vec2<f32>) -> f32 {
    return -depth_ndc_to_view_z(prepass_depth(vec4(coord, 0.0, 0.0), 0u));
}

/// How far inside the nearest ink line this pixel is, in pixels: positive inside, negative
/// outside. Outlines are wider where the jump behind them is bigger, so a body's outer edge is
/// bolder than where it overlaps itself. They count only from the near side, so they are drawn
/// on the body in front; creases split their width between both sides.
fn ink_depth(coord: vec2<f32>, outline: f32, crease: f32) -> f32 {
    let here_depth = view_distance(coord);
    let here_normal = prepass_normal(vec4(coord, 0.0, 0.0), 0u);
    var best = -1.0;
    let size = view.viewport.zw;
    let steps = min(i32(ceil(max(outline, crease) + 0.5)), MAX_RADIUS);
    for (var dir = 0; dir < 8; dir++) {
        let angle = f32(dir) * 0.785398;
        let step = vec2(cos(angle), sin(angle));
        for (var r = 1; r <= steps; r++) {
            let d = f32(r);
            if d - 0.5 >= max(outline, crease) || d - 0.5 >= max(outline, crease) + best {
                break;
            }
            let p = coord + step * d;
            if any(p < vec2(0.0)) || any(p >= size) {
                break;
            }
            let there_depth = view_distance(p);
            let jump = (there_depth - here_depth) / here_depth;
            if jump > toon.depth_threshold {
                let width = outline * clamp(jump / (toon.depth_threshold * 6.0), 0.45, 1.0);
                best = max(best, width - d + 0.5);
                break;
            }
            let there_normal = prepass_normal(vec4(p, 0.0, 0.0), 0u);
            let bend = 1.0 - dot(here_normal, there_normal);
            if bend > toon.crease_threshold && abs(jump) < toon.depth_threshold * 4.0 {
                let width = crease * 0.5 * clamp(bend / (toon.crease_threshold * 2.0), 0.5, 1.0);
                best = max(best, width - d + 0.5);
                break;
            }
        }
    }
    return best;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    let pbr_input = pbr_input_from_standard_material(in, is_front);
    let base = pbr_input.material.base_color;
    let n = normalize(pbr_input.N);
    let v = normalize(pbr_input.V);

    // The sun decides the tones; with no sun, everything is mid.
    var light = 0.6;
    var highlight = 0.0;
    if lights.n_directional_lights > 0u {
        let l = lights.directional_lights[0].direction_to_light;
        let view_z = (view.view_from_world * in.world_position).z;
        let shadow = fetch_directional_shadow(0u, in.world_position, n, view_z);
        light = max(dot(n, l), 0.0) * shadow;
        let h = normalize(l + v);
        highlight = pow(max(dot(n, h), 0.0), toon.highlight_shininess) * shadow;
    }

    let shadow_color = mix(base.rgb, base.rgb * toon.shadow_color.rgb, toon.shadow_strength);
    let highlight_color = mix(base.rgb, toon.highlight_color.rgb, toon.highlight_strength);
    // Tone boundaries are a pixel or so soft, so they don't stair-step.
    let aa_light = max(fwidth(light), 1e-4);
    let aa_high = max(fwidth(highlight), 1e-4);
    let lit = smoothstep(toon.shadow_threshold - aa_light, toon.shadow_threshold + aa_light, light);
    let shine = smoothstep(toon.highlight_threshold - aa_high, toon.highlight_threshold + aa_high, highlight);
    var color = mix(shadow_color, base.rgb, lit);
    color = mix(color, highlight_color, shine);

    // Lines: thicker up close and on the dark side, thinner in the light.
    let coord = in.position.xy;
    let distance = max(view_distance(coord), 0.01);
    let perspective = clamp(toon.reference_distance / distance, 0.5, 2.0);
    let weight = perspective * (1.0 + toon.shadow_side_boost * (1.0 - lit));
    let width = toon.outline_width * weight;
    let crease = toon.crease_width * weight;
    let ink = smoothstep(-0.5, 0.5, ink_depth(coord, width, crease));
    color = mix(color, toon.line_color.rgb, ink * toon.line_color.a);

    var out: FragmentOutput;
    out.color = vec4(color, base.a);
    return out;
}
