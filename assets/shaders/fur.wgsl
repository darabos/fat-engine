#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_functions,
    mesh_view_bindings::view,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    view_transformations::position_world_to_clip,
}

// forward_io's Vertex and VertexOutput, plus the rest position and the place in the fur.
struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
#ifdef VERTEX_UVS_A
    @location(2) uv: vec2<f32>,
#endif
#ifdef VERTEX_UVS_B
    @location(3) uv_b: vec2<f32>,
#endif
#ifdef VERTEX_TANGENTS
    @location(4) tangent: vec4<f32>,
#endif
#ifdef VERTEX_COLORS
    @location(5) color: vec4<f32>,
#endif
    @location(8) rest_position: vec3<f32>,
    // Height in the fur, position along a fin's edge in strand spacings, random number per fin.
    @location(9) fur: vec3<f32>,
}

struct FurVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
#ifdef VERTEX_UVS_A
    @location(2) uv: vec2<f32>,
#endif
#ifdef VERTEX_UVS_B
    @location(3) uv_b: vec2<f32>,
#endif
#ifdef VERTEX_TANGENTS
    @location(4) world_tangent: vec4<f32>,
#endif
#ifdef VERTEX_COLORS
    @location(5) color: vec4<f32>,
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    @location(6) @interpolate(flat) instance_index: u32,
#endif
#ifdef VISIBILITY_RANGE_DITHER
    @location(7) @interpolate(flat) visibility_range_dither: i32,
#endif
    @location(8) rest_position: vec3<f32>,
    @location(9) fur: vec3<f32>,
}

struct FurParams {
    length: f32,
    strand_spacing: f32,
    thickness: f32,
    droop: f32,
    root_shade: f32,
    is_fin: u32,
}

@group(2) @binding(100) var<uniform> fur: FurParams;

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

// Whether point p (in strand spacings) at height h is inside a strand of a grid of strands, one
// per cell at a random spot, each of random length and tapering to its tip. The strands are
// spheres around their roots sliced by the surface, so the grid needs no surface coordinates.
fn in_strand(p: vec3<f32>, h: f32) -> bool {
    let cell = floor(p);
    let r = hash33(cell);
    let root = cell + 0.5 + (r - 0.5) * 0.4;
    let strand_length = 0.55 + 0.45 * hash33(cell + 17.3).x;
    if h > strand_length {
        return false;
    }
    return distance(p, root) < fur.thickness * (1.0 - h / strand_length);
}

@vertex
fn vertex(vertex: Vertex) -> FurVertexOutput {
    var out: FurVertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    out.world_normal = mesh_functions::mesh_normal_local_to_world(vertex.normal, vertex.instance_index);
    let skin = mesh_functions::mesh_position_local_to_world(world_from_local, vec4(vertex.position, 1.0));
    // Strands stand along the normal and bend down toward their tips.
    let h = vertex.fur.x;
    let n = normalize(out.world_normal + vec3(0.0, 1e-6, 0.0));
    var length = fur.length;
    if fur.is_fin != 0u {
        // Fins only matter around the silhouette. Elsewhere they shrink to nothing, so they
        // cost no fragments.
        let facing = dot(n, normalize(view.world_position - skin.xyz));
        length *= smoothstep(-0.3, -0.1, facing) * (1.0 - smoothstep(0.3, 0.6, facing));
    }
    let offset = length * (n * h - vec3(0.0, fur.droop * h * h, 0.0));
    out.world_position = vec4(skin.xyz + offset, 1.0);
    out.position = position_world_to_clip(out.world_position.xyz);
#ifdef VERTEX_UVS_A
    out.uv = vertex.uv;
#endif
#ifdef VERTEX_UVS_B
    out.uv_b = vertex.uv_b;
#endif
#ifdef VERTEX_TANGENTS
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(world_from_local, vertex.tangent, vertex.instance_index);
#endif
#ifdef VERTEX_COLORS
    out.color = vertex.color;
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = vertex.instance_index;
#endif
#ifdef VISIBILITY_RANGE_DITHER
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(vertex.instance_index, world_from_local[3]);
#endif
    out.rest_position = vertex.rest_position;
    out.fur = vertex.fur;
    return out;
}

@fragment
fn fragment(fur_in: FurVertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    let h = fur_in.fur.x;
    let world_position = fur_in.world_position.xyz;
    // Taken before anything is discarded, while the whole quad is still running.
    let face_normal = normalize(cross(dpdx(world_position), dpdy(world_position)));
    let to_eye = normalize(view.world_position - world_position);

    if fur.is_fin == 0u {
        // Three grids, turned against each other, so the strands are dense and show no rows.
        let p = fur_in.rest_position / fur.strand_spacing + vec3(0.31, 0.17, 0.53);
        let q = mat3x3(0.36, 0.48, -0.8, -0.8, 0.6, 0.0, 0.48, 0.64, 0.6) * p + 0.37;
        let r = mat3x3(0.6, 0.0, 0.8, 0.64, 0.6, -0.48, -0.48, 0.8, 0.36) * p + 0.71;
        if !(in_strand(p, h) || in_strand(q, h) || in_strand(r, h)) {
            discard;
        }
    } else {
        // A row of strands along the edge. A fin seen edge-on is a line, and a fin facing the
        // camera shows where the shells can't: at the silhouette. In between, strands drop out.
        let s = fur_in.fur.y;
        let cell = floor(s);
        let rnd = hash33(vec3(cell, fur_in.fur.z * 1000.0, 5.1));
        let root = cell + 0.5 + (rnd.x - 0.5) * 0.4;
        let strand_length = 0.55 + 0.45 * rnd.y;
        let facing = abs(dot(face_normal, to_eye));
        let width = fur.thickness * (1.0 - h / strand_length);
        if h > strand_length || abs(s - root) > width || rnd.z > smoothstep(0.1, 0.6, facing) {
            discard;
        }
    }

    var in: VertexOutput;
    in.position = fur_in.position;
    in.world_position = fur_in.world_position;
    in.world_normal = fur_in.world_normal;
#ifdef VERTEX_UVS_A
    in.uv = fur_in.uv;
#endif
#ifdef VERTEX_UVS_B
    in.uv_b = fur_in.uv_b;
#endif
#ifdef VERTEX_TANGENTS
    in.world_tangent = fur_in.world_tangent;
#endif
#ifdef VERTEX_COLORS
    in.color = fur_in.color;
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    in.instance_index = fur_in.instance_index;
#endif
#ifdef VISIBILITY_RANGE_DITHER
    in.visibility_range_dither = fur_in.visibility_range_dither;
#endif
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    // Deep in the fur, the strands around shade each other.
    let shade = mix(fur.root_shade, 1.0, h);
    pbr_input.material.base_color = vec4(pbr_input.material.base_color.rgb * shade, 1.0);
    pbr_input.diffuse_occlusion *= shade;

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
