//! Turns a triangle mesh into a soft-body template: a regular lattice of cells embedding the mesh,
//! collision spheres that fill it, and the trilinear skin binding of every mesh vertex.

use bevy::math::{IVec3, UVec3, Vec3, Vec3A};
use std::collections::HashMap;

/// Corner `k` of a cell sits at offset `(k & 1, k >> 1 & 1, k >> 2 & 1)` in lattice units.
pub const CORNERS: [IVec3; 8] = [
    IVec3::new(0, 0, 0),
    IVec3::new(1, 0, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(1, 1, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(1, 0, 1),
    IVec3::new(0, 1, 1),
    IVec3::new(1, 1, 1),
];

/// The corners as signs, `-1` or `+1` per axis.
pub const SIGNS: [Vec3A; 8] = [
    Vec3A::new(-1.0, -1.0, -1.0),
    Vec3A::new(1.0, -1.0, -1.0),
    Vec3A::new(-1.0, 1.0, -1.0),
    Vec3A::new(1.0, 1.0, -1.0),
    Vec3A::new(-1.0, -1.0, 1.0),
    Vec3A::new(1.0, -1.0, 1.0),
    Vec3A::new(-1.0, 1.0, 1.0),
    Vec3A::new(1.0, 1.0, 1.0),
];

#[derive(Clone, Copy, Debug)]
pub struct LatticeParams {
    /// Cells across the longest side of the mesh.
    pub cells_across: f32,
    /// Distance between surface collision spheres, in cells.
    pub surface_spacing: f32,
    /// Radius of the surface collision spheres, in cells. They sit this far inside the surface.
    pub surface_radius: f32,
    /// Interior nodes closer than this to the surface leave it to the surface spheres, in cells.
    pub min_node_radius: f32,
    /// Largest interior collision sphere, in cells.
    pub max_node_radius: f32,
}

impl Default for LatticeParams {
    fn default() -> Self {
        Self {
            cells_across: 10.0,
            surface_spacing: 0.7,
            surface_radius: 0.35,
            min_node_radius: 0.3,
            max_node_radius: 1.25,
        }
    }
}

/// A point that moves with the lattice: a weighted sum of up to eight nodes.
#[derive(Clone, Copy, Debug)]
pub struct ColliderDef {
    /// Range into [`Shape::influences`].
    pub start: u32,
    pub len: u32,
    pub radius: f32,
    /// Sum of squared weights: how hard the point is to move, relative to one node.
    pub weight_sq: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SkinBinding {
    pub cell: u32,
    /// Position inside the cell, 0..1 per axis.
    pub t: Vec3A,
}

/// Everything about a body that depends only on its mesh. Shared by all instances of an asset.
#[derive(Clone, Debug)]
pub struct Shape {
    /// Edge length of a cell.
    pub h: f32,
    /// Node rest positions in the mesh's own frame.
    pub rest: Vec<Vec3A>,
    pub rest_center: Vec3A,
    /// Corner nodes of each cell, in [`CORNERS`] order.
    pub cells: Vec<[u32; 8]>,
    /// One over the number of cells sharing each node.
    pub inv_cell_count: Vec<f32>,
    pub colliders: Vec<ColliderDef>,
    pub influences: Vec<(u32, f32)>,
    /// Largest collider radius.
    pub max_radius: f32,
    pub skin: Vec<SkinBinding>,
    pub skin_normals: Vec<Vec3A>,
    /// Number of interior node spheres; the surface spheres follow them in [`Shape::colliders`].
    pub node_colliders: usize,
}

pub(super) fn valid_cell_size(h: f32) -> bool {
    let mass = h * h * h;
    let inv_volume = 1.0 / (4.0 * h).powi(3);
    h.is_finite()
        && h > 0.0
        && mass.is_finite()
        && mass > 0.0
        && (1.0 / mass).is_finite()
        && inv_volume.is_finite()
        && inv_volume > 0.0
}

impl Shape {
    pub fn build(
        vertices: &[Vec3],
        normals: &[Vec3],
        triangles: &[[u32; 3]],
        params: &LatticeParams,
    ) -> Option<Shape> {
        if vertices.is_empty()
            || triangles.is_empty()
            || vertices.iter().any(|vertex| !vertex.is_finite())
        {
            return None;
        }
        let vertices: Vec<Vec3A> = vertices.iter().map(|&v| v.into()).collect();
        let (mut lo, mut hi) = (Vec3A::splat(f32::MAX), Vec3A::splat(f32::MIN));
        for &v in &vertices {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let h = (hi - lo).max_element() / params.cells_across;
        if !valid_cell_size(h) {
            return None;
        }
        // One cell of padding all around, so every vertex and every node sphere has room.
        let origin = lo - Vec3A::splat(h);
        let cells_dim = (((hi + Vec3A::splat(h) - origin) / h).ceil()).as_uvec3().max(UVec3::ONE);
        let nodes_dim = cells_dim + UVec3::ONE;
        let grid = Grid {
            origin,
            h,
            cells: cells_dim,
            nodes: nodes_dim,
        };

        let tris: Vec<[Vec3A; 3]> = triangles
            .iter()
            .filter(|t| t.iter().all(|&i| (i as usize) < vertices.len()))
            .map(|t| t.map(|i| vertices[i as usize]))
            .collect();

        // Inside test for every lattice node.
        let node_points: Vec<Vec3A> = (0..grid.node_count())
            .map(|i| grid.node_position(grid.node_coord(i)))
            .collect();
        let inside: Vec<bool> = winding_numbers(&node_points, &tris)
            .into_iter()
            .map(|w| w > 0.5)
            .collect();
        let max_r = params.max_node_radius * h;
        let depth = distances_within(&grid, &tris, max_r);

        // Surface spheres, inset so their outer edge is on the surface. Faces that are covered by
        // the rest of the mesh, like eyes sunk into a head, don't get any.
        let surface_r = params.surface_radius * h;
        let samples = surface_samples(&tris, params.surface_spacing * h);
        let probes: Vec<Vec3A> = samples.iter().map(|(p, n)| *p + *n * (0.25 * h)).collect();
        let probe_winding = winding_numbers(&probes, &tris);
        let mut inset: Vec<Vec3A> = samples
            .iter()
            .zip(probe_winding)
            .filter(|(_, w)| *w < 0.5)
            .map(|((p, n), _)| *p - *n * surface_r)
            .collect();
        // Near edges and in thin parts the inset point is closer to some other face: shrink.
        let clearance = settle_spheres(&mut inset, &tris, surface_r);
        let surface_spheres: Vec<(Vec3A, f32)> = inset
            .into_iter()
            .zip(clearance)
            .filter(|(_, r)| *r > 0.25 * surface_r)
            .collect();
        let surface_centers: Vec<Vec3A> = surface_spheres.iter().map(|(p, _)| *p).collect();

        // Cells: anything holding the mesh or a sphere, or touching the inside.
        let mut active = vec![false; grid.cell_count()];
        for &v in vertices.iter().chain(&surface_centers) {
            active[grid.cell_index(grid.cell_of(v).0)] = true;
        }
        for i in 0..grid.cell_count() {
            let c = grid.cell_coord(i);
            if CORNERS
                .iter()
                .any(|&k| inside[grid.node_index((c + k).as_uvec3())])
            {
                active[i] = true;
            }
        }

        let mut node_of = vec![u32::MAX; grid.node_count()];
        let mut rest = Vec::new();
        let mut grid_node = Vec::new();
        let mut cells = Vec::new();
        let mut cell_of = vec![u32::MAX; grid.cell_count()];
        for i in (0..grid.cell_count()).filter(|&i| active[i]) {
            let c = grid.cell_coord(i);
            let corners = CORNERS.map(|k| {
                let g = grid.node_index((c + k).as_uvec3());
                if node_of[g] == u32::MAX {
                    node_of[g] = rest.len() as u32;
                    rest.push(node_points[g]);
                    grid_node.push(g);
                }
                node_of[g]
            });
            cell_of[i] = cells.len() as u32;
            cells.push(corners);
        }
        let mut counts = vec![0u32; rest.len()];
        for cell in &cells {
            for &n in cell {
                counts[n as usize] += 1;
            }
        }
        let inv_cell_count = counts.iter().map(|&c| 1.0 / c as f32).collect();
        let rest_center = rest.iter().copied().sum::<Vec3A>() / rest.len() as f32;

        let mut colliders = Vec::new();
        let mut influences = Vec::new();
        let min_r = params.min_node_radius * h;
        for (n, &g) in grid_node.iter().enumerate() {
            if inside[g] && depth[g] >= min_r {
                colliders.push(ColliderDef {
                    start: influences.len() as u32,
                    len: 1,
                    radius: depth[g].min(max_r),
                    weight_sq: 1.0,
                });
                influences.push((n as u32, 1.0));
            }
        }
        let node_colliders = colliders.len();
        for &(p, radius) in &surface_spheres {
            let (c, t) = grid.cell_of(p);
            let cell = &cells[cell_of[grid.cell_index(c)] as usize];
            let start = influences.len() as u32;
            let mut weight_sq = 0.0;
            for (k, w) in trilinear(t).into_iter().enumerate() {
                if w > 1e-4 {
                    influences.push((cell[k], w));
                    weight_sq += w * w;
                }
            }
            colliders.push(ColliderDef {
                start,
                len: influences.len() as u32 - start,
                radius,
                weight_sq,
            });
        }
        let max_radius = colliders.iter().map(|c| c.radius).fold(0.0, f32::max);

        let skin = vertices
            .iter()
            .map(|&v| {
                let (c, t) = grid.cell_of(v);
                SkinBinding {
                    cell: cell_of[grid.cell_index(c)],
                    t,
                }
            })
            .collect();
        let skin_normals = if normals.len() == vertices.len() {
            normals.iter().map(|&n| n.normalize_or_zero().into()).collect()
        } else {
            smooth_normals(&vertices, triangles)
        };

        Some(Shape {
            h,
            rest,
            rest_center,
            cells,
            inv_cell_count,
            colliders,
            influences,
            max_radius,
            skin,
            skin_normals,
            node_colliders,
        })
    }
}

pub fn trilinear(t: Vec3A) -> [f32; 8] {
    let s = Vec3A::ONE - t;
    [
        s.x * s.y * s.z,
        t.x * s.y * s.z,
        s.x * t.y * s.z,
        t.x * t.y * s.z,
        s.x * s.y * t.z,
        t.x * s.y * t.z,
        s.x * t.y * t.z,
        t.x * t.y * t.z,
    ]
}

struct Grid {
    origin: Vec3A,
    h: f32,
    cells: UVec3,
    nodes: UVec3,
}

impl Grid {
    fn node_count(&self) -> usize {
        (self.nodes.x * self.nodes.y * self.nodes.z) as usize
    }
    fn cell_count(&self) -> usize {
        (self.cells.x * self.cells.y * self.cells.z) as usize
    }
    fn node_index(&self, c: UVec3) -> usize {
        (c.x + self.nodes.x * (c.y + self.nodes.y * c.z)) as usize
    }
    fn node_coord(&self, i: usize) -> UVec3 {
        let i = i as u32;
        UVec3::new(
            i % self.nodes.x,
            i / self.nodes.x % self.nodes.y,
            i / (self.nodes.x * self.nodes.y),
        )
    }
    fn cell_index(&self, c: IVec3) -> usize {
        let c = c.as_uvec3();
        (c.x + self.cells.x * (c.y + self.cells.y * c.z)) as usize
    }
    fn cell_coord(&self, i: usize) -> IVec3 {
        let i = i as u32;
        UVec3::new(
            i % self.cells.x,
            i / self.cells.x % self.cells.y,
            i / (self.cells.x * self.cells.y),
        )
        .as_ivec3()
    }
    fn node_position(&self, c: UVec3) -> Vec3A {
        self.origin + Vec3A::from(c.as_vec3()) * self.h
    }
    /// The cell holding a point, and where in it the point is.
    fn cell_of(&self, p: Vec3A) -> (IVec3, Vec3A) {
        let u = (p - self.origin) / self.h;
        let c = u
            .floor()
            .as_ivec3()
            .clamp(IVec3::ZERO, self.cells.as_ivec3() - IVec3::ONE);
        let t = (u - Vec3A::from(c.as_vec3())).clamp(Vec3A::ZERO, Vec3A::ONE);
        (c, t)
    }
}

/// Generalized winding numbers: about 1 inside a closed mesh, 0 outside, robust to small holes.
fn winding_numbers(points: &[Vec3A], tris: &[[Vec3A; 3]]) -> Vec<f32> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = points.len().div_ceil(threads).max(1);
    let mut out = vec![0.0; points.len()];
    std::thread::scope(|scope| {
        for (ps, os) in points.chunks(chunk).zip(out.chunks_mut(chunk)) {
            scope.spawn(move || {
                for (p, o) in ps.iter().zip(os) {
                    let mut total = 0.0;
                    for [v0, v1, v2] in tris {
                        let (a, b, c) = (*v0 - *p, *v1 - *p, *v2 - *p);
                        let (la, lb, lc) = (a.length(), b.length(), c.length());
                        let det = a.dot(b.cross(c));
                        let div = la * lb * lc + a.dot(b) * lc + a.dot(c) * lb + b.dot(c) * la;
                        total += det.atan2(div);
                    }
                    *o = total / (2.0 * std::f32::consts::PI);
                }
            });
        }
    });
    out
}

/// Moves each sphere center until it is `radius` from the surface, if it can, and returns the
/// clearance it got. A sphere inset along one face's normal is too close to the next face over.
fn settle_spheres(points: &mut [Vec3A], tris: &[[Vec3A; 3]], radius: f32) -> Vec<f32> {
    let boxes: Vec<(Vec3A, Vec3A)> = tris
        .iter()
        .map(|t| (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2])))
        .collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = points.len().div_ceil(threads).max(1);
    let mut out = vec![radius; points.len()];
    std::thread::scope(|scope| {
        for (ps, os) in points.chunks_mut(chunk).zip(out.chunks_mut(chunk)) {
            let boxes = &boxes;
            scope.spawn(move || {
                for (p, o) in ps.iter_mut().zip(os) {
                    for _ in 0..4 {
                        let mut best = (radius * radius, None);
                        for (t, (lo, hi)) in tris.iter().zip(boxes) {
                            let outside = (*lo - *p).max(*p - *hi).max(Vec3A::ZERO);
                            if outside.length_squared() < best.0 {
                                let q = closest_point_on_triangle(*p, t);
                                let d2 = p.distance_squared(q);
                                if d2 < best.0 {
                                    best = (d2, Some(q));
                                }
                            }
                        }
                        let Some(q) = best.1 else {
                            *o = radius;
                            break;
                        };
                        *o = best.0.sqrt();
                        let Some(away) = (*p - q).try_normalize() else {
                            break;
                        };
                        // Halfway, so a sphere wedged between two faces settles between them.
                        *p += away * (radius - *o) * 0.5;
                    }
                }
            });
        }
    });
    out
}

/// Distance from each lattice node to the mesh surface, capped at `limit`.
fn distances_within(grid: &Grid, tris: &[[Vec3A; 3]], limit: f32) -> Vec<f32> {
    let mut d = vec![limit; grid.node_count()];
    let max = grid.nodes.as_ivec3() - IVec3::ONE;
    for t in tris {
        let lo = t[0].min(t[1]).min(t[2]) - Vec3A::splat(limit);
        let hi = t[0].max(t[1]).max(t[2]) + Vec3A::splat(limit);
        let a = ((lo - grid.origin) / grid.h).ceil().as_ivec3().clamp(IVec3::ZERO, max);
        let b = ((hi - grid.origin) / grid.h).floor().as_ivec3().clamp(IVec3::ZERO, max);
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let c = UVec3::new(x as u32, y as u32, z as u32);
                    let i = grid.node_index(c);
                    let dist = point_triangle_distance(grid.node_position(c), t);
                    if dist < d[i] {
                        d[i] = dist;
                    }
                }
            }
        }
    }
    d
}

fn point_triangle_distance(p: Vec3A, t: &[Vec3A; 3]) -> f32 {
    (p - closest_point_on_triangle(p, t)).length()
}

fn closest_point_on_triangle(p: Vec3A, [a, b, c]: &[Vec3A; 3]) -> Vec3A {
    // Ericson, Real-Time Collision Detection, 5.1.5.
    let (a, b, c) = (*a, *b, *c);
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Points roughly `spacing` apart all over the surface, with their face normals.
fn surface_samples(tris: &[[Vec3A; 3]], spacing: f32) -> Vec<(Vec3A, Vec3A)> {
    let mut best: HashMap<IVec3, (f32, Vec3A, Vec3A)> = HashMap::new();
    for t in tris {
        let normal = (t[1] - t[0]).cross(t[2] - t[0]);
        let Some(normal) = normal.try_normalize() else {
            continue;
        };
        let longest = (t[1] - t[0])
            .length()
            .max((t[2] - t[1]).length())
            .max((t[0] - t[2]).length());
        let n = (longest / spacing * 2.0).ceil().max(1.0) as u32;
        for i in 0..=n {
            for j in 0..=(n - i) {
                let p = t[0]
                    + (t[1] - t[0]) * (i as f32 / n as f32)
                    + (t[2] - t[0]) * (j as f32 / n as f32);
                let cell = (p / spacing).floor().as_ivec3();
                let center = (Vec3A::from(cell.as_vec3()) + Vec3A::splat(0.5)) * spacing;
                let d = p.distance_squared(center);
                let entry = best.entry(cell).or_insert((f32::MAX, p, normal));
                if d < entry.0 {
                    *entry = (d, p, normal);
                }
            }
        }
    }
    let mut samples: Vec<_> = best.into_iter().collect();
    // Deterministic order, whatever the hash map did.
    samples.sort_by_key(|(c, _)| (c.z, c.y, c.x));
    samples.into_iter().map(|(_, (_, p, n))| (p, n)).collect()
}

fn smooth_normals(vertices: &[Vec3A], triangles: &[[u32; 3]]) -> Vec<Vec3A> {
    let mut normals = vec![Vec3A::ZERO; vertices.len()];
    for t in triangles {
        let [a, b, c] = t.map(|i| i as usize);
        if a.max(b).max(c) >= vertices.len() {
            continue;
        }
        let n = (vertices[b] - vertices[a]).cross(vertices[c] - vertices[a]);
        normals[a] += n;
        normals[b] += n;
        normals[c] += n;
    }
    normals.iter().map(|n| n.normalize_or_zero()).collect()
}
