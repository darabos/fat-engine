//! A small position-based soft-body solver, made for jelly bodies squishing into each other.
//!
//! Each body is a lattice of cells (see [`super::lattice`]). Per substep:
//! - every cell is pulled toward a rigidly rotated copy of its rest shape (lattice shape matching),
//! - the whole body is pulled rigidly toward the pose the logic side asks for,
//! - collision spheres riding the lattice are pushed out of other bodies and the ground.
//!
//! Positions of all bodies live in shared arrays so contacts can address any node directly.
//! Work that stays inside one body, or one pair of bodies, runs in parallel.

use super::lattice::{ColliderDef, SIGNS, Shape, trilinear, valid_cell_size};
use bevy::math::{IVec3, Mat3A, Quat, Vec3, Vec3A};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

const NO_ISLAND: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BodyHandle {
    index: u32,
    generation: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct SolverParams {
    pub substeps: u32,
    pub gravity: Vec3A,
    /// Height of an infinite ground plane, if any.
    pub ground: Option<f32>,
    /// How far each cell moves toward its rest shape per substep, 0..1.
    pub cell_stiffness: f32,
    /// How much of a body's lost (or gained) volume is restored per substep, 0..1. What is
    /// squashed in one place bulges out wherever the body is free to.
    pub volume_stiffness: f32,
    /// How hard the body is held at the pose the logic side asks for, in Hz.
    pub anchor_frequency: f32,
    /// Damping ratio of that pull; 1 is critical.
    pub anchor_damping: f32,
    /// Decay rate of wobble relative to the body's overall motion, per second.
    pub deformation_damping: f32,
    /// Fraction of the overlap between two bodies removed per substep, 0..1. At 1, bodies
    /// pressed together flatten against each other instead of sinking in.
    pub contact_stiffness: f32,
    pub ground_friction: f32,
    /// Overlaps that were already there are pushed apart no faster than this, in m/s. New
    /// approach is always stopped in full.
    pub separation_speed: f32,
    /// How far contacts may push any part of a body from where the undeformed body would have
    /// it, relative to the body's size. Squeezes that would need more, like two bodies put in
    /// the same place, leave the bodies overlapping instead of stretching them without end.
    pub max_deformation: f32,
    /// Bodies whose nodes move slower than this (root mean square) for `sleep_time` seconds
    /// stop being simulated.
    pub sleep_speed: f32,
    pub sleep_time: f32,
    /// A sleeping body wakes when pressed deeper than this, in cells...
    pub wake_depth: f32,
    /// ...by a body moving faster than this, in m/s.
    pub wake_speed: f32,
}

impl Default for SolverParams {
    fn default() -> Self {
        Self {
            substeps: 4,
            gravity: Vec3A::new(0.0, -9.81, 0.0),
            ground: None,
            cell_stiffness: 0.1,
            volume_stiffness: 1.0,
            anchor_frequency: 2.0,
            anchor_damping: 0.5,
            deformation_damping: 20.0,
            contact_stiffness: 1.0,
            ground_friction: 0.5,
            separation_speed: 1.0,
            max_deformation: 0.6,
            sleep_speed: 0.05,
            sleep_time: 0.5,
            wake_depth: 0.05,
            wake_speed: 0.25,
        }
    }
}

struct Body {
    shape: Arc<Shape>,
    /// Start of this body's nodes in the shared arrays.
    offset: usize,
    node_mass: f32,
    /// The longest side of the body at rest.
    size: f32,
    /// Scratch: how each node moves the body's volume.
    volume_grad: Vec<Vec3A>,
    cell_rot: Vec<Quat>,
    fit_rot: Quat,
    target_pos: Vec3A,
    target_rot: Quat,
    target_center_prev: Vec3A,
    awake: bool,
    still_time: f32,
    /// Bodies that fell asleep touching each other share an island, and wake together.
    island: u32,
    collider_pos: Vec<Vec3A>,
    aabb: (Vec3A, Vec3A),
    max_speed: f32,
    version: u64,
}

impl Body {
    fn len(&self) -> usize {
        self.shape.rest.len()
    }
    fn range(&self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.len()
    }
    fn target_center(&self) -> Vec3A {
        self.target_pos + self.target_rot * self.shape.rest_center
    }
}

/// An overlap between two collision spheres, with their lattice influences flattened.
#[derive(Clone, Copy)]
struct Contact {
    a: u32,
    a_len: u32,
    b: u32,
    b_len: u32,
    radius: f32,
    inv_mass_a: f32,
    inv_mass_b: f32,
    /// Generalized inverse mass of the pair. A sleeping body keeps its share of the contact but
    /// doesn't act on it: in the balance it fell asleep in, its own elasticity was cancelling
    /// that share anyway.
    inv_mass: f32,
    fallback: Vec3A,
}

/// One pair of bodies with contacts this step.
struct Pair {
    a: u32,
    b: u32,
    contacts: std::ops::Range<usize>,
}

/// What a pair of touching bodies did in the last step, for sound effects and the like.
#[derive(Clone, Copy, Debug)]
pub struct ContactReport {
    pub a: BodyHandle,
    pub b: BodyHandle,
    /// Where they touch, averaged over the contacts weighted by how hard each pushes.
    pub point: Vec3,
    /// How hard they push each other apart, in weights of the lighter body.
    pub press: f32,
    /// How fast the touching surfaces slide past each other.
    pub slide_speed: f32,
    /// False while a body is new: bodies put down overlapping push apart in their first
    /// moments, which is no sliding to speak of.
    pub settled: bool,
}

#[derive(Clone, Copy)]
struct GroundContact {
    start: u32,
    len: u32,
    radius: f32,
    weight_sq: f32,
}

/// Where the time of the last steps went, in seconds, accumulated until reset.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTimings {
    pub detect: f64,
    pub bodies: f64,
    pub contacts: f64,
    pub contact_count: usize,
    pub ground_count: usize,
}

/// One awake body with its slices of the shared node arrays.
struct BodyView<'a> {
    body: &'a mut Body,
    x: &'a mut [Vec3A],
    v: &'a mut [Vec3A],
    x_substep: &'a mut [Vec3A],
    x_render: &'a mut [Vec3A],
    delta: &'a mut [Vec3A],
}

#[derive(Default)]
pub struct SoftWorld {
    pub params: SolverParams,
    pub timings: StepTimings,
    slots: Vec<Option<Body>>,
    generations: Vec<u32>,
    x: Vec<Vec3A>,
    v: Vec<Vec3A>,
    x_substep: Vec<Vec3A>,
    x_render: Vec<Vec3A>,
    delta: Vec<Vec3A>,
    contacts: Vec<Contact>,
    pairs: Vec<Pair>,
    /// Indices of `pairs`, in batches that share no body.
    batches: Vec<Vec<u32>>,
    /// What each contact pushed this step, in mass times distance.
    contact_push: Vec<f32>,
    /// The pairs that touched last step, as sorted slot indices.
    was_touching: Vec<(u32, u32)>,
    reports: Vec<ContactReport>,
    ground_contacts: Vec<GroundContact>,
    /// Ranges of `ground_contacts`, one per body.
    ground_ranges: Vec<std::ops::Range<usize>>,
    influences: Vec<(u32, f32)>,
    /// Awake bodies in contact this step.
    touching: Vec<(u32, u32)>,
    next_island: u32,
    scratch: PairScratch,
}

impl BodyHandle {
    /// A small number unique among the bodies alive at the same time.
    pub fn index(self) -> u32 {
        self.index
    }
}

impl SoftWorld {
    pub fn new(params: SolverParams) -> Self {
        Self {
            params,
            ..Default::default()
        }
    }

    pub fn insert(&mut self, shape: Arc<Shape>, position: Vec3, rotation: Quat) -> BodyHandle {
        let offset = self.x.len();
        let pos = Vec3A::from(position);
        let mat = Mat3A::from_quat(rotation);
        for &r in &shape.rest {
            let p = pos + mat * r;
            self.x.push(p);
            self.x_substep.push(p);
            self.x_render.push(p);
            self.v.push(Vec3A::ZERO);
            self.delta.push(Vec3A::ZERO);
        }
        let h = shape.h;
        let (lo, hi) = shape
            .rest
            .iter()
            .fold((Vec3A::MAX, Vec3A::MIN), |(lo, hi), p| {
                (lo.min(*p), hi.max(*p))
            });
        let mut body = Body {
            size: (hi - lo).max_element(),
            volume_grad: vec![Vec3A::ZERO; shape.rest.len()],
            cell_rot: vec![rotation; shape.cells.len()],
            fit_rot: rotation,
            target_pos: pos,
            target_rot: rotation,
            target_center_prev: Vec3A::ZERO,
            node_mass: h * h * h,
            collider_pos: vec![Vec3A::ZERO; shape.colliders.len()],
            aabb: (Vec3A::ZERO, Vec3A::ZERO),
            shape,
            offset,
            awake: true,
            still_time: 0.0,
            island: NO_ISLAND,
            max_speed: 0.0,
            version: 0,
        };
        body.target_center_prev = body.target_center();
        let index = match self.slots.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.slots.push(None);
                self.generations.push(0);
                self.slots.len() - 1
            }
        };
        self.generations[index] += 1;
        self.slots[index] = Some(body);
        BodyHandle {
            index: index as u32,
            generation: self.generations[index],
        }
    }

    pub fn remove(&mut self, handle: BodyHandle) {
        let Some(body) = self.get(handle) else {
            return;
        };
        let range = body.range();
        let n = range.len();
        // Its island-mates may have been leaning on it.
        self.wake_island(handle.index as usize);
        for array in [
            &mut self.x,
            &mut self.v,
            &mut self.x_substep,
            &mut self.x_render,
            &mut self.delta,
        ] {
            array.drain(range.clone());
        }
        self.slots[handle.index as usize] = None;
        for other in self.slots.iter_mut().flatten() {
            if other.offset > range.start {
                other.offset -= n;
            }
        }
    }

    fn get(&self, handle: BodyHandle) -> Option<&Body> {
        if self.generations.get(handle.index as usize) != Some(&handle.generation) {
            return None;
        }
        self.slots[handle.index as usize].as_ref()
    }

    fn get_mut(&mut self, handle: BodyHandle) -> Option<&mut Body> {
        if self.generations.get(handle.index as usize) != Some(&handle.generation) {
            return None;
        }
        self.slots[handle.index as usize].as_mut()
    }

    pub fn contains(&self, handle: BodyHandle) -> bool {
        self.get(handle).is_some()
    }

    pub fn body_count(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// Sets the pose the logic side wants the body at. Wakes the body if it changed.
    pub fn set_target(&mut self, handle: BodyHandle, position: Vec3, rotation: Quat) {
        let Some(body) = self.get_mut(handle) else {
            return;
        };
        let position = Vec3A::from(position);
        if body.target_pos.distance_squared(position) > 1e-12
            || body.target_rot.dot(rotation).abs() < 1.0 - 1e-7
        {
            body.target_pos = position;
            body.target_rot = rotation;
            self.wake_island(handle.index as usize);
        }
    }

    /// Scales the shape and current deformation about the body's fitted origin.
    pub fn rescale(&mut self, handle: BodyHandle, factor: f32) -> Result<(), &'static str> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err("invalid scale factor");
        }
        let body = self.get(handle).ok_or("unknown body handle")?;
        let range = body.range();
        let center = self.x[range.clone()].iter().copied().sum::<Vec3A>() / range.len() as f32;
        let origin = center - body.fit_rot * body.shape.rest_center;
        let h = body.shape.h * factor;
        let node_mass = h * h * h;
        if !valid_cell_size(h)
            || !(body.size * factor).is_finite()
            || !(body.shape.rest_center * factor).is_finite()
            || !(body.shape.max_radius * factor).is_finite()
            || body
                .shape
                .rest
                .iter()
                .any(|rest| !(*rest * factor).is_finite())
            || body
                .shape
                .colliders
                .iter()
                .any(|collider| !(collider.radius * factor).is_finite())
            || [&self.x, &self.x_substep, &self.x_render]
                .iter()
                .any(|array| {
                    array[range.clone()]
                        .iter()
                        .any(|position| !(origin + (*position - origin) * factor).is_finite())
                })
        {
            return Err("scaled body is outside the supported numeric range");
        }
        self.wake_island(handle.index as usize);
        let body = self.get_mut(handle).unwrap();
        let shape = Arc::make_mut(&mut body.shape);
        let old_center = shape.rest_center;
        shape.h = h;
        shape.rest_center *= factor;
        shape.max_radius *= factor;
        for rest in &mut shape.rest {
            *rest *= factor;
        }
        for collider in &mut shape.colliders {
            collider.radius *= factor;
        }
        body.size *= factor;
        body.node_mass = node_mass;
        // A shifted rest center must not appear as target movement to the damping solver.
        body.target_center_prev += body.target_rot * (shape.rest_center - old_center);
        body.version += 1;
        for array in [&mut self.x, &mut self.x_substep, &mut self.x_render] {
            for position in &mut array[range.clone()] {
                *position = origin + (*position - origin) * factor;
            }
        }
        Ok(())
    }

    /// Wakes a body, and every body that fell asleep touching it.
    fn wake_island(&mut self, index: usize) {
        let Some(body) = self.slots[index].as_mut() else {
            return;
        };
        body.still_time = 0.0;
        if body.awake {
            return;
        }
        let island = body.island;
        for (k, slot) in self.slots.iter_mut().enumerate() {
            if let Some(b) = slot {
                if k == index || (island != NO_ISLAND && b.island == island) {
                    b.awake = true;
                    b.still_time = 0.0;
                    b.island = NO_ISLAND;
                }
            }
        }
    }

    pub fn is_sleeping(&self, handle: BodyHandle) -> bool {
        self.get(handle).is_some_and(|b| !b.awake)
    }

    pub fn wake(&mut self, handle: BodyHandle) {
        if self.contains(handle) {
            self.wake_island(handle.index as usize);
        }
    }

    pub fn node_positions(&self, handle: BodyHandle) -> &[Vec3A] {
        self.get(handle).map_or(&[], |b| &self.x[b.range()])
    }

    pub fn node_velocities(&self, handle: BodyHandle) -> &[Vec3A] {
        self.get(handle).map_or(&[], |b| &self.v[b.range()])
    }

    pub fn shape(&self, handle: BodyHandle) -> Option<&Arc<Shape>> {
        self.get(handle).map(|b| &b.shape)
    }

    /// Changes whenever the body's simulated shape does.
    pub fn version(&self, handle: BodyHandle) -> u64 {
        self.get(handle).map_or(0, |b| b.version)
    }

    pub fn apply_impulse(&mut self, handle: BodyHandle, velocity: Vec3) {
        if !self.contains(handle) {
            return;
        }
        self.wake_island(handle.index as usize);
        let range = self.get(handle).unwrap().range();
        for v in &mut self.v[range] {
            *v += Vec3A::from(velocity);
        }
    }

    /// World positions of the collision spheres, with their radii.
    pub fn colliders(&self, handle: BodyHandle) -> Vec<(Vec3A, f32)> {
        let Some(body) = self.get(handle) else {
            return Vec::new();
        };
        let shape = &body.shape;
        shape
            .colliders
            .iter()
            .map(|c| (collider_position(shape, c, &self.x[body.range()]), c.radius))
            .collect()
    }

    fn awake_views(&mut self) -> Vec<BodyView<'_>> {
        split_views(
            &mut self.slots,
            [
                &mut self.x,
                &mut self.v,
                &mut self.x_substep,
                &mut self.x_render,
                &mut self.delta,
            ],
        )
    }

    pub fn step(&mut self, dt: f32) {
        let p = self.params;
        let substeps = p.substeps.max(1);
        let hs = dt / substeps as f32;
        self.awake_views()
            .into_par_iter()
            .for_each(|view| view.x_render.copy_from_slice(view.x));

        let t0 = Instant::now();
        self.detect(dt);
        self.timings.detect += t0.elapsed().as_secs_f64();
        self.timings.contact_count += self.contacts.len();
        self.timings.ground_count += self.ground_contacts.len();
        self.contact_push.clear();
        self.contact_push.resize(self.contacts.len(), 0.0);

        let anchor_omega = p.anchor_frequency * std::f32::consts::TAU;
        let anchor_alpha = {
            let k = (anchor_omega * hs).powi(2);
            k / (1.0 + k)
        };
        let anchor_decay = (-2.0 * p.anchor_damping * anchor_omega * hs).exp();
        let deformation_decay = (-p.deformation_damping * hs).exp();

        for _ in 0..substeps {
            let t0 = Instant::now();
            self.awake_views().into_par_iter().for_each(|view| {
                for i in 0..view.x.len() {
                    view.v[i] += p.gravity * hs;
                    view.x_substep[i] = view.x[i];
                    view.x[i] += view.v[i] * hs;
                }
                solve_cells(
                    view.body,
                    view.x,
                    view.delta,
                    p.cell_stiffness,
                    p.volume_stiffness,
                );
                solve_anchor(view.body, view.x, anchor_alpha);
            });
            let t1 = Instant::now();
            self.solve_contacts(p.separation_speed * hs);
            self.awake_views().into_par_iter().for_each(|view| {
                limit_deformation(view.body, view.x, p.max_deformation);
            });
            self.solve_ground();
            let t2 = Instant::now();
            self.awake_views().into_par_iter().for_each(|view| {
                let inv_hs = 1.0 / hs;
                let mut mean = Vec3A::ZERO;
                for i in 0..view.x.len() {
                    view.v[i] = (view.x[i] - view.x_substep[i]) * inv_hs;
                    mean += view.v[i];
                }
                mean /= view.x.len() as f32;
                let body = &view.body;
                let target_velocity = (body.target_center() - body.target_center_prev) / dt;
                let damped_mean = target_velocity + (mean - target_velocity) * anchor_decay;
                for v in view.v.iter_mut() {
                    *v = damped_mean + (*v - mean) * deformation_decay;
                }
            });
            self.timings.bodies += ((t1 - t0) + t2.elapsed()).as_secs_f64();
            self.timings.contacts += (t2 - t1).as_secs_f64();
        }

        self.report_contacts(hs, dt);
        let sleep_speed = p.sleep_speed;
        self.awake_views().into_par_iter().for_each(|view| {
            let body = view.body;
            body.version += 1;
            body.target_center_prev = body.target_center();
            // Root mean square: a few nodes trembling where squeezed bodies meet don't count.
            let speed = (view.v.iter().map(|v| v.length_squared()).sum::<f32>()
                / view.v.len() as f32)
                .sqrt();
            if speed < sleep_speed {
                body.still_time += dt;
            } else {
                body.still_time = 0.0;
            }
        });
        self.sleep_islands();
    }

    /// Puts to sleep every group of touching bodies that have all been still for long enough.
    /// Freezing a body while a neighbor still leans on it would jolt the neighbor.
    fn sleep_islands(&mut self) {
        let n = self.slots.len();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(parent: &mut [u32], mut i: u32) -> u32 {
            while parent[i as usize] != i {
                parent[i as usize] = parent[parent[i as usize] as usize];
                i = parent[i as usize];
            }
            i
        }
        for &(i, j) in &self.touching {
            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
            parent[ri as usize] = rj;
        }
        let mut still = vec![true; n];
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(body) = slot.as_ref().filter(|b| b.awake) {
                let root = find(&mut parent, i as u32) as usize;
                still[root] &= body.still_time > self.params.sleep_time;
            }
        }
        for i in 0..n {
            let root = find(&mut parent, i as u32);
            let Some(body) = self.slots[i].as_mut().filter(|b| b.awake) else {
                continue;
            };
            if !still[root as usize] {
                continue;
            }
            body.awake = false;
            body.island = self.next_island.wrapping_add(root);
            let range = body.range();
            self.v[range.clone()].fill(Vec3A::ZERO);
            // Rest exactly where the last frame showed it, and give contacts no phantom motion.
            self.x_render[range.clone()].copy_from_slice(&self.x[range.clone()]);
            self.x_substep[range.clone()].copy_from_slice(&self.x[range]);
        }
        self.next_island = self.next_island.wrapping_add(n as u32) % (NO_ISLAND - n as u32);
    }

    fn detect(&mut self, dt: f32) {
        // Collision sphere positions and bounds. Sleeping bodies keep theirs.
        self.awake_views().into_par_iter().for_each(|view| {
            let body = view.body;
            let shape = &body.shape;
            let (mut lo, mut hi) = (Vec3A::splat(f32::MAX), Vec3A::splat(f32::MIN));
            for (c, out) in shape.colliders.iter().zip(&mut body.collider_pos) {
                let p = collider_position(shape, c, view.x);
                *out = p;
                lo = lo.min(p - Vec3A::splat(c.radius));
                hi = hi.max(p + Vec3A::splat(c.radius));
            }
            body.aabb = (lo, hi);
            body.max_speed = view
                .v
                .iter()
                .map(|v| v.length_squared())
                .fold(0.0, f32::max)
                .sqrt();
        });

        let n = self.slots.len();
        let margin = |a: &Body, b: &Body| -> Option<f32> {
            // Contacts missed by something faster are caught the next step. A few nodes flung
            // about mustn't turn every nearby pair of spheres into a contact.
            let h = a.shape.h.min(b.shape.h);
            let margin = (0.1 * h + (a.max_speed + b.max_speed) * dt).min(0.5 * h);
            let apart = (a.aabb.0 - b.aabb.1).max_element() > margin
                || (b.aabb.0 - a.aabb.1).max_element() > margin;
            (!apart).then_some(margin)
        };

        // A moving body pressing into a sleeping one wakes its whole island, before any contacts
        // are made, so the island's own contacts are all in place.
        for i in 0..n {
            for j in i + 1..n {
                let (Some(a), Some(b)) = (&self.slots[i], &self.slots[j]) else {
                    continue;
                };
                let (mover, sleeper) = match (a.awake, b.awake) {
                    (true, false) => (a, j),
                    (false, true) => (b, i),
                    _ => continue,
                };
                if mover.max_speed < self.params.wake_speed {
                    continue;
                }
                let Some(margin) = margin(a, b) else {
                    continue;
                };
                let wake_depth = self.params.wake_depth * a.shape.h.min(b.shape.h);
                if self.scratch.overlap(a, b, margin, None) > wake_depth {
                    self.wake_island(sleeper);
                }
            }
        }

        let mut candidates = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                let (Some(a), Some(b)) = (&self.slots[i], &self.slots[j]) else {
                    continue;
                };
                if !a.awake && !b.awake {
                    continue;
                }
                if let Some(margin) = margin(a, b) {
                    candidates.push((i, j, margin));
                }
            }
        }
        let slots = &self.slots;
        let found: Vec<(usize, usize, Vec<Contact>, Vec<(u32, f32)>)> = candidates
            .par_iter()
            .map_init(PairScratch::default, |scratch, &(i, j, margin)| {
                let (a, b) = (slots[i].as_ref().unwrap(), slots[j].as_ref().unwrap());
                let mut contacts = Vec::new();
                let mut influences = Vec::new();
                scratch.overlap(a, b, margin, Some((&mut contacts, &mut influences)));
                (i, j, contacts, influences)
            })
            .collect();
        self.contacts.clear();
        self.influences.clear();
        self.touching.clear();
        self.batches.clear();
        self.pairs.clear();
        // Greedy coloring: a pair goes in the first batch neither of its bodies is in yet.
        let mut used: Vec<u64> = vec![0; n];
        for (i, j, contacts, influences) in found {
            if contacts.is_empty() {
                continue;
            }
            let base = self.influences.len() as u32;
            self.influences.extend_from_slice(&influences);
            let start = self.contacts.len();
            self.contacts.extend(contacts.into_iter().map(|mut c| {
                c.a += base;
                c.b += base;
                c
            }));
            // Past 64 batches, the rest share one that runs sequentially.
            let color = (!(used[i] | used[j])).trailing_zeros() as usize;
            if color < 64 {
                used[i] |= 1 << color;
                used[j] |= 1 << color;
            }
            if self.batches.len() <= color {
                self.batches.resize_with(color + 1, Vec::new);
            }
            self.batches[color].push(self.pairs.len() as u32);
            let range = start..self.contacts.len();
            self.pairs.push(Pair {
                a: i as u32,
                b: j as u32,
                contacts: range,
            });
            if slots[i].as_ref().unwrap().awake && slots[j].as_ref().unwrap().awake {
                self.touching.push((i as u32, j as u32));
            }
        }

        self.ground_contacts.clear();
        self.ground_ranges.clear();
        if let Some(ground) = self.params.ground {
            for body in self.slots.iter().flatten().filter(|b| b.awake) {
                let margin = 0.1 * body.shape.h + body.max_speed * dt;
                if body.aabb.0.y > ground + margin {
                    continue;
                }
                let first = self.ground_contacts.len();
                for (c, p) in body.shape.colliders.iter().zip(&body.collider_pos) {
                    if p.y - c.radius < ground + margin {
                        let start = self.influences.len() as u32;
                        for &(node, w) in influences(&body.shape, c) {
                            self.influences.push((body.offset as u32 + node, w));
                        }
                        self.ground_contacts.push(GroundContact {
                            start,
                            len: c.len,
                            radius: c.radius,
                            weight_sq: c.weight_sq,
                        });
                    }
                }
                self.ground_ranges.push(first..self.ground_contacts.len());
            }
        }
    }

    /// Pushes overlapping spheres apart, Gauss-Seidel within each pair of bodies, and pairs
    /// that share no body in parallel. Solving each contact against the latest positions is
    /// what lets bodies squeezed together come to rest.
    fn solve_contacts(&mut self, max_separation: f32) {
        let stiffness = self.params.contact_stiffness;
        let x = SharedNodes(self.x.as_mut_ptr(), self.x.len());
        let push = SharedPush(self.contact_push.as_mut_ptr());
        let (xs, influences, contacts) = (&self.x_substep, &self.influences, &self.contacts);
        let pairs = &self.pairs;
        let solve = |&pair: &u32| {
            for k in pairs[pair as usize].contacts.clone() {
                // SAFETY: the pairs of a batch share no body, so no two tasks touch the same
                // node, and the influences only name nodes of their pair. Each contact belongs
                // to one pair.
                unsafe {
                    let lambda =
                        solve_contact(&contacts[k], &x, xs, influences, stiffness, max_separation);
                    push.add(k, lambda);
                }
            }
        };
        for (color, batch) in self.batches.iter().enumerate() {
            if color < 64 {
                batch.par_iter().for_each(solve);
            } else {
                batch.iter().for_each(solve);
            }
        }
    }

    fn solve_ground(&mut self) {
        let Some(ground) = self.params.ground else {
            return;
        };
        let friction = self.params.ground_friction;
        let x = SharedNodes(self.x.as_mut_ptr(), self.x.len());
        let (xs, influences, contacts) = (&self.x_substep, &self.influences, &self.ground_contacts);
        self.ground_ranges.par_iter().for_each(|range| {
            for g in &contacts[range.clone()] {
                // SAFETY: each range holds the ground contacts of one body, touching its nodes
                // only.
                unsafe { solve_ground_contact(g, &x, xs, influences, ground, friction) };
            }
        });
    }

    /// What the touching pairs of bodies did in the last step.
    pub fn contact_reports(&self) -> &[ContactReport] {
        &self.reports
    }

    fn report_contacts(&mut self, hs: f32, dt: f32) {
        const SETTLING_STEPS: u64 = 30;
        let (slots, generations) = (&self.slots, &self.generations);
        let (contacts, influences, push, x, v) = (
            &self.contacts,
            &self.influences,
            &self.contact_push,
            &self.x,
            &self.v,
        );
        let reports: Vec<ContactReport> = self
            .pairs
            .par_iter()
            .filter_map(|pair| {
                let (a, b) = (
                    slots[pair.a as usize].as_ref()?,
                    slots[pair.b as usize].as_ref()?,
                );
                let mut total = 0.0;
                let mut point = Vec3A::ZERO;
                let mut slide = 0.0;
                for k in pair.contacts.clone() {
                    if push[k] <= 0.0 {
                        continue;
                    }
                    let c = &contacts[k];
                    let (pa, va) = blend(&influences[c.a as usize..(c.a + c.a_len) as usize], x, v);
                    let (pb, vb) = blend(&influences[c.b as usize..(c.b + c.b_len) as usize], x, v);
                    let normal = (pa - pb).try_normalize().unwrap_or(c.fallback);
                    let relative = va - vb;
                    let tangential = relative - normal * relative.dot(normal);
                    total += push[k];
                    point += (pa + pb) * (0.5 * push[k]);
                    slide += tangential.length() * push[k];
                }
                if total <= 0.0 {
                    return None;
                }
                let mass = (a.node_mass * a.shape.rest.len() as f32)
                    .min(b.node_mass * b.shape.rest.len() as f32);
                // Each substep's push is an impulse of push / hs; over the step it is a force.
                let force = total / (hs * dt);
                let settled = a.version.min(b.version) >= SETTLING_STEPS;
                Some(ContactReport {
                    a: BodyHandle {
                        index: pair.a,
                        generation: generations[pair.a as usize],
                    },
                    b: BodyHandle {
                        index: pair.b,
                        generation: generations[pair.b as usize],
                    },
                    point: (point / total).into(),
                    press: force / (mass * 9.81),
                    slide_speed: slide / total,
                    settled,
                })
            })
            .collect();
        let mut touching: Vec<(u32, u32)> =
            reports.iter().map(|r| (r.a.index, r.b.index)).collect();
        self.reports = reports;
        // Pairs that fell asleep together still touch.
        for &(i, j) in &self.was_touching {
            if let (Some(a), Some(b)) = (&self.slots[i as usize], &self.slots[j as usize]) {
                if !a.awake && !b.awake {
                    touching.push((i, j));
                }
            }
        }
        touching.sort_unstable();
        touching.dedup();
        self.was_touching = touching;
    }

    /// Writes the skin at `alpha` of the way from the previous step to the latest one.
    pub fn write_skin(
        &self,
        handle: BodyHandle,
        alpha: f32,
        scratch: &mut SkinScratch,
        mut write: impl FnMut(usize, Vec3, Vec3),
    ) {
        let n = self.get(handle).map_or(0, |b| b.shape.skin.len());
        let mut positions = vec![[0.0; 3]; n];
        let mut normals = vec![[0.0; 3]; n];
        self.write_skin_into(handle, alpha, scratch, &mut positions, &mut normals);
        for i in 0..n {
            write(i, Vec3::from(positions[i]), Vec3::from(normals[i]));
        }
    }

    /// Like [`SoftWorld::write_skin`], into vertex buffers as long as the skin.
    pub fn write_skin_into(
        &self,
        handle: BodyHandle,
        alpha: f32,
        scratch: &mut SkinScratch,
        positions: &mut [[f32; 3]],
        normals: &mut [[f32; 3]],
    ) {
        let Some(body) = self.get(handle) else {
            return;
        };
        let shape = &body.shape;
        let range = body.range();
        let (prev, cur) = (&self.x_render[range.clone()], &self.x[range]);
        scratch.nodes.clear();
        scratch
            .nodes
            .extend(prev.iter().zip(cur).map(|(a, b)| a.lerp(*b, alpha)));
        let nodes = &scratch.nodes;
        // Normals transform with the cofactor of the deformation gradient, averaged onto nodes.
        scratch.cofactors.clear();
        scratch.cofactors.resize(nodes.len(), Mat3A::ZERO);
        for cell in &shape.cells {
            let mut f = [Vec3A::ZERO; 3];
            for k in 0..8 {
                let p = nodes[cell[k] as usize];
                f[0] += p * SIGNS[k].x;
                f[1] += p * SIGNS[k].y;
                f[2] += p * SIGNS[k].z;
            }
            let cof = Mat3A::from_cols(f[1].cross(f[2]), f[2].cross(f[0]), f[0].cross(f[1]));
            for &n in cell {
                scratch.cofactors[n as usize] += cof;
            }
        }
        for (m, &s) in scratch.cofactors.iter_mut().zip(&shape.inv_cell_count) {
            *m *= s;
        }
        for (((binding, &normal), pos_out), nrm_out) in shape
            .skin
            .iter()
            .zip(&shape.skin_normals)
            .zip(positions.iter_mut())
            .zip(normals.iter_mut())
        {
            let cell = &shape.cells[binding.cell as usize];
            let w = trilinear(binding.t);
            let mut p = Vec3A::ZERO;
            let mut m = Mat3A::ZERO;
            for k in 0..8 {
                let n = cell[k] as usize;
                p += nodes[n] * w[k];
                m += scratch.cofactors[n] * w[k];
            }
            *pos_out = p.to_array();
            *nrm_out = (m * normal).normalize_or_zero().to_array();
        }
    }
}

/// The awake bodies, each with its own slices of the node arrays (positions, velocities,
/// substep start, previous step, scratch), ready to work on in parallel.
fn split_views<'a>(
    slots: &'a mut [Option<Body>],
    arrays: [&'a mut [Vec3A]; 5],
) -> Vec<BodyView<'a>> {
    let mut bodies: Vec<&mut Body> = slots.iter_mut().flatten().filter(|b| b.awake).collect();
    bodies.sort_unstable_by_key(|b| b.offset);
    let [mut x, mut v, mut xs, mut xr, mut d] = arrays;
    let mut consumed = 0;
    let mut views = Vec::with_capacity(bodies.len());
    for body in bodies {
        let skip = body.offset - consumed;
        let n = body.len();
        consumed = body.offset + n;
        fn take<'a>(s: &mut &'a mut [Vec3A], skip: usize, n: usize) -> &'a mut [Vec3A] {
            let rest = std::mem::take(s);
            let (mine, rest) = rest[skip..].split_at_mut(n);
            *s = rest;
            mine
        }
        views.push(BodyView {
            x: take(&mut x, skip, n),
            v: take(&mut v, skip, n),
            x_substep: take(&mut xs, skip, n),
            x_render: take(&mut xr, skip, n),
            delta: take(&mut d, skip, n),
            body,
        });
    }
    views
}

/// The node positions, shared between tasks that are known to touch disjoint nodes.
struct SharedNodes(*mut Vec3A, usize);
unsafe impl Sync for SharedNodes {}

struct SharedPush(*mut f32);
unsafe impl Sync for SharedPush {}

impl SharedPush {
    #[inline]
    unsafe fn add(&self, i: usize, d: f32) {
        unsafe { *self.0.add(i) += d }
    }
}

impl SharedNodes {
    #[inline]
    unsafe fn get(&self, i: u32) -> Vec3A {
        debug_assert!((i as usize) < self.1);
        unsafe { *self.0.add(i as usize) }
    }
    #[inline]
    unsafe fn add(&self, i: u32, d: Vec3A) {
        debug_assert!((i as usize) < self.1);
        unsafe { *self.0.add(i as usize) += d }
    }
}

#[inline]
unsafe fn solve_contact(
    c: &Contact,
    x: &SharedNodes,
    xs: &[Vec3A],
    influences: &[(u32, f32)],
    stiffness: f32,
    max_separation: f32,
) -> f32 {
    let ia = &influences[c.a as usize..(c.a + c.a_len) as usize];
    let ib = &influences[c.b as usize..(c.b + c.b_len) as usize];
    let (mut pa, mut pa0) = (Vec3A::ZERO, Vec3A::ZERO);
    for &(n, w) in ia {
        pa += unsafe { x.get(n) } * w;
        pa0 += xs[n as usize] * w;
    }
    let (mut pb, mut pb0) = (Vec3A::ZERO, Vec3A::ZERO);
    for &(n, w) in ib {
        pb += unsafe { x.get(n) } * w;
        pb0 += xs[n as usize] * w;
    }
    let d = pa - pb;
    let d2 = d.length_squared();
    if d2 >= c.radius * c.radius {
        return 0.0;
    }
    let dist = d2.sqrt();
    // Spheres that already passed each other, as when bodies are put down overlapping, would be
    // pushed the wrong way and tangle the bodies. Those push apart as if mirrored back across the
    // plane between the bodies, which agrees with the plain push where they stop crossing.
    let along = d.dot(c.fallback);
    let normal = if dist < 1e-6 {
        c.fallback
    } else if along < 0.0 {
        (d - c.fallback * (2.0 * along)) / dist
    } else {
        d / dist
    };
    let depth = c.radius - dist;
    // Undo this substep's approach, plus a little of whatever overlap was already there.
    let approach = (pa0 - pb0 - d).dot(normal).max(0.0);
    let correction = depth.min(approach + max_separation);
    let lambda = correction * stiffness / c.inv_mass;
    let push_a = normal * (lambda * c.inv_mass_a);
    let push_b = normal * (-lambda * c.inv_mass_b);
    for &(n, w) in ia {
        unsafe { x.add(n, push_a * w) };
    }
    for &(n, w) in ib {
        unsafe { x.add(n, push_b * w) };
    }
    lambda
}

/// Position and velocity of a point riding the given nodes.
fn blend(influences: &[(u32, f32)], x: &[Vec3A], v: &[Vec3A]) -> (Vec3A, Vec3A) {
    let (mut p, mut u) = (Vec3A::ZERO, Vec3A::ZERO);
    for &(n, w) in influences {
        p += x[n as usize] * w;
        u += v[n as usize] * w;
    }
    (p, u)
}

#[inline]
unsafe fn solve_ground_contact(
    g: &GroundContact,
    x: &SharedNodes,
    xs: &[Vec3A],
    influences: &[(u32, f32)],
    ground: f32,
    friction: f32,
) {
    let inf = &influences[g.start as usize..(g.start + g.len) as usize];
    let mut p = Vec3A::ZERO;
    let mut moved = Vec3A::ZERO;
    for &(n, w) in inf {
        let xn = unsafe { x.get(n) };
        p += xn * w;
        moved += (xn - xs[n as usize]) * w;
    }
    let depth = ground + g.radius - p.y;
    if depth <= 0.0 {
        return;
    }
    // Push straight up, and hold back sliding in proportion to the push.
    let mut correction = Vec3A::new(0.0, depth, 0.0);
    let slide = Vec3A::new(moved.x, 0.0, moved.z);
    let slide_len = slide.length();
    if slide_len > 1e-9 {
        correction -= slide * (friction * depth / slide_len).min(1.0);
    }
    let scale = 1.0 / g.weight_sq;
    for &(n, w) in inf {
        unsafe { x.add(n, correction * (w * scale)) };
    }
}

#[derive(Default)]
pub struct SkinScratch {
    nodes: Vec<Vec3A>,
    cofactors: Vec<Mat3A>,
}

fn influences<'a>(shape: &'a Shape, c: &ColliderDef) -> &'a [(u32, f32)] {
    &shape.influences[c.start as usize..(c.start + c.len) as usize]
}

/// Where a collision sphere is, given its body's nodes.
#[inline]
fn collider_position(shape: &Shape, c: &ColliderDef, x: &[Vec3A]) -> Vec3A {
    let mut p = Vec3A::ZERO;
    for &(n, w) in influences(shape, c) {
        p += x[n as usize] * w;
    }
    p
}

/// Scratch space for finding the overlapping spheres of a pair of bodies.
#[derive(Default)]
struct PairScratch {
    grid: CellGrid,
    pairs: Vec<(u32, u32)>,
}

impl PairScratch {
    /// Finds the overlapping spheres of two bodies, and makes contacts of them into `out`.
    /// Returns the deepest overlap, or `f32::MIN` if nothing is within the margin.
    fn overlap(
        &mut self,
        a: &Body,
        b: &Body,
        margin: f32,
        out: Option<(&mut Vec<Contact>, &mut Vec<(u32, f32)>)>,
    ) -> f32 {
        let lo = a.aabb.0.max(b.aabb.0) - Vec3A::splat(margin);
        let hi = a.aabb.1.min(b.aabb.1) + Vec3A::splat(margin);
        let reach = a.shape.max_radius + b.shape.max_radius + margin;
        let near = |p: Vec3A, r: f32| {
            (p + Vec3A::splat(r)).cmpge(lo).all() && (p - Vec3A::splat(r)).cmple(hi).all()
        };
        // Spheres of `b` near the overlap go in a grid; those of `a` look up their neighbors.
        self.grid.build(
            lo - Vec3A::splat(reach),
            hi + Vec3A::splat(reach),
            reach,
            b.collider_pos.iter().enumerate().filter_map(|(k, &p)| {
                near(p, b.shape.colliders[k].radius).then_some((k as u32, p))
            }),
        );
        self.pairs.clear();
        let collect = out.is_some();
        let mut deepest = f32::MIN;
        for (ka, &pa) in a.collider_pos.iter().enumerate() {
            let ra = a.shape.colliders[ka].radius;
            if !near(pa, ra) {
                continue;
            }
            let pairs = &mut self.pairs;
            self.grid.for_neighbors(pa, |kb| {
                let pb = b.collider_pos[kb as usize];
                let r = ra + b.shape.colliders[kb as usize].radius;
                let d2 = pa.distance_squared(pb);
                if d2 < (r + margin) * (r + margin) {
                    deepest = deepest.max(r - d2.sqrt());
                    if collect {
                        pairs.push((ka as u32, kb));
                    }
                }
            });
        }
        let Some((contacts, influences)) = out else {
            return deepest;
        };
        let (mass_a, mass_b) = (1.0 / a.node_mass, 1.0 / b.node_mass);
        let inv_mass_a = if a.awake { mass_a } else { 0.0 };
        let inv_mass_b = if b.awake { mass_b } else { 0.0 };
        let fallback = (a.target_center() - b.target_center())
            .try_normalize()
            .unwrap_or(Vec3A::Y);
        for &(ka, kb) in &self.pairs {
            let ca = &a.shape.colliders[ka as usize];
            let cb = &b.shape.colliders[kb as usize];
            let start = influences.len() as u32;
            for &(node, w) in self::influences(&a.shape, ca) {
                influences.push((a.offset as u32 + node, w));
            }
            for &(node, w) in self::influences(&b.shape, cb) {
                influences.push((b.offset as u32 + node, w));
            }
            contacts.push(Contact {
                a: start,
                a_len: ca.len,
                b: start + ca.len,
                b_len: cb.len,
                radius: ca.radius + cb.radius,
                inv_mass_a,
                inv_mass_b,
                inv_mass: ca.weight_sq * mass_a + cb.weight_sq * mass_b,
                fallback,
            });
        }
        deepest
    }
}

/// Rotates `q` toward the rotational part of `a` (Müller et al. 2016), warm-started.
#[inline]
fn extract_rotation(a: &Mat3A, q: &mut Quat, iterations: usize) {
    for _ in 0..iterations {
        let r = Mat3A::from_quat(*q);
        let num = r.x_axis.cross(a.x_axis) + r.y_axis.cross(a.y_axis) + r.z_axis.cross(a.z_axis);
        let den =
            (r.x_axis.dot(a.x_axis) + r.y_axis.dot(a.y_axis) + r.z_axis.dot(a.z_axis)).abs() + 1e-9;
        let omega = num / den;
        if omega.length_squared() < 1e-12 {
            break;
        }
        // Small-angle rotation; the iteration converges all the same.
        let half = omega * 0.5;
        *q = (Quat::from_xyzw(half.x, half.y, half.z, 1.0) * *q).normalize();
    }
}

fn solve_cells(
    body: &mut Body,
    x: &mut [Vec3A],
    delta: &mut [Vec3A],
    stiffness: f32,
    volume_stiffness: f32,
) {
    let shape = &body.shape;
    let half = shape.h * 0.5;
    // `a` below is 4h times the cell's deformation gradient.
    let inv_volume = 1.0 / (4.0 * shape.h).powi(3);
    let grad = &mut body.volume_grad;
    delta.fill(Vec3A::ZERO);
    grad.fill(Vec3A::ZERO);
    // In rest cells.
    let mut volume = 0.0;
    for (cell, q) in shape.cells.iter().zip(&mut body.cell_rot) {
        let p = cell.map(|n| x[n as usize]);
        let mut center = Vec3A::ZERO;
        let mut f = [Vec3A::ZERO; 3];
        for k in 0..8 {
            center += p[k];
            f[0] += p[k] * SIGNS[k].x;
            f[1] += p[k] * SIGNS[k].y;
            f[2] += p[k] * SIGNS[k].z;
        }
        center *= 0.125;
        let a = Mat3A::from_cols(f[0], f[1], f[2]);
        extract_rotation(&a, q, 1);
        let r = Mat3A::from_quat(*q);
        let (rx, ry, rz) = (r.x_axis * half, r.y_axis * half, r.z_axis * half);
        // The cofactor columns of `a`: how moving each corner changes the cell's volume.
        let cof = [f[1].cross(f[2]), f[2].cross(f[0]), f[0].cross(f[1])];
        let det = f[0].dot(cof[0]) * inv_volume;
        volume += det;
        // Cells crushed to under half their volume stiffen, so they don't fold inside out.
        let stiffness = stiffness + (1.0 - stiffness) * ((0.5 - det) * 2.0).clamp(0.0, 1.0);
        for k in 0..8 {
            let s = SIGNS[k];
            let goal = center + rx * s.x + ry * s.y + rz * s.z;
            delta[cell[k] as usize] += (goal - p[k]) * stiffness;
            grad[cell[k] as usize] += (cof[0] * s.x + cof[1] * s.y + cof[2] * s.z) * inv_volume;
        }
    }
    for ((xi, d), &inv) in x.iter_mut().zip(delta.iter()).zip(&shape.inv_cell_count) {
        *xi += *d * inv;
    }
    // One constraint on the volume of the whole body, solved along its gradient.
    let rest = shape.cells.len() as f32;
    let missing = (rest - volume).clamp(-0.2 * rest, 0.2 * rest);
    let norm: f32 = grad.iter().map(|g| g.length_squared()).sum();
    if volume_stiffness > 0.0 && norm > 1e-12 {
        let lambda = volume_stiffness * missing / norm;
        for (xi, g) in x.iter_mut().zip(grad.iter()) {
            *xi += *g * lambda;
        }
    }
}

fn solve_anchor(body: &mut Body, x: &mut [Vec3A], alpha: f32) {
    let shape = &body.shape;
    let center = x.iter().copied().sum::<Vec3A>() / x.len() as f32;
    let mut a = Mat3A::ZERO;
    for (xi, r) in x.iter().zip(&shape.rest) {
        let q = *r - shape.rest_center;
        let d = *xi - center;
        a.x_axis += d * q.x;
        a.y_axis += d * q.y;
        a.z_axis += d * q.z;
    }
    extract_rotation(&a, &mut body.fit_rot, 2);
    let shift = (body.target_center() - center) * alpha;
    let error = body.target_rot * body.fit_rot.inverse();
    let turn = Mat3A::from_quat(Quat::IDENTITY.slerp(error, alpha));
    for xi in x.iter_mut() {
        *xi = center + turn * (*xi - center) + shift;
    }
}

/// Pulls every node back to within `max` body sizes of where the body's best rigid fit puts it.
fn limit_deformation(body: &Body, x: &mut [Vec3A], max: f32) {
    let shape = &body.shape;
    let max = max * body.size;
    let center = x.iter().copied().sum::<Vec3A>() / x.len() as f32;
    let r = Mat3A::from_quat(body.fit_rot);
    for (xi, rest) in x.iter_mut().zip(&shape.rest) {
        let rigid = center + r * (*rest - shape.rest_center);
        let d = *xi - rigid;
        let len2 = d.length_squared();
        if len2 > max * max {
            *xi = rigid + d * (max / len2.sqrt());
        }
    }
}

/// A uniform grid over a box, filled by counting sort.
#[derive(Default)]
struct CellGrid {
    lo: Vec3A,
    inv_cell: f32,
    dims: IVec3,
    starts: Vec<u32>,
    fill: Vec<u32>,
    items: Vec<(u32, Vec3A)>,
    sorted: Vec<u32>,
}

impl CellGrid {
    fn build(
        &mut self,
        lo: Vec3A,
        hi: Vec3A,
        cell: f32,
        items: impl Iterator<Item = (u32, Vec3A)>,
    ) {
        const MAX_DIM: f32 = 32.0;
        let extent = (hi - lo).max(Vec3A::splat(1e-6));
        let cell = cell.max(extent.max_element() / MAX_DIM);
        self.lo = lo;
        self.inv_cell = 1.0 / cell;
        self.dims = (extent * self.inv_cell).ceil().as_ivec3().max(IVec3::ONE);
        let count = (self.dims.x * self.dims.y * self.dims.z) as usize;
        self.items.clear();
        self.items.extend(items);
        self.starts.clear();
        self.starts.resize(count + 1, 0);
        for i in 0..self.items.len() {
            let c = self.index(self.coord(self.items[i].1));
            self.starts[c + 1] += 1;
        }
        for i in 0..count {
            self.starts[i + 1] += self.starts[i];
        }
        self.sorted.clear();
        self.sorted.resize(self.items.len(), 0);
        self.fill.clear();
        self.fill.extend_from_slice(&self.starts);
        for i in 0..self.items.len() {
            let (k, p) = self.items[i];
            let c = self.index(self.coord(p));
            self.sorted[self.fill[c] as usize] = k;
            self.fill[c] += 1;
        }
    }

    fn coord(&self, p: Vec3A) -> IVec3 {
        ((p - self.lo) * self.inv_cell)
            .floor()
            .as_ivec3()
            .clamp(IVec3::ZERO, self.dims - IVec3::ONE)
    }

    fn index(&self, c: IVec3) -> usize {
        (c.x + self.dims.x * (c.y + self.dims.y * c.z)) as usize
    }

    fn for_neighbors(&self, p: Vec3A, mut f: impl FnMut(u32)) {
        if self.items.is_empty() {
            return;
        }
        let c = ((p - self.lo) * self.inv_cell).floor().as_ivec3();
        let lo = (c - IVec3::ONE).max(IVec3::ZERO);
        let hi = (c + IVec3::ONE).min(self.dims - IVec3::ONE);
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                let row = self.index(IVec3::new(lo.x, y, z));
                let end = self.index(IVec3::new(hi.x, y, z)) + 1;
                for &k in &self.sorted[self.starts[row] as usize..self.starts[end] as usize] {
                    f(k);
                }
            }
        }
    }
}
