use super::*;
use bevy::math::Vec3A;

/// A cube subdivided into a grid of quads, so it has vertices all over its faces.
fn cube() -> SkinPart {
    const N: u32 = 4;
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
    SkinPart {
        mesh: Handle::default(),
        positions,
        normals: Vec::new(),
        indices,
    }
}

fn center(physics: &Physics, body: &SoftBody) -> Vec3 {
    let nodes = physics.0.node_positions(body.handle);
    (nodes.iter().copied().sum::<Vec3A>() / nodes.len() as f32).into()
}

fn simulate(physics: &mut Physics, bodies: &[SoftBody], steps: usize) {
    for _ in 0..steps {
        for body in bodies {
            physics
                .0
                .set_target(body.handle, body.position, body.rotation);
        }
        physics.0.step(1.0 / PHYSICS_HZ as f32);
    }
}

/// Mean node speed over the last fifth of the run.
fn residual_speed(physics: &mut Physics, bodies: &[SoftBody], steps: usize) -> f32 {
    let measure_from = steps * 4 / 5;
    let mut speed = 0.0;
    let mut samples = 0;
    for step in 0..steps {
        simulate(physics, bodies, 1);
        if step >= measure_from {
            for body in bodies {
                let v = physics.0.node_velocities(body.handle);
                speed += v.iter().map(|v| v.length()).sum::<f32>() / v.len() as f32;
                samples += 1;
            }
        }
    }
    speed / samples as f32
}

fn grounded() -> Physics {
    let mut physics = Physics::default();
    physics.0.params.ground = Some(0.0);
    physics
}

fn pressed_cubes(half_separation: f32) -> (Physics, Vec<SoftBody>) {
    let mut physics = grounded();
    let shape = prepare_soft_body_shape(&[cube()]).expect("the cube fills with cells");
    let bodies = [-half_separation, half_separation]
        .iter()
        .map(|&x| {
            spawn_soft_body_from_shape(
                &mut physics,
                &shape,
                vec![cube()],
                Vec3::new(x, 0.0, 0.0),
                Quat::IDENTITY,
            )
            .expect("the cube spawns")
        })
        .collect();
    (physics, bodies)
}

#[test]
fn the_skin_matches_the_mesh_at_rest() {
    let mut physics = Physics::default();
    let part = cube();
    let expected = part.positions.clone();
    let position = Vec3::new(1.0, 2.0, 3.0);
    let rotation = Quat::from_rotation_y(0.7);
    let body = spawn_soft_body(&mut physics, vec![part], position, rotation).unwrap();
    let mut scratch = SkinScratch::default();
    let mut worst: f32 = 0.0;
    physics
        .0
        .write_skin(body.handle, 1.0, &mut scratch, |i, p, n| {
            worst = worst.max((p - (position + rotation * expected[i])).length());
            assert!((n.length() - 1.0).abs() < 1e-3);
        });
    assert!(worst < 1e-4, "the skin is off by {worst}");
}

#[test]
fn rescaling_updates_skin_and_colliders_without_resetting_motion_or_shared_shapes() {
    let mut physics = Physics::default();
    let part = cube();
    let vertices = part.positions.clone();
    let shape = prepare_soft_body_shape(&[cube()]).unwrap();
    let position = Vec3::new(2.0, 3.0, -1.0);
    let rotation = Quat::from_rotation_y(0.7);
    let body =
        spawn_soft_body_from_shape(&mut physics, &shape, vec![part], position, rotation).unwrap();
    let other =
        spawn_soft_body_from_shape(&mut physics, &shape, vec![cube()], Vec3::ZERO, rotation)
            .unwrap();
    physics
        .0
        .apply_impulse(body.handle, Vec3::new(1.0, 2.0, 3.0));
    let velocities = physics.0.node_velocities(body.handle).to_vec();
    let colliders = physics.0.colliders(body.handle);
    let other_positions = physics.0.node_positions(other.handle).to_vec();
    let old_version = physics.0.version(body.handle);
    let old_h = shape.0.h;

    physics.0.rescale(body.handle, 2.0).unwrap();

    assert!(physics.0.version(body.handle) > old_version);
    assert_eq!(physics.0.node_velocities(body.handle), velocities);
    assert_eq!(physics.0.node_positions(other.handle), other_positions);
    assert_eq!(shape.0.h, old_h);
    for ((before, old_radius), (after, new_radius)) in
        colliders.iter().zip(physics.0.colliders(body.handle))
    {
        let expected = Vec3A::from(position) + (*before - Vec3A::from(position)) * 2.0;
        assert!(after.distance(expected) < 1e-4);
        assert!((new_radius - old_radius * 2.0).abs() < 1e-5);
    }
    let mut scratch = SkinScratch::default();
    physics
        .0
        .write_skin(body.handle, 1.0, &mut scratch, |i, p, _| {
            assert!(p.distance(position + rotation * (vertices[i] * 2.0)) < 1e-4);
        });
    let handles = [body.handle, other.handle];
    simulate(&mut physics, &[body, other], 10);
    for body in handles {
        assert!(physics.0.node_positions(body).iter().all(|p| p.is_finite()));
    }
}

#[test]
fn rescaling_wakes_a_sleeping_body() {
    let mut physics = Physics::default();
    let body = spawn_soft_body(&mut physics, vec![cube()], Vec3::ZERO, Quat::IDENTITY).unwrap();
    simulate(&mut physics, std::slice::from_ref(&body), 100);
    assert!(physics.0.is_sleeping(body.handle));
    physics.0.rescale(body.handle, 0.5).unwrap();
    assert!(!physics.0.is_sleeping(body.handle));
}

#[test]
fn rescaling_rejects_numeric_overflow_without_changing_the_body() {
    let mut physics = Physics::default();
    let body = spawn_soft_body(&mut physics, vec![cube()], Vec3::ZERO, Quat::IDENTITY).unwrap();
    let positions = physics.0.node_positions(body.handle).to_vec();
    let h = physics.0.shape(body.handle).unwrap().h;
    for factor in [f32::MAX, f32::MIN_POSITIVE] {
        assert!(physics.0.rescale(body.handle, factor).is_err());
        assert_eq!(physics.0.node_positions(body.handle), positions);
        assert_eq!(physics.0.shape(body.handle).unwrap().h, h);
    }
    for scale in [1e30, 1e-30] {
        let mut part = cube();
        for position in &mut part.positions {
            *position *= scale;
        }
        assert!(prepare_soft_body_shape(&[part]).is_none());
    }
}

#[test]
fn collision_spheres_hug_the_mesh() {
    let shape = prepare_soft_body_shape(&[cube()]).unwrap();
    let mut physics = Physics::default();
    let body = spawn_soft_body_from_shape(
        &mut physics,
        &shape,
        vec![cube()],
        Vec3::ZERO,
        Quat::IDENTITY,
    )
    .unwrap();
    let spheres = physics.0.colliders(body.handle);
    let h = shape.0.h;
    // No sphere sticks out of the cube by more than a sliver.
    for &(p, r) in &spheres {
        let out = (Vec3::from(p) - Vec3::Y * 0.5).abs().max_element() + r - 0.5;
        assert!(out < 0.02 * h, "a sphere sticks out by {out}");
    }
    // And every surface point has a sphere close under it. Spheres can't reach into corners.
    for p in cube().positions {
        let gap = spheres
            .iter()
            .map(|&(c, r)| (Vec3::from(c) - p).length() - r)
            .fold(f32::MAX, f32::min);
        let corner = (p - Vec3::Y * 0.5).abs().cmpge(Vec3::splat(0.5 - 1e-4));
        let tolerance = match corner.bitmask().count_ones() {
            0 | 1 => 0.15,
            2 => 0.45,
            _ => 0.6,
        };
        assert!(gap < tolerance * h, "the surface at {p} is {gap} from any sphere");
    }
}

#[test]
fn bodies_pressed_together_settle_instead_of_vibrating() {
    let (mut physics, bodies) = pressed_cubes(0.4);
    let speed = residual_speed(&mut physics, &bodies, 600);
    assert!(speed < 0.02, "the bodies keep moving at {speed}");
}

#[test]
fn bodies_pressed_together_fall_asleep() {
    let (mut physics, bodies) = pressed_cubes(0.4);
    simulate(&mut physics, &bodies, 600);
    for body in &bodies {
        assert!(physics.0.is_sleeping(body.handle));
    }
}

#[test]
fn deep_overlaps_stay_finite_and_deform_the_bodies() {
    for half_separation in [0.05, 0.0] {
        let (mut physics, bodies) = pressed_cubes(half_separation);
        let (mut alone, mut alone_bodies) = pressed_cubes(half_separation);
        let removed = alone_bodies.pop().unwrap();
        alone.0.remove(removed.handle);
        residual_speed(&mut alone, &alone_bodies, 180);
        residual_speed(&mut physics, &bodies, 180);
        for body in &bodies {
            for p in physics.0.node_positions(body.handle) {
                assert!(p.is_finite(), "overlap produced a non-finite node");
                assert!(
                    (Vec3::from(*p) - body.position).length() < 2.0,
                    "overlap exploded the lattice"
                );
            }
        }
        let deformation = physics
            .0
            .node_positions(bodies[0].handle)
            .iter()
            .zip(alone.0.node_positions(alone_bodies[0].handle))
            .map(|(p, q)| (*p - *q).length())
            .fold(0.0, f32::max);
        assert!(deformation > 0.05, "contacts did not deform the body");
    }
}

fn skin(physics: &Physics, body: &SoftBody) -> Vec<Vec3> {
    let mut out = Vec::new();
    physics
        .0
        .write_skin(body.handle, 1.0, &mut SkinScratch::default(), |_, p, _| out.push(p));
    out
}

#[test]
fn overlapping_bodies_push_their_surfaces_apart() {
    let (mut physics, bodies) = pressed_cubes(0.4);
    simulate(&mut physics, &bodies, 300);
    // The cubes' faces at x = ±0.1 overlapped by 0.2; the bodies must have made room.
    // Away from the cube edges, where the spheres can't reach.
    let face = |p: &&Vec3| (p.y - 0.5).abs() < 0.3 && p.z.abs() < 0.3;
    let right_of_left = skin(&physics, &bodies[0]).iter().filter(face).map(|p| p.x).fold(f32::MIN, f32::max);
    let left_of_right = skin(&physics, &bodies[1]).iter().filter(face).map(|p| p.x).fold(f32::MAX, f32::min);
    let overlap = right_of_left - left_of_right;
    assert!(overlap < 0.02, "the surfaces still overlap by {overlap}");
}

#[test]
fn gravity_does_not_move_the_body_off_its_logic_position() {
    let mut physics = Physics::default();
    let body = spawn_soft_body(
        &mut physics,
        vec![cube()],
        Vec3::new(0.0, 3.0, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    let start = center(&physics, &body);
    simulate(&mut physics, std::slice::from_ref(&body), 180);
    let drift = center(&physics, &body) - start;
    assert!(drift.length() < 0.05, "the body drifted by {drift}");
}

#[test]
fn the_body_follows_its_logic_pose() {
    let mut physics = Physics::default();
    let mut body = spawn_soft_body(
        &mut physics,
        vec![cube()],
        Vec3::new(0.0, 3.0, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    let start = center(&physics, &body);
    body.position += Vec3::X;
    body.rotation = Quat::from_rotation_y(1.0);
    simulate(&mut physics, std::slice::from_ref(&body), 120);
    let moved = center(&physics, &body) - start;
    assert!(
        (moved - Vec3::X).length() < 0.05,
        "the body moved by {moved}"
    );
    let mut scratch = SkinScratch::default();
    let rest = cube().positions;
    let mut worst: f32 = 0.0;
    physics.0.write_skin(body.handle, 1.0, &mut scratch, |i, p, _| {
        worst = worst.max((p - (body.position + body.rotation * rest[i])).length());
    });
    assert!(worst < 0.05, "the skin is {worst} away from the posed mesh");
}

#[test]
fn cached_shape_spawns_independent_bodies() {
    let shape = prepare_soft_body_shape(&[cube()]).unwrap();
    let mut physics = Physics::default();
    let first = spawn_soft_body_from_shape(
        &mut physics,
        &shape,
        vec![cube()],
        Vec3::new(-2.0, 3.0, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    let second = spawn_soft_body_from_shape(
        &mut physics,
        &shape,
        vec![cube()],
        Vec3::new(2.0, 3.0, 0.0),
        Quat::IDENTITY,
    )
    .unwrap();
    let d = center(&physics, &second) - center(&physics, &first);
    assert!((d - Vec3::X * 4.0).length() < 0.05, "offset is {d}");
    assert_ne!(first.handle, second.handle);
}

#[test]
fn removing_a_body_keeps_the_others_intact() {
    let (mut physics, mut bodies) = pressed_cubes(1.0);
    simulate(&mut physics, &bodies, 10);
    let kept: Vec<Vec3A> = physics.0.node_positions(bodies[1].handle).to_vec();
    let removed = bodies.remove(0);
    physics.0.remove(removed.handle);
    assert!(!physics.0.contains(removed.handle));
    assert_eq!(physics.0.node_positions(bodies[0].handle), &kept[..]);
    simulate(&mut physics, &bodies, 10);
}


fn volume(p: &[Vec3], indices: &[u32]) -> f32 {
    indices
        .chunks_exact(3)
        .map(|t| p[t[0] as usize].dot(p[t[1] as usize].cross(p[t[2] as usize])) / 6.0)
        .sum()
}

#[test]
fn squeezed_bodies_flatten_and_keep_their_volume() {
    // The cubes overlap by a fifth of their width.
    let (mut physics, bodies) = pressed_cubes(0.4);
    simulate(&mut physics, &bodies, 300);
    let rest = cube();
    let rest_volume = volume(&rest.positions, &rest.indices);
    for body in &bodies {
        let ratio = volume(&skin(&physics, body), &rest.indices) / rest_volume;
        assert!(ratio > 0.95, "the squeezed cube kept only {ratio} of its volume");
    }
    let face = |p: &&Vec3| (p.y - 0.5).abs() < 0.3 && p.z.abs() < 0.3;
    let right_of_left = skin(&physics, &bodies[0]).iter().filter(face).map(|p| p.x).fold(f32::MIN, f32::max);
    let left_of_right = skin(&physics, &bodies[1]).iter().filter(face).map(|p| p.x).fold(f32::MAX, f32::min);
    let overlap = right_of_left - left_of_right;
    assert!(overlap < 0.03, "the surfaces still overlap by {overlap}");
}

#[test]
fn bodies_put_down_overlapping_untangle_and_fall_asleep() {
    let mut physics = grounded();
    let shape = prepare_soft_body_shape(&[cube()]).expect("the cube fills with cells");
    let bodies: Vec<SoftBody> = (0..3)
        .map(|i| {
            spawn_soft_body_from_shape(
                &mut physics,
                &shape,
                vec![cube()],
                Vec3::new(0.8 * i as f32, 0.0, 0.0),
                Quat::IDENTITY,
            )
            .expect("the cube spawns")
        })
        .collect();
    simulate(&mut physics, &bodies, 360);
    for body in &bodies {
        assert!(physics.0.is_sleeping(body.handle), "the squeezed row never came to rest");
    }
}
