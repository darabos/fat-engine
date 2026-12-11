//! Contact sounds without the game: runs scripted collisions through the solver, prints what
//! the contact reports say, and renders what the synthesizer makes of them to WAV files.
//!
//!     cargo run --release --example sounds [out_dir]
use bevy::prelude::*;
use fat_engine::physics::solver::ContactReport;
use fat_engine::physics::{
    PHYSICS_HZ, Physics, SkinPart, SoftBody, SoftBodyShape, prepare_soft_body_shape,
    spawn_soft_body_from_shape,
};
use fat_engine::sound::{ContactSounds, Control, SAMPLE_RATE, SharedControl, Synth};

struct Asset {
    parts: Vec<SkinPart>,
    shape: SoftBodyShape,
    indices: Vec<u32>,
    rest: Vec<Vec3>,
    width: f32,
}

fn load(name: &str, scale: f32) -> Asset {
    let (doc, buffers, _) = gltf::import(format!("assets/{name}.glb")).expect("asset loads");
    let mut parts = Vec::new();
    let mut indices = Vec::new();
    let mut rest: Vec<Vec3> = Vec::new();
    for mesh in doc.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|b| Some(&buffers[b.index()]));
            let positions: Vec<Vec3> = reader
                .read_positions()
                .unwrap()
                .map(|p| Vec3::from(p) * scale)
                .collect();
            let part_indices: Vec<u32> = reader.read_indices().unwrap().into_u32().collect();
            let base = rest.len() as u32;
            indices.extend(part_indices.iter().map(|i| i + base));
            rest.extend(&positions);
            parts.push(SkinPart {
                mesh: Handle::default(),
                positions,
                normals: Vec::new(),
                indices: part_indices,
            });
        }
    }
    let shape = prepare_soft_body_shape(&parts).expect("lattice builds");
    let (lo, hi) = rest.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| {
        (lo.min(*p), hi.max(*p))
    });
    Asset {
        parts,
        shape,
        indices,
        rest,
        width: hi.x - lo.x,
    }
}

/// A unit cube standing on the ground, subdivided so it has vertices all over its faces.
fn cube() -> Asset {
    const N: u32 = 8;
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
    let parts = vec![SkinPart {
        mesh: Handle::default(),
        positions: positions.clone(),
        normals: Vec::new(),
        indices: indices.clone(),
    }];
    let shape = prepare_soft_body_shape(&parts).expect("lattice builds");
    Asset {
        parts,
        shape,
        indices,
        rest: positions,
        width: 1.0,
    }
}

fn spawn(physics: &mut Physics, asset: &Asset, at: Vec3) -> SoftBody {
    let parts = asset
        .parts
        .iter()
        .map(|p| SkinPart {
            mesh: Handle::default(),
            positions: p.positions.clone(),
            normals: Vec::new(),
            indices: p.indices.clone(),
        })
        .collect();
    spawn_soft_body_from_shape(physics, &asset.shape, parts, at, Quat::IDENTITY).unwrap()
}

fn world() -> Physics {
    let mut physics = Physics::default();
    physics.0.params.ground = Some(0.0);
    physics
}

fn summary(tick: usize, reports: &[ContactReport]) {
    for r in reports {
        println!(
            "  {tick:4} press {:6.2} slide {:5.2} impact {:5.2} mass {:5.2}",
            r.press, r.slide_speed, r.impact_speed, r.mass
        );
    }
}

/// Runs the physics and the sounds together, appending the audio to `audio`.
struct Recorder {
    sounds: ContactSounds,
    control: SharedControl,
    synth: Synth,
    audio: Vec<f32>,
    verbose: bool,
}

impl Recorder {
    fn step(&mut self, physics: &mut Physics, tick: usize) {
        let dt = 1.0 / PHYSICS_HZ as f32;
        physics.0.step(dt);
        let reports = physics.0.contact_reports();
        if self.verbose && (tick % 6 == 0 || reports.iter().any(|r| r.impact_speed > 0.0)) {
            summary(tick, reports);
        }
        {
            let mut control = self.control.lock().unwrap();
            self.sounds
                .update(reports, |p| (p.x / 3.0).clamp(-0.8, 0.8), &mut control);
            for i in &control.impacts {
                println!(
                    "  {tick:4} clap amp {:.2} bright {:.2} pitch {:.2}",
                    i.amp, i.brightness, i.pitch
                );
            }
            if tick % 6 == 0 {
                for q in &control.squeaks {
                    println!("  {tick:4} squeak amp {:.2} freq {:.0}", q.amp, q.freq);
                }
            }
        }
        let frames = (SAMPLE_RATE as f32 * dt) as usize;
        let start = self.audio.len();
        self.audio.resize(start + frames * 2, 0.0);
        self.synth.render(&mut self.audio[start..]);
    }

    fn silence(&mut self, seconds: f32) {
        let start = self.audio.len();
        self.audio
            .resize(start + (SAMPLE_RATE as f32 * seconds) as usize * 2, 0.0);
        self.synth.render(&mut self.audio[start..]);
    }
}

/// `b` approaches `a` at `speed`, presses into it, then slides along it at `slide`.
fn scenario(rec: &mut Recorder, a: &Asset, b: &Asset, speed: f32, slide: f32) {
    println!("approach {speed} slide {slide}");
    let dt = 1.0 / PHYSICS_HZ as f32;
    let mut physics = world();
    let _ba = spawn(&mut physics, a, Vec3::ZERO);
    let start = (a.width + b.width) * 0.5 + 1.0;
    let stop = (a.width + b.width) * 0.5 * 0.8;
    let bb = spawn(&mut physics, b, Vec3::X * start);
    let mut x = start;
    let mut z = 0.0;
    for tick in 0..150 {
        if tick > 30 {
            x = (x - speed * dt).max(stop);
        }
        if tick > 80 && tick < 120 {
            z += slide * dt * if tick < 100 { 1.0 } else { -1.0 };
        }
        physics
            .0
            .set_target(bb.handle, Vec3::new(x, 0.0, z), Quat::IDENTITY);
        rec.step(&mut physics, tick);
    }
    rec.silence(0.3);
}

/// A row of bodies put down touching, which should settle quietly.
fn row(rec: &mut Recorder, a: &Asset) {
    println!("row put down touching");
    let mut physics = world();
    for i in 0..4 {
        spawn(&mut physics, a, Vec3::X * (i as f32 * a.width * 0.9));
    }
    for tick in 0..120 {
        rec.step(&mut physics, tick);
    }
    rec.silence(0.3);
}

fn write_wav(path: &str, samples: &[f32]) {
    let data: Vec<u8> = samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
        .collect();
    let mut out = Vec::new();
    out.extend(b"RIFF");
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(SAMPLE_RATE.to_le_bytes());
    out.extend((SAMPLE_RATE * 4).to_le_bytes());
    out.extend(4u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    std::fs::write(path, out).expect("writes the WAV");
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".into());
    let control = SharedControl::default();
    let mut rec = Recorder {
        sounds: ContactSounds::default(),
        synth: Synth::new(control.clone()),
        control,
        audio: Vec::new(),
        verbose: std::env::var("VERBOSE").is_ok(),
    };
    let cube = cube();
    for (speed, slide) in [
        (1.0, 0.0),
        (2.5, 0.0),
        (5.0, 0.0),
        (1.0, 0.7),
        (1.0, 1.5),
        (1.0, 3.0),
    ] {
        scenario(&mut rec, &cube, &cube, speed, slide);
    }
    row(&mut rec, &cube);
    let squish = load("squish1", 1.5);
    let tree = load("tree", 1.5);
    scenario(&mut rec, &tree, &squish, 3.0, 2.0);
    let peak = rec.audio.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let nan = rec.audio.iter().any(|s| !s.is_finite());
    println!(
        "{:.1} s, peak {peak:.2}, non-finite {nan}",
        rec.audio.len() as f32 / 2.0 / SAMPLE_RATE as f32
    );
    write_wav(&format!("{dir}/contact_sounds.wav"), &rec.audio);
}
