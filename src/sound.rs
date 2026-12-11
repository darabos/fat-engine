//! Procedural contact sounds: a wet clap when bodies hit each other, and a rubbery squeak when
//! their surfaces slide past each other while pressed together.
//!
//! The physics reports what each touching pair did ([`ContactReport`]); [`ContactSounds`] turns
//! that into voices for the [`Synth`], which runs on the audio thread as one endless stream.

use crate::physics::solver::ContactReport;
use bevy::audio::{AddAudioSource, Decodable, Source};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use std::f32::consts::{FRAC_PI_4, PI, TAU};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const SAMPLE_RATE: u32 = 44_100;

/// A clap to start playing.
#[derive(Clone, Copy, Debug)]
pub struct Impact {
    /// Loudness, 0 to 1.
    pub amp: f32,
    /// 0 for a dull thud, 1 for a sharp slap.
    pub brightness: f32,
    /// Pitch factor: 1 for a body of the reference size, lower for bigger ones.
    pub pitch: f32,
    /// -1 left to 1 right.
    pub pan: f32,
}

/// A squeak that should be sounding now.
#[derive(Clone, Copy, Debug)]
pub struct Squeak {
    pub id: u64,
    pub amp: f32,
    pub freq: f32,
    pub pan: f32,
}

/// What the game asks of the synthesizer; the audio thread picks it up between blocks.
#[derive(Default)]
pub struct Control {
    pub impacts: Vec<Impact>,
    pub squeaks: Vec<Squeak>,
}

pub type SharedControl = Arc<Mutex<Control>>;

/// Tuning for turning contact reports into sounds.
#[derive(Clone, Copy, Debug)]
pub struct SoundParams {
    /// Approach speed below which touching makes no clap.
    pub impact_min_speed: f32,
    /// Approach speed of the loudest clap.
    pub impact_max_speed: f32,
    /// Sliding speed that doesn't count: the jiggle of bodies just pressed together.
    pub slide_min_speed: f32,
    /// Squeaking starts above this drive and stops below `squeak_off`.
    pub squeak_on: f32,
    pub squeak_off: f32,
    /// Drive of the loudest squeak.
    pub squeak_full: f32,
    pub max_squeaks: usize,
    /// Mass that sounds at the base pitch; heavier bodies sound lower.
    pub reference_mass: f32,
    pub volume: f32,
}

impl Default for SoundParams {
    fn default() -> Self {
        Self {
            impact_min_speed: 0.5,
            impact_max_speed: 5.0,
            slide_min_speed: 0.35,
            squeak_on: 0.15,
            squeak_off: 0.07,
            squeak_full: 1.2,
            max_squeaks: 3,
            reference_mass: 2.0,
            volume: 0.8,
        }
    }
}

/// Turns contact reports into claps and squeaks, remembering which pairs are squeaking.
#[derive(Default)]
pub struct ContactSounds {
    pub params: SoundParams,
    squeaking: HashMap<u64, f32>,
}

impl ContactSounds {
    pub fn new(params: SoundParams) -> Self {
        Self {
            params,
            ..default()
        }
    }

    /// Updates `control` from one physics step's reports. `pan` places a point left to right.
    pub fn update(
        &mut self,
        reports: &[ContactReport],
        pan: impl Fn(Vec3) -> f32,
        control: &mut Control,
    ) {
        let p = self.params;
        let mut squeaks = Vec::new();
        let mut still_squeaking = HashMap::new();
        for r in reports.iter().filter(|r| r.settled) {
            let pitch = (p.reference_mass / r.mass.max(1e-3)).cbrt().clamp(0.4, 2.5);
            if r.impact_speed > p.impact_min_speed {
                let level = ((r.impact_speed - p.impact_min_speed)
                    / (p.impact_max_speed - p.impact_min_speed))
                    .clamp(0.0, 1.0);
                control.impacts.push(Impact {
                    amp: p.volume * (0.15 + 0.85 * level.powf(0.7)),
                    brightness: level,
                    pitch,
                    pan: pan(r.point),
                });
            }
            let id = ((r.a.index() as u64) << 32) | r.b.index() as u64;
            let drive = (r.slide_speed - p.slide_min_speed).max(0.0) * r.press.max(0.0).sqrt();
            let was_on = self.squeaking.contains_key(&id);
            if drive > p.squeak_on || (was_on && drive > p.squeak_off) {
                still_squeaking.insert(id, drive);
                let level =
                    ((drive - p.squeak_off) / (p.squeak_full - p.squeak_off)).clamp(0.0, 1.0);
                let freq = 520.0
                    * pitch
                    * (1.0 + 0.35 * r.slide_speed.min(4.0))
                    * (1.0 + 0.25 * r.press.min(3.0));
                squeaks.push(Squeak {
                    id,
                    amp: p.volume * 0.35 * level.sqrt(),
                    freq: freq.min(3000.0),
                    pan: pan(r.point),
                });
            }
        }
        // Without an audio device nothing takes them.
        let excess = control.impacts.len().saturating_sub(32);
        control.impacts.drain(..excess);
        squeaks.sort_by(|a, b| b.amp.total_cmp(&a.amp));
        squeaks.truncate(p.max_squeaks);
        self.squeaking = still_squeaking;
        control.squeaks = squeaks;
    }
}

/// A small fast random number generator for noise.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

/// A state-variable filter (topology-preserving transform).
#[derive(Default, Clone, Copy)]
struct Svf {
    ic1: f32,
    ic2: f32,
}

impl Svf {
    /// Returns (band-pass, low-pass).
    fn run(&mut self, x: f32, cutoff: f32, q: f32) -> (f32, f32) {
        let g = (PI * cutoff.min(0.45 * SAMPLE_RATE as f32) / SAMPLE_RATE as f32).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (v1, v2)
    }
}

fn pan_gains(pan: f32) -> (f32, f32) {
    let angle = (pan.clamp(-1.0, 1.0) + 1.0) * FRAC_PI_4;
    (angle.cos(), angle.sin())
}

struct ClapVoice {
    impact: Impact,
    t: f32,
    phase: f32,
    noise: Svf,
    body: Svf,
}

impl ClapVoice {
    const LENGTH: f32 = 0.35;

    fn sample(&mut self, rng: &mut Rng) -> f32 {
        let dt = 1.0 / SAMPLE_RATE as f32;
        let i = self.impact;
        let t = self.t;
        self.t += dt;
        // The slap: a burst of noise, brighter for harder hits.
        let attack = 1.0 - (-t / 0.0008).exp();
        let cutoff = (900.0 + 2800.0 * i.brightness) * i.pitch.sqrt();
        let (bp, _) = self.noise.run(rng.next(), cutoff, 0.9);
        let slap = bp * attack * (-t / (0.018 + 0.02 * i.brightness)).exp();
        // The jelly: a low wobble whose pitch drops as it settles.
        let f = 110.0 * i.pitch * (1.0 + 1.2 * (-t / 0.012).exp());
        self.phase = (self.phase + f * dt) % 1.0;
        let wobble = (self.phase * TAU).sin() * attack * (-t / 0.07).exp();
        // A wet, squelchy tail.
        let (_, squelch) = self.body.run(rng.next(), 300.0 * i.pitch, 4.0);
        let tail = squelch * (-t / 0.05).exp() * 0.5;
        i.amp * (1.6 * slap + 0.7 * wobble + tail)
    }
}

struct SqueakVoice {
    id: u64,
    target: Squeak,
    amp: f32,
    freq: f32,
    pan: f32,
    phase: f32,
    /// This cycle's pitch and loudness wobble: rubber sticks and slips a little unevenly.
    cycle_jitter: f32,
    cycle_amp: f32,
    drift: f32,
    vibrato: f32,
    formant: Svf,
    tone: Svf,
}

impl SqueakVoice {
    fn new(target: Squeak) -> Self {
        Self {
            id: target.id,
            target,
            amp: 0.0,
            freq: target.freq,
            pan: target.pan,
            phase: 0.0,
            cycle_jitter: 1.0,
            cycle_amp: 1.0,
            drift: 0.0,
            vibrato: (target.id % 97) as f32,
            formant: Svf::default(),
            tone: Svf::default(),
        }
    }

    fn sample(&mut self, rng: &mut Rng) -> f32 {
        let dt = 1.0 / SAMPLE_RATE as f32;
        let goal = self.target.amp;
        let rate = if goal > self.amp {
            1.0 / 0.015
        } else {
            1.0 / 0.06
        };
        self.amp += (goal - self.amp) * (rate * dt).min(1.0);
        self.freq += (self.target.freq - self.freq) * (dt / 0.03).min(1.0);
        self.pan += (self.target.pan - self.pan) * (dt / 0.05).min(1.0);
        self.drift = (self.drift + rng.next() * 0.002).clamp(-0.06, 0.06);
        self.vibrato += 7.0 * dt;
        let f =
            self.freq * self.cycle_jitter * (1.0 + self.drift + 0.015 * (self.vibrato * TAU).sin());
        self.phase += f * dt;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.cycle_jitter = 1.0 + 0.03 * rng.next();
            self.cycle_amp = 0.8 + 0.2 * rng.next();
        }
        // Stick-slip: a slow build and a sudden release, like a sawtooth.
        let saw = 2.0 * self.phase - 1.0;
        let (bp, _) = self.formant.run(saw, f * 2.0, 3.0);
        let (_, lp) = self.tone.run(saw, 3500.0, 0.7);
        self.amp * self.cycle_amp * (1.2 * bp + 0.25 * lp)
    }
}

/// Mixes the claps and squeaks into interleaved stereo samples.
pub struct Synth {
    control: SharedControl,
    claps: Vec<ClapVoice>,
    squeaks: Vec<SqueakVoice>,
    rng: Rng,
}

impl Synth {
    const MAX_CLAPS: usize = 12;
    /// Frames between looks at the control.
    pub const BLOCK: usize = 128;

    pub fn new(control: SharedControl) -> Self {
        Self {
            control,
            claps: Vec::new(),
            squeaks: Vec::new(),
            rng: Rng(0x9e37_79b9),
        }
    }

    fn poll(&mut self) {
        let Ok(mut control) = self.control.try_lock() else {
            return;
        };
        for impact in control.impacts.drain(..) {
            if self.claps.len() >= Self::MAX_CLAPS {
                // Drop the one that has faded the most.
                let oldest = (0..self.claps.len())
                    .max_by(|&a, &b| self.claps[a].t.total_cmp(&self.claps[b].t))
                    .unwrap();
                self.claps.swap_remove(oldest);
            }
            self.claps.push(ClapVoice {
                impact,
                t: 0.0,
                phase: 0.0,
                noise: Svf::default(),
                body: Svf::default(),
            });
        }
        for voice in &mut self.squeaks {
            voice.target.amp = 0.0;
        }
        for &target in &control.squeaks {
            match self.squeaks.iter_mut().find(|v| v.id == target.id) {
                Some(voice) => voice.target = target,
                None => self.squeaks.push(SqueakVoice::new(target)),
            }
        }
    }

    /// Fills `out` with interleaved stereo samples.
    pub fn render(&mut self, out: &mut [f32]) {
        for block in out.chunks_mut(Self::BLOCK * 2) {
            self.poll();
            for frame in block.chunks_exact_mut(2) {
                let (mut l, mut r) = (0.0, 0.0);
                for voice in &mut self.claps {
                    let s = voice.sample(&mut self.rng);
                    let (gl, gr) = pan_gains(voice.impact.pan);
                    l += s * gl;
                    r += s * gr;
                }
                for voice in &mut self.squeaks {
                    let s = voice.sample(&mut self.rng);
                    let (gl, gr) = pan_gains(voice.pan);
                    l += s * gl;
                    r += s * gr;
                }
                frame[0] = l.tanh();
                frame[1] = r.tanh();
            }
            self.claps.retain(|v| v.t < ClapVoice::LENGTH);
            self.squeaks.retain(|v| v.target.amp > 0.0 || v.amp > 1e-4);
        }
    }
}

/// The synthesizer as a Bevy audio source.
#[derive(Asset, TypePath)]
pub struct SynthSource {
    pub control: SharedControl,
}

pub struct SynthStream {
    synth: Synth,
    buffer: Vec<f32>,
    next: usize,
}

impl Iterator for SynthStream {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if self.next >= self.buffer.len() {
            self.synth.render(&mut self.buffer);
            self.next = 0;
        }
        self.next += 1;
        Some(self.buffer[self.next - 1])
    }
}

impl Source for SynthStream {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        2
    }

    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

impl Decodable for SynthSource {
    type DecoderItem = f32;
    type Decoder = SynthStream;

    fn decoder(&self) -> SynthStream {
        SynthStream {
            synth: Synth::new(self.control.clone()),
            buffer: vec![0.0; Synth::BLOCK * 2],
            next: usize::MAX,
        }
    }
}

#[derive(Resource)]
struct Sounds {
    mapping: ContactSounds,
    control: SharedControl,
}

pub struct ContactSoundPlugin;

impl Plugin for ContactSoundPlugin {
    fn build(&self, app: &mut App) {
        app.add_audio_source::<SynthSource>()
            .insert_resource(Sounds {
                mapping: ContactSounds::default(),
                control: SharedControl::default(),
            })
            .add_systems(Startup, start_synth)
            .add_systems(
                FixedUpdate,
                report_contacts.after(crate::physics::step_physics),
            );
    }
}

fn start_synth(
    mut commands: Commands,
    sounds: Res<Sounds>,
    mut sources: ResMut<Assets<SynthSource>>,
) {
    let source = sources.add(SynthSource {
        control: sounds.control.clone(),
    });
    commands.spawn(AudioPlayer(source));
}

fn report_contacts(
    physics: Res<crate::physics::Physics>,
    mut sounds: ResMut<Sounds>,
    camera: Query<&GlobalTransform, With<Camera3d>>,
) {
    let listener = camera.iter().next().copied().unwrap_or_default();
    let pan = |point: Vec3| {
        let offset = point - listener.translation();
        let side = offset.dot(*listener.right());
        (side / offset.length().max(1.0) * 1.5).clamp(-0.8, 0.8)
    };
    let sounds = &mut *sounds;
    let mut control = sounds.control.lock().unwrap();
    sounds
        .mapping
        .update(physics.0.contact_reports(), pan, &mut control);
}
