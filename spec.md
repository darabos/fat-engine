We're creating a soft body game engine in Bevy. It is made up of two parts: logic and display.

Run any Lua script by passing its path as the only argument, for example `cargo run -- assets/scripts/logic.lua`. Lua's optional `_init()` hook runs once at startup, and `_update()` runs once per rendered frame. The global `game` table provides `add_entity(asset, x, y, scale)`, `set_camera_view(x, y, width, height)`, `btn(button)`, and `btnp(button)`. `btn` is true while a button is held; `btnp` is true only on the frame it is pressed. Both accept `up`, `down`, `left`, `right`, `space`, `enter`, uppercase `A`-`Z`, and `0`-`9` (including the numeric keypad); letters and numbers refer to physical keys and do not require Shift. Entity asset paths must include the `.glb` extension and are resolved relative to the script file. The optional `scale` (default 1) uniformly scales the entity, including its physics shape. Entity handles provide `move_to(x, y)`, `set_rotation(y_degrees, x_degrees, z_degrees)`, `set_scale(scale)`, and `remove()`. The last two rotation angles default to zero; rotations are composed as Y * X * Z (Z is applied first). `set_scale` sets the absolute uniform scale to a positive finite number; scales outside the simulation's numeric range produce a warning. Lua's x/y plane maps to world x/z, with the first rotation angle around world y.

On the logic side, each object has an asset name, a position, a rotation and a scale. Nothing more!

On the display side, we load the 3D mesh from the `assets` directory according to the asset name and turn it into a soft body. All primitives of all meshes in the file are loaded, so an asset can be authored from several pieces with different materials.

Hold the left mouse button and drag to orbit the camera around the center of the scene view, keeping its distance fixed. Vertical dragging is limited at the top and bottom poles to avoid flipping the view. Calling `game.set_camera_view` reframes the camera and resets it to the top-down view.

# Physics

Physics is our own small solver in `src/physics/`, made for one job: jelly bodies squishing into each other. It lives in the `Physics` Bevy resource and is stepped at 60 Hz in `FixedUpdate`; rendering interpolates between steps.

- `lattice.rs` turns an asset's merged primitives into a shared template (built once per asset): a regular lattice of cells embedding the mesh (`cells_across` cells along its longest side), collision spheres, and the trilinear skin binding of every vertex. Inside and outside come from generalized winding numbers, so meshes made of several overlapping or slightly open pieces work.
- Only the lattice is simulated. Mesh vertices ride it by trilinear interpolation, and normals by the cofactor of the lattice's deformation gradient, so authored normals and hard edges survive deformation.
- Collision spheres: every interior lattice node gets a sphere as large as its distance to the surface, and the surface itself is covered by small spheres tucked just inside it. Contacts therefore start at the visible surface, and deep overlaps still push the bodies apart from their cores.
- Each substep, every cell is pulled toward a rigidly rotated copy of its rest shape (lattice shape matching), the body's total volume is restored along its gradient, the whole body is pulled rigidly toward the logic pose, and overlapping spheres of different bodies, and the ground plane, are pushed apart. The logic side owns location and orientation; the anchor never resists deformation, only rigid displacement, so physics owns the squish and the wobble.
- Bodies pressed together flatten against each other instead of interpenetrating: contacts are hard (`contact_stiffness` 1), and the cells are soft. Cells squashed under half their volume stiffen so they don't fold inside out. Volume lost at a contact bulges out wherever the body is free, through a single volume constraint per body (`volume_stiffness`).
- Pre-existing overlaps are separated no faster than `separation_speed`, so bodies spawned or moved into each other ooze apart instead of exploding. Sphere pairs that already passed each other (as when bodies are put down overlapping) push apart as if mirrored back across the plane between the two bodies, so the bodies don't tangle. Contacts may move no part of a body further than `max_deformation` (relative to its size) from its best rigid fit, so impossible squeezes, like two bodies in the same place, overlap instead of stretching without end.
- Bodies in contact fall asleep together, as an island, once all of them have been still (by root mean square node speed) for a while, and a moving body pressing into a sleeping island wakes all of it. An idle scene costs nothing, and sleeping bodies are not re-skinned.
- Per-body work, pair detection, contacts (in batches of pairs that share no body) and skinning run in parallel with rayon.

Tuning lives in `lattice_params()` and `solver_params()` in `src/physics.rs`. Benchmark the demo scene with `cargo run --release --example physics_bench`; `cargo run --example tune` compares solver settings on squeezed rows of trees (sag, jitter, overlap, cost); `cargo run --release --example squish` measures how pairs and rows of assets squish (interpenetration, volume, jitter, settling, recovery) and can draw cross-sections.

Scripts can set `game.params.ground` to the ground height in world coordinates, or `nil` to disable the ground. The visible ground plane follows this setting.

Create a demo where a few assets are loaded from `assets/animals` and placed on a plane in this engine. Let the player move one of the bodies with the arrow keys.

# Sound

Contact sounds are synthesized, not recorded (`src/sound.rs`). After each step the solver reports
every touching pair of bodies: where they touch, how hard they press (in weights of the lighter
body), how fast their surfaces slide past each other, and, for a pair that just started touching,
how fast they approached. Bodies get 30 steps to settle after they are added before they make any
sound, so things put down overlapping don't clap.

- **Clap** when a pair starts touching faster than 0.5 m/s: a noise burst plus a low wobble that
  drops in pitch. Faster is louder and brighter; heavier bodies sound lower.
- **Squeak** while a pair slides and presses: a jittery sawtooth through a resonant filter. It
  starts and stops at different levels so it doesn't flicker; pitch rises with sliding speed and
  pressure. At most three squeak at once, the loudest.

The tuning is in `SoundParams`. `cargo run --release --example sounds <dir>` plays scripted
collisions through the physics and writes what the synthesizer makes of them to
`<dir>/contact_sounds.wav`.
