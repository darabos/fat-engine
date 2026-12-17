use bevy::asset::{LoadState, UnapprovedPathMode};
use bevy::diagnostic::{FrameTimeDiagnosticsPlugin, LogDiagnosticsPlugin};
use bevy::gltf::{Gltf, GltfMesh};
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::window::PrimaryWindow;
use fat_engine::physics::{
    Physics, SkinPart, SoftBody, SoftBodyPlugin, SoftBodyShape, prepare_soft_body_shape,
    spawn_soft_body_from_shape,
};
use fat_engine::scripting::{GameCommand, SCRIPT_BUTTONS, ScriptRuntime};
use fat_engine::sound::ContactSoundPlugin;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn script_asset_plugin(script_directory: &Path) -> AssetPlugin {
    AssetPlugin {
        file_path: script_directory.to_string_lossy().into_owned(),
        unapproved_path_mode: UnapprovedPathMode::Deny,
        ..default()
    }
}

#[derive(Clone, Debug)]
struct LogicBody {
    handle: u64,
    asset_path: String,
    position: Vec3,
    rotation: Quat,
    scale: f32,
    active: bool,
}

#[derive(Resource, Default)]
struct GameBodies(Vec<LogicBody>);

#[derive(Resource, Default)]
struct BodyAssets {
    handles: Vec<Handle<Gltf>>,
    spawned: Vec<bool>,
    by_path: HashMap<String, Handle<Gltf>>,
    /// Prepared shapes by asset path and scale (as bits).
    shapes: HashMap<(String, u32), SoftBodyShape>,
}

#[derive(Component)]
struct LogicFrame {
    handle: u64,
}

#[derive(Component)]
struct GroundPlane;

fn main() {
    let mut args = env::args_os().skip(1);
    let script_path = args
        .next()
        .map(PathBuf::from)
        .expect("usage: fat-engine <script-path>");
    assert!(
        args.next().is_none(),
        "expected exactly one command-line argument: script path"
    );
    let script_path = fs::canonicalize(&script_path)
        .unwrap_or_else(|error| panic!("failed to resolve {}: {error}", script_path.display()));
    let asset_root = script_path.parent().unwrap_or_else(|| Path::new(""));
    let script = fs::read_to_string(&script_path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script_path.display()));
    let script_runtime = ScriptRuntime::new(&script, &script_path.display().to_string())
        .unwrap_or_else(|error| panic!("failed to initialize {}: {error}", script_path.display()));

    App::new()
        .add_plugins(DefaultPlugins.set(script_asset_plugin(asset_root)))
        .add_plugins((
            FrameTimeDiagnosticsPlugin::default(),
            LogDiagnosticsPlugin::default(),
        ))
        .add_plugins((SoftBodyPlugin, ContactSoundPlugin))
        .insert_resource(GameBodies::default())
        .insert_resource(BodyAssets::default())
        .insert_resource(CameraView::default())
        .insert_non_send_resource(script_runtime)
        .add_systems(Startup, (setup, run_script_init).chain())
        .add_systems(
            Update,
            (
                run_script_update,
                apply_script_commands,
                sync_ground_plane,
                spawn_loaded_bodies,
                sync_logic_frames,
                update_camera_view,
                orbit_camera,
            )
                .chain(),
        )
        .run();
}

#[derive(Resource, Default)]
struct CameraView(Option<(f32, f32, f32, f32)>);

#[derive(Component)]
struct OrbitCamera {
    target: Vec3,
    distance: f32,
    yaw: f32,
    pitch: f32,
}

impl OrbitCamera {
    fn transform(&self) -> Transform {
        let rotation = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);
        Transform::from_translation(self.target + rotation * Vec3::Y * self.distance)
            .looking_at(self.target, rotation * -Vec3::Z)
    }

    fn drag(&mut self, delta: Vec2) {
        const RADIANS_PER_PIXEL: f32 = 0.005;
        self.yaw = (self.yaw - delta.x * RADIANS_PER_PIXEL).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + delta.y * RADIANS_PER_PIXEL).clamp(0.0, std::f32::consts::PI);
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let position = Vec3::new(7.0, 8.0, 9.0);
    let orbit = OrbitCamera {
        target: Vec3::ZERO,
        distance: position.length(),
        yaw: position.x.atan2(position.z),
        pitch: (position.y / position.length()).acos(),
    };
    commands.spawn((Camera3d::default(), orbit.transform(), orbit));
    commands.spawn((
        PointLight {
            intensity: 1800.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 5000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, 0.8, 2.5, 0.0)),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(20.0, 20.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.18, 0.22, 0.2),
            ..default()
        })),
        Transform::from_xyz(4.0, 0.0, 4.0),
        Visibility::Hidden,
        GroundPlane,
    ));
}

fn sync_ground_plane(
    physics: Res<Physics>,
    mut planes: Query<(&mut Transform, &mut Visibility), With<GroundPlane>>,
) {
    for (mut transform, mut visibility) in &mut planes {
        match physics.0.params.ground {
            Some(height) => {
                if transform.translation.y != height {
                    transform.translation.y = height;
                }
                if *visibility != Visibility::Visible {
                    *visibility = Visibility::Visible;
                }
            }
            None => {
                if *visibility != Visibility::Hidden {
                    *visibility = Visibility::Hidden;
                }
            }
        }
    }
}

fn run_script_init(runtime: NonSendMut<ScriptRuntime>) {
    runtime.initialize().expect("Lua _init hook failed");
}

fn run_script_update(keyboard: Res<ButtonInput<KeyCode>>, mut runtime: NonSendMut<ScriptRuntime>) {
    let pressed: Vec<&str> = SCRIPT_BUTTONS
        .iter()
        .filter_map(|(name, key)| keyboard.pressed(*key).then_some(*name))
        .collect();
    let just_pressed: Vec<&str> = SCRIPT_BUTTONS
        .iter()
        .filter_map(|(name, key)| keyboard.just_pressed(*key).then_some(*name))
        .collect();
    runtime
        .update(&pressed, &just_pressed)
        .expect("Lua _update hook failed");
}

fn apply_script_commands(
    mut commands: Commands,
    mut runtime: NonSendMut<ScriptRuntime>,
    mut bodies: ResMut<GameBodies>,
    mut body_assets: ResMut<BodyAssets>,
    asset_server: Res<AssetServer>,
    mut camera_view: ResMut<CameraView>,
    mut physics: ResMut<Physics>,
    entities: Query<(Entity, &LogicFrame, &SoftBody)>,
) {
    for command in runtime.drain_commands() {
        match command {
            GameCommand::AddEntity {
                handle,
                asset_name,
                x,
                y,
                scale,
            } => {
                if bodies.0.iter().any(|body| body.handle == handle) {
                    warn!("Lua attempted to reuse entity handle {handle}");
                    continue;
                }
                let asset_handle = body_assets
                    .by_path
                    .entry(asset_name.clone())
                    .or_insert_with(|| asset_server.load_override(asset_name.clone()))
                    .clone();
                bodies.0.push(LogicBody {
                    handle,
                    asset_path: asset_name,
                    position: Vec3::new(x, 0.0, y),
                    rotation: Quat::IDENTITY,
                    scale,
                    active: true,
                });
                body_assets.handles.push(asset_handle);
                body_assets.spawned.push(false);
            }
            GameCommand::MoveTo { handle, x, y } => {
                if let Some(body) = bodies.0.iter_mut().find(|body| body.handle == handle) {
                    body.position.x = x;
                    body.position.z = y;
                } else {
                    warn!("Lua attempted to move unknown entity handle {handle}");
                }
            }
            GameCommand::SetRotation {
                handle,
                degrees,
                x_degrees,
                z_degrees,
            } => {
                if let Some(body) = bodies.0.iter_mut().find(|body| body.handle == handle) {
                    body.rotation = Quat::from_euler(
                        EulerRot::YXZ,
                        degrees.to_radians(),
                        x_degrees.to_radians(),
                        z_degrees.to_radians(),
                    );
                } else {
                    warn!("Lua attempted to rotate unknown entity handle {handle}");
                }
            }
            GameCommand::SetScale { handle, scale } => {
                if let Some(body) = bodies
                    .0
                    .iter_mut()
                    .find(|body| body.handle == handle && body.active)
                {
                    if body.scale == scale {
                        continue;
                    }
                    if let Some((_, _, soft_body)) =
                        entities.iter().find(|(_, frame, _)| frame.handle == handle)
                    {
                        let factor = scale / body.scale;
                        if let Err(error) = physics.0.rescale(soft_body.handle, factor) {
                            warn!(
                                "cannot scale entity {handle} from {} to {scale}: {error}",
                                body.scale
                            );
                            continue;
                        }
                    }
                    body.scale = scale;
                } else {
                    warn!("Lua attempted to scale unknown or removed entity handle {handle}");
                }
            }
            GameCommand::RemoveEntity { handle } => {
                let Some(body) = bodies.0.iter_mut().find(|body| body.handle == handle) else {
                    warn!("Lua attempted to remove unknown entity handle {handle}");
                    continue;
                };
                body.active = false;
                for (entity, frame, soft_body) in &entities {
                    if frame.handle == handle {
                        physics.0.remove(soft_body.handle);
                        commands.entity(entity).despawn();
                        break;
                    }
                }
            }
            GameCommand::SetCameraView {
                x,
                y,
                width,
                height,
            } => camera_view.0 = Some((x, y, width, height)),
            GameCommand::SetSolverParam(param) => param.apply(&mut physics.0.params),
        }
    }
}

fn spawn_loaded_bodies(
    mut commands: Commands,
    bodies: Res<GameBodies>,
    mut body_assets: ResMut<BodyAssets>,
    asset_server: Res<AssetServer>,
    gltfs: Res<Assets<Gltf>>,
    gltf_meshes: Res<Assets<GltfMesh>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut physics: ResMut<Physics>,
) {
    let handles = body_assets.handles.clone();
    for (index, handle) in handles.iter().enumerate() {
        if body_assets.spawned[index] {
            continue;
        }
        if !bodies.0[index].active {
            body_assets.spawned[index] = true;
            continue;
        }
        let Some(gltf) = gltfs.get(handle) else {
            if let Some(LoadState::Failed(error)) = asset_server.get_load_state(handle.id()) {
                warn!(
                    "failed to load script entity asset {}: {error}",
                    bodies.0[index].asset_path
                );
                body_assets.spawned[index] = true;
            }
            continue;
        };
        let body = &bodies.0[index];
        // Every primitive must be loaded before any of them is turned into a render mesh.
        if gltf
            .meshes
            .iter()
            .filter_map(|handle| gltf_meshes.get(handle))
            .flat_map(|gltf_mesh| &gltf_mesh.primitives)
            .any(|primitive| meshes.get(&primitive.mesh).is_none())
        {
            continue;
        }
        body_assets.spawned[index] = true;

        let mut parts = Vec::new();
        let mut materials = Vec::new();
        for gltf_mesh_handle in &gltf.meshes {
            let Some(gltf_mesh) = gltf_meshes.get(gltf_mesh_handle) else {
                continue;
            };
            for primitive in &gltf_mesh.primitives {
                let Some(source_mesh) = meshes.get(&primitive.mesh) else {
                    continue;
                };
                if source_mesh.primitive_topology() != PrimitiveTopology::TriangleList {
                    warn!("{}: skipping a non-triangle primitive", body.asset_path);
                    continue;
                }
                let (Some(positions), Some(indices)) =
                    (extract_positions(source_mesh), extract_indices(source_mesh))
                else {
                    warn!(
                        "{}: skipping a primitive without positions or indices",
                        body.asset_path
                    );
                    continue;
                };
                let positions: Vec<Vec3> = positions.into_iter().map(|p| p * body.scale).collect();
                let normals = extract_normals(source_mesh).unwrap_or_default();
                // A private copy, so two bodies of the same asset deform independently.
                let copy = source_mesh.clone();
                let render_mesh = meshes.add(copy);
                materials.push(primitive.material.clone().unwrap_or_default());
                parts.push(SkinPart {
                    mesh: render_mesh,
                    positions,
                    normals,
                    indices,
                });
            }
        }
        if parts.is_empty() {
            warn!("GLB body {} has no usable primitive", body.asset_path);
            continue;
        }

        let shape_key = (body.asset_path.clone(), body.scale.to_bits());
        if !body_assets.shapes.contains_key(&shape_key) {
            let Some(shape) = prepare_soft_body_shape(&parts) else {
                warn!(
                    "GLB body {} could not be filled with cells",
                    body.asset_path
                );
                continue;
            };
            info!(
                "prepared soft-body shape for {}: primitives={}",
                body.asset_path,
                parts.len()
            );
            body_assets.shapes.insert(shape_key.clone(), shape);
        }

        let vertices: usize = parts.iter().map(|part| part.positions.len()).sum();
        let triangles: usize = parts.iter().map(|part| part.indices.len() / 3).sum();
        let render_meshes: Vec<Handle<Mesh>> = parts.iter().map(|part| part.mesh.clone()).collect();
        let shape = body_assets
            .shapes
            .get(&shape_key)
            .expect("shape was prepared or already cached");
        let Some(soft_body) =
            spawn_soft_body_from_shape(&mut physics, shape, parts, body.position, body.rotation)
        else {
            warn!(
                "GLB body {} could not be spawned from its cached shape",
                body.asset_path
            );
            continue;
        };
        debug!(
            "spawned {} instance: primitives={} vertices={} triangles={}",
            body.asset_path,
            render_meshes.len(),
            vertices,
            triangles
        );
        let body_entity = commands
            .spawn((
                LogicFrame {
                    handle: body.handle,
                },
                soft_body,
                Transform::default(),
                Visibility::default(),
            ))
            .id();
        commands.entity(body_entity).with_children(|parent| {
            for (mesh, material) in render_meshes.into_iter().zip(materials) {
                parent.spawn((Mesh3d(mesh), MeshMaterial3d(material)));
            }
        });
    }
}

fn extract_positions(mesh: &Mesh) -> Option<Vec<Vec3>> {
    match mesh.attribute(Mesh::ATTRIBUTE_POSITION)? {
        VertexAttributeValues::Float32x3(values) => Some(
            values
                .iter()
                .map(|value| Vec3::from_array(*value))
                .collect(),
        ),
        _ => None,
    }
}

fn extract_normals(mesh: &Mesh) -> Option<Vec<Vec3>> {
    match mesh.attribute(Mesh::ATTRIBUTE_NORMAL)? {
        VertexAttributeValues::Float32x3(values) => Some(
            values
                .iter()
                .map(|value| Vec3::from_array(*value))
                .collect(),
        ),
        _ => None,
    }
}

fn extract_indices(mesh: &Mesh) -> Option<Vec<u32>> {
    match mesh.indices()? {
        Indices::U16(values) => Some(values.iter().map(|value| u32::from(*value)).collect()),
        Indices::U32(values) => Some(values.clone()),
    }
}

fn sync_logic_frames(bodies: Res<GameBodies>, mut query: Query<(&LogicFrame, &mut SoftBody)>) {
    if !bodies.is_changed() {
        return;
    }
    for (frame, mut soft_body) in &mut query {
        let Some(body) = bodies.0.iter().find(|body| body.handle == frame.handle) else {
            continue;
        };
        if !body.active {
            continue;
        }
        soft_body.position = body.position;
        soft_body.rotation = body.rotation;
    }
}

fn update_camera_view(
    camera_view: Res<CameraView>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut cameras: Query<(&mut Transform, &Projection, &mut OrbitCamera), With<Camera3d>>,
) {
    if !camera_view.is_changed() {
        return;
    }
    let Some((x, y, width, height)) = camera_view.0 else {
        return;
    };
    let aspect = windows
        .single()
        .map(|window| window.width() / window.height())
        .unwrap_or(1.0)
        .max(f32::EPSILON);
    let visible_span = height.max(width / aspect);
    let center = Vec3::new(x + width * 0.5, 0.0, y + height * 0.5);
    for (mut transform, projection, mut orbit) in &mut cameras {
        let distance = match projection {
            Projection::Perspective(perspective) => {
                visible_span * 0.5 / (perspective.fov * 0.5).tan() * 1.1
            }
            _ => visible_span + 1.0,
        };
        orbit.target = center;
        orbit.distance = distance;
        orbit.yaw = 0.0;
        orbit.pitch = 0.0;
        *transform = orbit.transform();
    }
}

fn orbit_camera(
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mouse_motion: Res<AccumulatedMouseMotion>,
    mut cameras: Query<(&mut Transform, &mut OrbitCamera), With<Camera3d>>,
) {
    if !mouse_buttons.pressed(MouseButton::Left) || mouse_motion.delta == Vec2::ZERO {
        return;
    }
    for (mut transform, mut orbit) in &mut cameras {
        orbit.drag(mouse_motion.delta * Vec2{x: 1.0, y: -1.0});
        *transform = orbit.transform();
    }
}

#[cfg(test)]
mod script_input_tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn btn_tracks_held_keys_and_aliases() {
        let runtime = ScriptRuntime::new(
            r#"
                function _update()
                    if game.btn("A") then game.add_entity("held A", 0, 0) end
                    if game.btnp("A") then game.add_entity("pressed A", 0, 0) end
                    if game.btn("1") then game.add_entity("held 1", 0, 0) end
                end
            "#,
            "test.lua",
        )
        .unwrap();
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>()
            .insert_non_send_resource(runtime)
            .add_systems(Update, run_script_update);

        fn names(app: &mut App) -> HashSet<String> {
            app.update();
            app.world_mut()
                .non_send_resource_mut::<ScriptRuntime>()
                .drain_commands()
                .into_iter()
                .filter_map(|command| match command {
                    GameCommand::AddEntity { asset_name, .. } => Some(asset_name),
                    _ => None,
                })
                .collect()
        }

        assert!(names(&mut app).is_empty());
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyA);
        assert_eq!(
            names(&mut app),
            ["held A".to_owned(), "pressed A".to_owned()].into()
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        assert_eq!(names(&mut app), ["held A".to_owned()].into());
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyA);
        assert!(names(&mut app).is_empty());

        let input = &mut app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        input.press(KeyCode::Digit1);
        input.press(KeyCode::Numpad1);
        assert_eq!(names(&mut app), ["held 1".to_owned()].into());
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Digit1);
        assert_eq!(names(&mut app), ["held 1".to_owned()].into());
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Numpad1);
        assert!(names(&mut app).is_empty());
    }

    #[test]
    fn lua_receives_all_supported_keys_only_on_the_press_frame() {
        let runtime = ScriptRuntime::new(
            r#"
                function _update()
                    local keys = { "up", "down", "left", "right", "space", "enter" }
                    for code = string.byte("0"), string.byte("9") do
                        table.insert(keys, string.char(code))
                    end
                    for code = string.byte("A"), string.byte("Z") do
                        table.insert(keys, string.char(code))
                    end
                    for _, key in ipairs(keys) do
                        if game.btnp(key) then game.add_entity(key, 0, 0) end
                    end
                end
            "#,
            "test.lua",
        )
        .unwrap();
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>()
            .insert_non_send_resource(runtime)
            .add_systems(Update, run_script_update);
        app.update();
        assert!(
            app.world_mut()
                .non_send_resource_mut::<ScriptRuntime>()
                .drain_commands()
                .is_empty()
        );

        let keys = [
            KeyCode::ArrowUp,
            KeyCode::ArrowDown,
            KeyCode::ArrowLeft,
            KeyCode::ArrowRight,
            KeyCode::Space,
            KeyCode::Enter,
            KeyCode::Digit0,
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
            KeyCode::Digit5,
            KeyCode::Digit6,
            KeyCode::Digit7,
            KeyCode::Digit8,
            KeyCode::Digit9,
            KeyCode::KeyA,
            KeyCode::KeyB,
            KeyCode::KeyC,
            KeyCode::KeyD,
            KeyCode::KeyE,
            KeyCode::KeyF,
            KeyCode::KeyG,
            KeyCode::KeyH,
            KeyCode::KeyI,
            KeyCode::KeyJ,
            KeyCode::KeyK,
            KeyCode::KeyL,
            KeyCode::KeyM,
            KeyCode::KeyN,
            KeyCode::KeyO,
            KeyCode::KeyP,
            KeyCode::KeyQ,
            KeyCode::KeyR,
            KeyCode::KeyS,
            KeyCode::KeyT,
            KeyCode::KeyU,
            KeyCode::KeyV,
            KeyCode::KeyW,
            KeyCode::KeyX,
            KeyCode::KeyY,
            KeyCode::KeyZ,
        ];
        for key in keys {
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(key);
        }
        app.update();
        let names: HashSet<_> = app
            .world_mut()
            .non_send_resource_mut::<ScriptRuntime>()
            .drain_commands()
            .into_iter()
            .filter_map(|command| match command {
                GameCommand::AddEntity { asset_name, .. } => Some(asset_name),
                _ => None,
            })
            .collect();
        let expected: HashSet<_> = ('0'..='9')
            .chain('A'..='Z')
            .map(|c| c.to_string())
            .chain(["up", "down", "left", "right", "space", "enter"].map(str::to_owned))
            .collect();
        assert_eq!(names, expected);

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        app.update();
        assert!(
            app.world_mut()
                .non_send_resource_mut::<ScriptRuntime>()
                .drain_commands()
                .is_empty()
        );

        let numpad = [
            KeyCode::Numpad0,
            KeyCode::Numpad1,
            KeyCode::Numpad2,
            KeyCode::Numpad3,
            KeyCode::Numpad4,
            KeyCode::Numpad5,
            KeyCode::Numpad6,
            KeyCode::Numpad7,
            KeyCode::Numpad8,
            KeyCode::Numpad9,
            KeyCode::NumpadEnter,
        ];
        let input = &mut app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        input.reset_all();
        for key in numpad {
            input.press(key);
        }
        app.update();
        let names: HashSet<_> = app
            .world_mut()
            .non_send_resource_mut::<ScriptRuntime>()
            .drain_commands()
            .into_iter()
            .filter_map(|command| match command {
                GameCommand::AddEntity { asset_name, .. } => Some(asset_name),
                _ => None,
            })
            .collect();
        let expected: HashSet<_> = ('0'..='9')
            .map(|c| c.to_string())
            .chain(std::iter::once("enter".to_owned()))
            .collect();
        assert_eq!(names, expected);

        let main_names = ["up", "down", "left", "right", "space", "enter"]
            .into_iter()
            .map(str::to_owned)
            .chain(('0'..='9').chain('A'..='Z').map(|c| c.to_string()));
        let numpad_names = ('0'..='9')
            .map(|c| c.to_string())
            .chain(std::iter::once("enter".to_owned()));
        for (key, expected) in keys
            .into_iter()
            .zip(main_names)
            .chain(numpad.into_iter().zip(numpad_names))
        {
            let input = &mut app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.reset_all();
            input.press(key);
            app.update();
            let commands = app
                .world_mut()
                .non_send_resource_mut::<ScriptRuntime>()
                .drain_commands();
            assert!(
                matches!(commands.as_slice(), [GameCommand::AddEntity { asset_name, .. }] if asset_name == &expected),
                "incorrect mapping for {key:?}: {commands:?}"
            );
        }
    }
}

#[cfg(test)]
mod script_asset_tests {
    use super::*;
    use bevy::app::TaskPoolPlugin;
    use bevy::asset::AssetApp;

    #[test]
    fn visible_ground_follows_script_parameter() {
        let runtime = ScriptRuntime::new(
            r#"
                function _init() game.params.ground = -2 end
                function _update()
                    if game.btnp("up") then game.params.ground = 3 end
                    if game.btnp("down") then game.params.ground = nil end
                    if game.btnp("right") then game.params.ground = 0 end
                end
            "#,
            "test.lua",
        )
        .unwrap();
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            script_asset_plugin(Path::new("assets/scripts")),
        ))
        .init_asset::<Gltf>()
        .init_asset::<Mesh>()
        .init_asset::<StandardMaterial>()
        .init_resource::<GameBodies>()
        .init_resource::<BodyAssets>()
        .init_resource::<CameraView>()
        .init_resource::<Physics>()
        .init_resource::<ButtonInput<KeyCode>>()
        .insert_non_send_resource(runtime)
        .add_systems(Startup, (setup, run_script_init).chain())
        .add_systems(
            Update,
            (run_script_update, apply_script_commands, sync_ground_plane).chain(),
        );

        app.update();
        let plane = app
            .world_mut()
            .query_filtered::<Entity, With<GroundPlane>>()
            .single(app.world())
            .unwrap();
        assert_eq!(
            app.world().get::<Transform>(plane).unwrap().translation.y,
            -2.0
        );
        assert_eq!(
            *app.world().get::<Visibility>(plane).unwrap(),
            Visibility::Visible
        );
        assert_eq!(app.world().resource::<Physics>().0.params.ground, Some(-2.0));

        for (key, ground) in [
            (KeyCode::ArrowUp, Some(3.0)),
            (KeyCode::ArrowDown, None),
            (KeyCode::ArrowRight, Some(0.0)),
        ] {
            let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.clear();
            input.press(key);
            app.update();
            assert_eq!(app.world().resource::<Physics>().0.params.ground, ground);
            let visibility = app.world().get::<Visibility>(plane).unwrap();
            if let Some(height) = ground {
                assert_eq!(*visibility, Visibility::Visible);
                assert_eq!(
                    app.world().get::<Transform>(plane).unwrap().translation.y,
                    height
                );
            } else {
                assert_eq!(*visibility, Visibility::Hidden);
            }
        }
    }

    #[test]
    fn script_rotation_supports_optional_axes() {
        let runtime = ScriptRuntime::new(
            r#"
                function _init()
                    entity = game.add_entity("model.glb", 0, 0)
                    entity.set_rotation(90)
                end
                function _update()
                    if game.btnp("up") then entity.set_rotation(90, 30) end
                    if game.btnp("down") then entity.set_rotation(90, nil, 45) end
                    if game.btnp("left") then entity.set_rotation(90, 30, 45) end
                    if game.btnp("right") then entity.set_rotation(90) end
                end
            "#,
            "test.lua",
        )
        .unwrap();
        runtime.initialize().unwrap();
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            script_asset_plugin(Path::new("assets/scripts")),
        ))
        .init_asset::<Gltf>()
        .init_resource::<GameBodies>()
        .init_resource::<BodyAssets>()
        .init_resource::<CameraView>()
        .init_resource::<Physics>()
        .insert_non_send_resource(runtime)
        .add_systems(Update, apply_script_commands);

        app.update();
        let yaw = Quat::from_rotation_y(90_f32.to_radians());
        let pitch = Quat::from_rotation_x(30_f32.to_radians());
        let roll = Quat::from_rotation_z(45_f32.to_radians());
        let rotation = app.world().resource::<GameBodies>().0[0].rotation;
        assert!(rotation.dot(yaw).abs() > 0.99999);

        for (button, expected) in [
            ("up", yaw * pitch),
            ("down", yaw * roll),
            ("left", yaw * pitch * roll),
            ("right", yaw),
        ] {
            app.world_mut()
                .non_send_resource_mut::<ScriptRuntime>()
                .update(&[button], &[button])
                .unwrap();
            app.update();
            let rotation = app.world().resource::<GameBodies>().0[0].rotation;
            assert!(rotation.dot(expected).abs() > 0.99999, "{button}");
        }
    }

    #[test]
    fn script_can_request_a_model_in_a_parent_directory() {
        let runtime = ScriptRuntime::new(
            r#"function _init() game.add_entity("../models/wall.glb", 0, 0) end"#,
            "test.lua",
        )
        .unwrap();
        runtime.initialize().unwrap();

        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            script_asset_plugin(Path::new("assets/scripts")),
        ))
        .init_asset::<Gltf>()
        .init_resource::<GameBodies>()
        .init_resource::<BodyAssets>()
        .init_resource::<CameraView>()
        .init_resource::<Physics>()
        .insert_non_send_resource(runtime)
        .add_systems(Update, apply_script_commands);
        app.update();

        let handle = &app.world().resource::<BodyAssets>().handles[0];
        assert_ne!(*handle, Handle::<Gltf>::default());
        assert_eq!(
            app.world()
                .resource::<AssetServer>()
                .get_path(handle.id())
                .unwrap()
                .path(),
            Path::new("../models/wall.glb")
        );
    }

    #[test]
    fn script_scale_changes_work_before_and_after_body_creation() {
        let runtime = ScriptRuntime::new(
            r#"
                function _init()
                    entity = game.add_entity("model.glb", 1, 2)
                    entity.set_scale(1.5)
                end
                function _update()
                    if game.btnp("up") then entity.set_scale(3) end
                    if game.btnp("down") then entity.set_scale(0.75) end
                    if game.btnp("right") then entity.set_scale(1e30) end
                end
            "#,
            "test.lua",
        )
        .unwrap();
        runtime.initialize().unwrap();
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            script_asset_plugin(Path::new("assets/scripts")),
        ))
        .init_asset::<Gltf>()
        .init_resource::<GameBodies>()
        .init_resource::<BodyAssets>()
        .init_resource::<CameraView>()
        .init_resource::<Physics>()
        .insert_non_send_resource(runtime)
        .add_systems(Update, (apply_script_commands, sync_logic_frames).chain());
        app.update();
        assert_eq!(app.world().resource::<GameBodies>().0[0].scale, 1.5);

        let mesh = Mesh::from(Cuboid::default());
        let part = SkinPart {
            mesh: Handle::default(),
            positions: extract_positions(&mesh)
                .unwrap()
                .into_iter()
                .map(|p| p * 1.5)
                .collect(),
            normals: extract_normals(&mesh).unwrap(),
            indices: extract_indices(&mesh).unwrap(),
        };
        let shape = prepare_soft_body_shape(std::slice::from_ref(&part)).unwrap();
        let body = spawn_soft_body_from_shape(
            &mut app.world_mut().resource_mut::<Physics>(),
            &shape,
            vec![part],
            Vec3::new(1.0, 0.0, 2.0),
            Quat::IDENTITY,
        )
        .unwrap();
        let handle = body.handle;
        app.world_mut().spawn((LogicFrame { handle: 0 }, body));

        app.world_mut()
            .non_send_resource_mut::<ScriptRuntime>()
            .update(&["up"], &["up"])
            .unwrap();
        app.update();
        let physics = app.world().resource::<Physics>();
        assert_eq!(physics.0.body_count(), 1);
        assert!((physics.0.shape(handle).unwrap().h - shape.0.h * 2.0).abs() < 1e-6);

        app.world_mut()
            .non_send_resource_mut::<ScriptRuntime>()
            .update(&["down"], &["down"])
            .unwrap();
        app.update();
        let physics = app.world().resource::<Physics>();
        assert_eq!(physics.0.body_count(), 1);
        assert!((physics.0.shape(handle).unwrap().h - shape.0.h * 0.5).abs() < 1e-6);

        app.world_mut()
            .non_send_resource_mut::<ScriptRuntime>()
            .update(&["right"], &["right"])
            .unwrap();
        app.update();
        assert_eq!(app.world().resource::<GameBodies>().0[0].scale, 0.75);
        assert!(
            (app.world().resource::<Physics>().0.shape(handle).unwrap().h - shape.0.h * 0.5).abs()
                < 1e-6
        );
    }
}

#[cfg(test)]
mod camera_tests {
    use super::*;

    fn camera_app() -> (App, Entity, Entity) {
        let mut app = App::new();
        app.init_resource::<CameraView>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .add_systems(Update, (update_camera_view, orbit_camera).chain());
        let orbit = OrbitCamera {
            target: Vec3::new(5.0, 0.0, 5.0),
            distance: 10.0,
            yaw: 0.0,
            pitch: 0.0,
        };
        let camera = app
            .world_mut()
            .spawn((
                Camera3d::default(),
                Projection::default(),
                orbit.transform(),
                orbit,
            ))
            .id();
        let secondary = app
            .world_mut()
            .spawn((
                Camera3d::default(),
                Projection::default(),
                Transform::IDENTITY,
            ))
            .id();
        (app, camera, secondary)
    }

    #[test]
    fn dragging_orbits_only_the_main_camera_and_stops_on_release() {
        let (mut app, camera, secondary) = camera_app();
        let initial = *app.world().get::<Transform>(camera).unwrap();
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::new(80.0, 100.0);
        app.update();
        assert_eq!(*app.world().get::<Transform>(camera).unwrap(), initial);

        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        let transform = *app.world().get::<Transform>(camera).unwrap();
        let orbit = app.world().get::<OrbitCamera>(camera).unwrap();
        assert_ne!(transform.translation, initial.translation);
        assert!((transform.translation.distance(orbit.target) - orbit.distance).abs() < 1e-5);
        assert!(
            transform
                .forward()
                .dot((orbit.target - transform.translation).normalize())
                > 0.99999
        );
        assert_eq!(
            *app.world().get::<Transform>(secondary).unwrap(),
            Transform::IDENTITY
        );

        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
        app.update();
        assert_eq!(*app.world().get::<Transform>(camera).unwrap(), transform);
    }

    #[test]
    fn pitch_limits_remain_finite_at_both_poles() {
        let (mut app, camera, _) = camera_app();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        for (delta_y, expected_pitch) in [(100_000.0, std::f32::consts::PI), (-100_000.0, 0.0)] {
            app.world_mut()
                .resource_mut::<AccumulatedMouseMotion>()
                .delta = Vec2::new(100.0, delta_y);
            app.update();
            let orbit = app.world().get::<OrbitCamera>(camera).unwrap();
            let transform = app.world().get::<Transform>(camera).unwrap();
            assert_eq!(orbit.pitch, expected_pitch);
            assert!(transform.translation.is_finite());
            assert!(transform.rotation.is_finite());
            assert!(
                transform
                    .forward()
                    .dot((orbit.target - transform.translation).normalize())
                    > 0.99999
            );
        }
    }

    #[test]
    fn script_view_reframes_and_resets_the_orbit_without_moving_secondary_cameras() {
        let (mut app, camera, secondary) = camera_app();
        app.world_mut()
            .get_mut::<OrbitCamera>(camera)
            .unwrap()
            .drag(Vec2::splat(100.0));
        app.world_mut().resource_mut::<CameraView>().0 = Some((2.0, 3.0, 8.0, 6.0));
        app.update();
        let orbit = app.world().get::<OrbitCamera>(camera).unwrap();
        let transform = app.world().get::<Transform>(camera).unwrap();
        assert_eq!(orbit.target, Vec3::new(6.0, 0.0, 6.0));
        assert_eq!(orbit.yaw, 0.0);
        assert_eq!(orbit.pitch, 0.0);
        assert_eq!(
            transform.translation,
            orbit.target + Vec3::Y * orbit.distance
        );
        assert_eq!(
            *app.world().get::<Transform>(secondary).unwrap(),
            Transform::IDENTITY
        );
    }
}
