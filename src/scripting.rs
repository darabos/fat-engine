use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use bevy::input::keyboard::KeyCode;
use mlua::{Function, Lua, Table, Value};

use crate::physics::solver::SolverParams;

pub const SCRIPT_BUTTONS: &[(&str, KeyCode)] = &[
    ("up", KeyCode::ArrowUp),
    ("down", KeyCode::ArrowDown),
    ("left", KeyCode::ArrowLeft),
    ("right", KeyCode::ArrowRight),
    ("space", KeyCode::Space),
    ("enter", KeyCode::Enter),
    ("enter", KeyCode::NumpadEnter),
    ("0", KeyCode::Digit0),
    ("1", KeyCode::Digit1),
    ("2", KeyCode::Digit2),
    ("3", KeyCode::Digit3),
    ("4", KeyCode::Digit4),
    ("5", KeyCode::Digit5),
    ("6", KeyCode::Digit6),
    ("7", KeyCode::Digit7),
    ("8", KeyCode::Digit8),
    ("9", KeyCode::Digit9),
    ("0", KeyCode::Numpad0),
    ("1", KeyCode::Numpad1),
    ("2", KeyCode::Numpad2),
    ("3", KeyCode::Numpad3),
    ("4", KeyCode::Numpad4),
    ("5", KeyCode::Numpad5),
    ("6", KeyCode::Numpad6),
    ("7", KeyCode::Numpad7),
    ("8", KeyCode::Numpad8),
    ("9", KeyCode::Numpad9),
    ("A", KeyCode::KeyA),
    ("B", KeyCode::KeyB),
    ("C", KeyCode::KeyC),
    ("D", KeyCode::KeyD),
    ("E", KeyCode::KeyE),
    ("F", KeyCode::KeyF),
    ("G", KeyCode::KeyG),
    ("H", KeyCode::KeyH),
    ("I", KeyCode::KeyI),
    ("J", KeyCode::KeyJ),
    ("K", KeyCode::KeyK),
    ("L", KeyCode::KeyL),
    ("M", KeyCode::KeyM),
    ("N", KeyCode::KeyN),
    ("O", KeyCode::KeyO),
    ("P", KeyCode::KeyP),
    ("Q", KeyCode::KeyQ),
    ("R", KeyCode::KeyR),
    ("S", KeyCode::KeyS),
    ("T", KeyCode::KeyT),
    ("U", KeyCode::KeyU),
    ("V", KeyCode::KeyV),
    ("W", KeyCode::KeyW),
    ("X", KeyCode::KeyX),
    ("Y", KeyCode::KeyY),
    ("Z", KeyCode::KeyZ),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolverParam {
    Substeps(u32),
    Gravity([f32; 3]),
    Ground(Option<f32>),
    CellStiffness(f32),
    VolumeStiffness(f32),
    AnchorFrequency(f32),
    AnchorDamping(f32),
    DeformationDamping(f32),
    ContactStiffness(f32),
    GroundFriction(f32),
    SeparationSpeed(f32),
    MaxDeformation(f32),
    SleepSpeed(f32),
    SleepTime(f32),
    WakeDepth(f32),
    WakeSpeed(f32),
}

impl SolverParam {
    pub fn apply(self, params: &mut SolverParams) {
        match self {
            Self::Substeps(value) => params.substeps = value,
            Self::Gravity([x, y, z]) => params.gravity = (x, y, z).into(),
            Self::Ground(value) => params.ground = value,
            Self::CellStiffness(value) => params.cell_stiffness = value,
            Self::VolumeStiffness(value) => params.volume_stiffness = value,
            Self::AnchorFrequency(value) => params.anchor_frequency = value,
            Self::AnchorDamping(value) => params.anchor_damping = value,
            Self::DeformationDamping(value) => params.deformation_damping = value,
            Self::ContactStiffness(value) => params.contact_stiffness = value,
            Self::GroundFriction(value) => params.ground_friction = value,
            Self::SeparationSpeed(value) => params.separation_speed = value,
            Self::MaxDeformation(value) => params.max_deformation = value,
            Self::SleepSpeed(value) => params.sleep_speed = value,
            Self::SleepTime(value) => params.sleep_time = value,
            Self::WakeDepth(value) => params.wake_depth = value,
            Self::WakeSpeed(value) => params.wake_speed = value,
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum GameCommand {
    AddEntity {
        handle: u64,
        asset_name: String,
        x: f32,
        y: f32,
        scale: f32,
    },
    MoveTo {
        handle: u64,
        x: f32,
        y: f32,
    },
    SetRotation {
        handle: u64,
        degrees: f32,
        x_degrees: f32,
        z_degrees: f32,
    },
    SetScale {
        handle: u64,
        scale: f32,
    },
    RemoveEntity {
        handle: u64,
    },
    SetCameraView {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    },
    SetSolverParam(SolverParam),
}

#[derive(Default)]
struct GameBridge {
    next_handle: u64,
    commands: Vec<GameCommand>,
    pressed: HashSet<String>,
    just_pressed: HashSet<String>,
}

pub struct ScriptRuntime {
    lua: Lua,
    bridge: Rc<RefCell<GameBridge>>,
}

impl ScriptRuntime {
    pub fn new(source: &str, name: &str) -> mlua::Result<Self> {
        let lua = Lua::new();
        let bridge = Rc::new(RefCell::new(GameBridge::default()));
        let game = lua.create_table()?;

        let add_bridge = Rc::clone(&bridge);
        game.set(
            "add_entity",
            lua.create_function(
                move |lua, (asset_name, x, y, scale): (String, f64, f64, Option<f64>)| {
                    let scale = validate_scale(scale.unwrap_or(1.0), "add_entity")?;
                    let handle = {
                        let mut bridge = add_bridge.borrow_mut();
                        let handle = bridge.next_handle;
                        bridge.next_handle =
                            bridge.next_handle.checked_add(1).ok_or_else(|| {
                                mlua::Error::RuntimeError("entity handle space exhausted".into())
                            })?;
                        bridge.commands.push(GameCommand::AddEntity {
                            handle,
                            asset_name,
                            x: x as f32,
                            y: y as f32,
                            scale,
                        });
                        handle
                    };
                    make_entity_handle(lua, Rc::clone(&add_bridge), handle)
                },
            )?,
        )?;

        let camera_bridge = Rc::clone(&bridge);
        game.set(
            "set_camera_view",
            lua.create_function(move |_, (x, y, width, height): (f64, f64, f64, f64)| {
                if width <= 0.0 || height <= 0.0 {
                    return Err(mlua::Error::RuntimeError(
                        "camera view width and height must be positive".into(),
                    ));
                }
                camera_bridge
                    .borrow_mut()
                    .commands
                    .push(GameCommand::SetCameraView {
                        x: x as f32,
                        y: y as f32,
                        width: width as f32,
                        height: height as f32,
                    });
                Ok(())
            })?,
        )?;

        let held_bridge = Rc::clone(&bridge);
        game.set(
            "btn",
            lua.create_function(move |_, button: String| {
                Self::validate_button(&button)?;
                Ok(held_bridge.borrow().pressed.contains(&button))
            })?,
        )?;

        let input_bridge = Rc::clone(&bridge);
        game.set(
            "btnp",
            lua.create_function(move |_, button: String| {
                Self::validate_button(&button)?;
                Ok(input_bridge.borrow().just_pressed.contains(&button))
            })?,
        )?;

        game.set(
            "params",
            make_solver_params_table(&lua, Rc::clone(&bridge))?,
        )?;

        lua.globals().set("game", game)?;
        lua.load(source).set_name(name).exec()?;

        Ok(Self { lua, bridge })
    }

    pub fn initialize(&self) -> mlua::Result<()> {
        self.call_hook("_init")
    }

    pub fn update(&mut self, pressed: &[&str], just_pressed: &[&str]) -> mlua::Result<()> {
        let mut bridge = self.bridge.borrow_mut();
        bridge.pressed = pressed.iter().map(|button| (*button).to_owned()).collect();
        bridge.just_pressed = just_pressed.iter().map(|button| (*button).to_owned()).collect();
        drop(bridge);
        self.call_hook("_update")
    }

    fn validate_button(button: &str) -> mlua::Result<()> {
        if SCRIPT_BUTTONS.iter().any(|(name, _)| *name == button) {
            Ok(())
        } else {
            Err(mlua::Error::RuntimeError(format!(
                "unknown button {button:?}"
            )))
        }
    }

    pub fn drain_commands(&mut self) -> Vec<GameCommand> {
        std::mem::take(&mut self.bridge.borrow_mut().commands)
    }

    fn call_hook(&self, name: &str) -> mlua::Result<()> {
        let globals = self.lua.globals();
        if let Some(function) = globals.get::<Option<Function>>(name)? {
            function.call(())
        } else {
            Ok(())
        }
    }
}

fn make_solver_params_table(lua: &Lua, bridge: Rc<RefCell<GameBridge>>) -> mlua::Result<Table> {
    let params = lua.create_table()?;
    let values = lua.create_table()?;
    let metatable = lua.create_table()?;

    let read_values = values.clone();
    metatable.set(
        "__index",
        lua.create_function(move |_, (_, key): (Table, String)| read_values.get::<Value>(key))?,
    )?;

    let write_values = values.clone();
    metatable.set(
        "__newindex",
        lua.create_function(move |_, (_, key, value): (Table, String, Value)| {
            let param = parse_solver_param(&key, value.clone())?;
            write_values.raw_set(key, value)?;
            bridge
                .borrow_mut()
                .commands
                .push(GameCommand::SetSolverParam(param));
            Ok(())
        })?,
    )?;
    params.set_metatable(Some(metatable))?;
    Ok(params)
}

fn parse_solver_param(name: &str, value: Value) -> mlua::Result<SolverParam> {
    match name {
        "cell_stiffness" => number_from_value(value, name).map(SolverParam::CellStiffness),
        "volume_stiffness" => number_from_value(value, name).map(SolverParam::VolumeStiffness),
        "anchor_frequency" => number_from_value(value, name).map(SolverParam::AnchorFrequency),
        "anchor_damping" => number_from_value(value, name).map(SolverParam::AnchorDamping),
        "deformation_damping" => {
            number_from_value(value, name).map(SolverParam::DeformationDamping)
        }
        "contact_stiffness" => number_from_value(value, name).map(SolverParam::ContactStiffness),
        "ground_friction" => number_from_value(value, name).map(SolverParam::GroundFriction),
        "separation_speed" => number_from_value(value, name).map(SolverParam::SeparationSpeed),
        "max_deformation" => number_from_value(value, name).map(SolverParam::MaxDeformation),
        "sleep_speed" => number_from_value(value, name).map(SolverParam::SleepSpeed),
        "sleep_time" => number_from_value(value, name).map(SolverParam::SleepTime),
        "wake_depth" => number_from_value(value, name).map(SolverParam::WakeDepth),
        "wake_speed" => number_from_value(value, name).map(SolverParam::WakeSpeed),
        "substeps" => {
            let value = lua_number_f64(value).ok_or_else(|| {
                mlua::Error::RuntimeError(
                    "solver parameter \"substeps\" must be a positive integer".into(),
                )
            })?;
            if value < 1.0 || value > u32::MAX as f64 || value.fract() != 0.0 {
                return Err(mlua::Error::RuntimeError(
                    "solver parameter \"substeps\" must be a positive integer".into(),
                ));
            }
            Ok(SolverParam::Substeps(value as u32))
        }
        "gravity" => {
            let Value::Table(table) = value else {
                return Err(mlua::Error::RuntimeError(
                    "solver parameter \"gravity\" must be an array or a table with x, y, and z"
                        .into(),
                ));
            };
            let component = |index, component_name| {
                let indexed = table.raw_get::<Value>(index)?;
                let value = if indexed == Value::Nil {
                    table.get::<Value>(component_name)?
                } else {
                    indexed
                };
                lua_number(value).ok_or_else(|| {
                    mlua::Error::RuntimeError(format!(
                        "solver parameter \"gravity\" component {component_name} must be a finite number"
                    ))
                })
            };
            Ok(SolverParam::Gravity([
                component(1, "x")?,
                component(2, "y")?,
                component(3, "z")?,
            ]))
        }
        "ground" => match value {
            Value::Nil => Ok(SolverParam::Ground(None)),
            value => Ok(SolverParam::Ground(Some(number_from_value(
                value, "ground",
            )?))),
        },
        _ => Err(mlua::Error::RuntimeError(format!(
            "unknown solver parameter {name:?}"
        ))),
    }
}

fn lua_number(value: Value) -> Option<f32> {
    let value = lua_number_f64(value)? as f32;
    value.is_finite().then_some(value)
}

fn lua_number_f64(value: Value) -> Option<f64> {
    let value = match value {
        Value::Integer(value) => value as f64,
        Value::Number(value) => value,
        _ => return None,
    };
    value.is_finite().then_some(value)
}

fn number_from_value(value: Value, name: &str) -> mlua::Result<f32> {
    lua_number(value).ok_or_else(|| {
        mlua::Error::RuntimeError(format!("solver parameter {name:?} must be a finite number"))
    })
}

fn validate_scale(scale: f64, method: &str) -> mlua::Result<f32> {
    let narrowed = scale as f32;
    if !scale.is_finite() || !narrowed.is_finite() || narrowed <= 0.0 {
        return Err(mlua::Error::RuntimeError(format!(
            "{method} scale must be a positive finite number representable as f32, got {scale}"
        )));
    }
    Ok(narrowed)
}

fn make_entity_handle(
    lua: &Lua,
    bridge: Rc<RefCell<GameBridge>>,
    handle: u64,
) -> mlua::Result<Table> {
    let entity = lua.create_table()?;

    let move_bridge = Rc::clone(&bridge);
    entity.set(
        "move_to",
        lua.create_function(move |_, (x, y): (f64, f64)| {
            move_bridge.borrow_mut().commands.push(GameCommand::MoveTo {
                handle,
                x: x as f32,
                y: y as f32,
            });
            Ok(())
        })?,
    )?;

    let rotation_bridge = Rc::clone(&bridge);
    entity.set(
        "set_rotation",
        lua.create_function(
            move |_, (degrees, x_degrees, z_degrees): (f64, Option<f64>, Option<f64>)| {
                rotation_bridge
                    .borrow_mut()
                    .commands
                    .push(GameCommand::SetRotation {
                        handle,
                        degrees: degrees as f32,
                        x_degrees: x_degrees.unwrap_or(0.0) as f32,
                        z_degrees: z_degrees.unwrap_or(0.0) as f32,
                    });
                Ok(())
            },
        )?,
    )?;

    let scale_bridge = Rc::clone(&bridge);
    entity.set(
        "set_scale",
        lua.create_function(move |_, scale: f64| {
            let scale = validate_scale(scale, "set_scale")?;
            scale_bridge
                .borrow_mut()
                .commands
                .push(GameCommand::SetScale { handle, scale });
            Ok(())
        })?,
    )?;

    entity.set(
        "remove",
        lua.create_function(move |_, ()| {
            bridge
                .borrow_mut()
                .commands
                .push(GameCommand::RemoveEntity { handle });
            Ok(())
        })?,
    )?;

    Ok(entity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn btnp_rejects_unknown_button_names() {
        let runtime =
            ScriptRuntime::new(r#"function _init() game.btnp("a") end"#, "test.lua").unwrap();
        let error = runtime.initialize().unwrap_err().to_string();
        assert!(error.contains("unknown button \"a\""), "{error}");
    }

    #[test]
    fn btn_rejects_unknown_button_names() {
        let runtime =
            ScriptRuntime::new(r#"function _init() game.btn("a") end"#, "test.lua").unwrap();
        let error = runtime.initialize().unwrap_err().to_string();
        assert!(error.contains("unknown button \"a\""), "{error}");
    }

    fn sokoban_runtime() -> (ScriptRuntime, Vec<GameCommand>) {
        let source = include_str!("../assets/scripts/sokoban.lua");
        let mut runtime = ScriptRuntime::new(source, "sokoban.lua").expect("Sokoban parses");
        runtime.initialize().expect("Sokoban initializes");
        let commands = runtime.drain_commands();
        (runtime, commands)
    }

    #[test]
    fn sokoban_spawns_the_map_and_blocks_invalid_pushes() {
        let (mut runtime, commands) = sokoban_runtime();
        let mut boxes = HashMap::new();
        let mut targets = HashSet::new();
        let mut player = None;
        let mut walls = 0;
        assert!(commands.contains(&GameCommand::SetCameraView {
            x: -0.5,
            y: -0.5,
            width: 8.0,
            height: 9.0,
        }));
        for command in commands {
            if let GameCommand::AddEntity {
                handle,
                asset_name,
                x,
                y,
                ..
            } = command
            {
                match asset_name.as_str() {
                    "../models/pumpkin.glb" => {
                        boxes.insert(handle, (x as i32, y as i32));
                    }
                    "../models/beholder.glb" => {
                        targets.insert((x as i32, y as i32));
                    }
                    "../models/frog.glb" => player = Some((handle, x, y)),
                    "../models/wall.glb" => walls += 1,
                    _ => {}
                }
            }
        }
        assert_eq!(walls, 35);
        assert_eq!(boxes.len(), 7);
        assert_eq!(targets.len(), 7);
        assert!(boxes.values().any(|position| *position == (3, 6)));
        assert!(targets.contains(&(3, 6)));
        let (player, x, y) = player.expect("player was spawned");
        assert_eq!((x, y), (2.0, 2.0));
        let first_box = *boxes
            .iter()
            .find(|(_, position)| **position == (3, 2))
            .unwrap()
            .0;

        runtime.update(&["up"], &["up"]).unwrap();
        assert!(runtime.drain_commands().contains(&GameCommand::MoveTo {
            handle: player,
            x: 2.0,
            y: 2.0,
        }));
        runtime.update(&["right"], &["right"]).unwrap();
        assert!(runtime.drain_commands().contains(&GameCommand::MoveTo {
            handle: first_box,
            x: 3.1,
            y: 2.0,
        }));
        runtime.update(&[], &[]).unwrap();
        assert!(runtime.drain_commands().contains(&GameCommand::MoveTo {
            handle: first_box,
            x: 3.19,
            y: 2.0,
        }));

        let mut previous_position = (0.0, 0.0);
        let mut previous_box_x = 0.0;
        for direction in ["up", "right"] {
            runtime.update(&[direction], &[direction]).unwrap();
            for command in runtime.drain_commands() {
                if let GameCommand::MoveTo { handle, x, y } = command {
                    if handle == player {
                        previous_position = (x, y);
                    }
                    if handle == first_box {
                        previous_box_x = x;
                    }
                }
            }
        }
        runtime.update(&["down"], &["down"]).unwrap();
        let commands = runtime.drain_commands();
        assert!(
            commands.iter().any(|command| matches!(
                command,
                GameCommand::MoveTo { handle, x, y }
                    if *handle == first_box
                        && (*x - (previous_box_x * 0.9 + 4.0 * 0.1)).abs() < 0.00001
                        && *y == 2.0
            )),
            "a box cannot be pushed into another box"
        );
        assert!(
            commands.iter().any(|command| matches!(
                command,
                GameCommand::MoveTo { handle, x, y }
                    if *handle == player
                        && (*x - (previous_position.0 * 0.9 + 4.0 * 0.1)).abs() < 0.00001
                        && (*y - (previous_position.1 * 0.9 + 1.0 * 0.1)).abs() < 0.00001
            )),
            "the player stays behind the blocked box"
        );

        let (mut runtime, _) = sokoban_runtime();
        let mut previous_box_x = 0.0;
        for _ in 0..2 {
            runtime.update(&["right"], &["right"]).unwrap();
            for command in runtime.drain_commands() {
                if let GameCommand::MoveTo { handle, x, .. } = command {
                    if handle == first_box {
                        previous_box_x = x;
                    }
                }
            }
        }
        runtime.update(&["right"], &["right"]).unwrap();
        assert!(
            runtime.drain_commands().iter().any(|command| matches!(
                command,
                GameCommand::MoveTo { handle, x, y }
                    if *handle == first_box
                        && (*x - (previous_box_x * 0.9 + 5.0 * 0.1)).abs() < 0.00001
                        && *y == 2.0
            )),
            "a box cannot be pushed into a wall"
        );
    }

    #[test]
    fn sokoban_map_can_be_solved_by_pushing_boxes_onto_targets() {
        let (mut runtime, commands) = sokoban_runtime();
        let mut boxes = HashMap::new();
        let mut targets = HashSet::new();
        for command in commands {
            if let GameCommand::AddEntity {
                handle,
                asset_name,
                x,
                y,
                ..
            } = command
            {
                match asset_name.as_str() {
                    "../models/pumpkin.glb" => {
                        boxes.insert(handle, (x as i32, y as i32));
                    }
                    "../models/beholder.glb" => {
                        targets.insert((x as i32, y as i32));
                    }
                    _ => {}
                }
            }
        }
        for step in "rurrddddldruuuulllrdrdrddlldlluudr".chars() {
            let direction = match step {
                'u' => "up",
                'd' => "down",
                'l' => "left",
                'r' => "right",
                _ => unreachable!(),
            };
            runtime.update(&[direction], &[direction]).unwrap();
            runtime.drain_commands();
        }
        for _ in 0..180 {
            runtime.update(&[], &[]).unwrap();
            for command in runtime.drain_commands() {
                if let GameCommand::MoveTo { handle, x, y } = command {
                    if let Some(position) = boxes.get_mut(&handle) {
                        *position = (x.round() as i32, y.round() as i32);
                    }
                }
            }
        }
        assert_eq!(boxes.len(), targets.len());
        assert_eq!(boxes.into_values().collect::<HashSet<_>>(), targets);
    }

    #[test]
    fn logic_lua_initializes_entities_and_uses_pressed_buttons() {
        let source = include_str!("../assets/scripts/logic.lua");
        let mut runtime =
            ScriptRuntime::new(source, "test.lua").expect("the sample Lua script parses");

        runtime.initialize().expect("_init runs");
        let init_commands = runtime.drain_commands();
        let spawned = init_commands
            .iter()
            .filter(|command| matches!(command, GameCommand::AddEntity { .. }))
            .count();
        assert!(spawned >= 2);
        let player_handle = init_commands
            .iter()
            .filter_map(|command| match command {
                GameCommand::AddEntity { handle, .. } => Some(*handle),
                _ => None,
            })
            .last()
            .expect("_init creates a player entity");
        assert!(init_commands.iter().any(|command| matches!(
            command,
            GameCommand::SetCameraView {
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 10.0
            }
        )));

        runtime.update(&["right"], &["right"]).expect("_update runs");
        let commands = runtime.drain_commands();
        assert!(commands.iter().any(|command| matches!(
            command,
            GameCommand::SetRotation {
                handle,
                degrees,
                ..
            }
            if *handle == player_handle && (*degrees - 9.0).abs() < 0.001
        )));
        assert!(commands.iter().any(|command| matches!(
            command,
            GameCommand::MoveTo {
                handle,
                x,
                y: 1.0
            } if *handle == player_handle && (*x - 1.1).abs() < 0.001
        )));
    }

    #[test]
    fn entity_handles_can_be_removed() {
        let source = r#"
            function _init()
                local entity = game.add_entity("test", 1, 2)
                entity.remove()
            end
        "#;
        let runtime = ScriptRuntime::new(source, "test.lua").expect("test Lua parses");
        runtime.initialize().expect("_init runs");

        assert!(matches!(
            runtime.bridge.borrow().commands.as_slice(),
            [
                GameCommand::AddEntity { handle: 0, .. },
                GameCommand::RemoveEntity { handle: 0 }
            ]
        ));
    }

    #[test]
    fn add_entity_takes_an_optional_scale() {
        let source = r#"
            function _init()
                game.add_entity("a", 1, 2)
                game.add_entity("b", 1, 2, 2.5)
            end
        "#;
        let runtime = ScriptRuntime::new(source, "test.lua").expect("test Lua parses");
        runtime.initialize().expect("_init runs");
        let bridge = runtime.bridge.borrow();
        let scales: Vec<f32> = bridge
            .commands
            .iter()
            .filter_map(|c| match c {
                GameCommand::AddEntity { scale, .. } => Some(*scale),
                _ => None,
            })
            .collect();
        assert_eq!(scales, [1.0, 2.5]);
    }

    #[test]
    fn entity_handle_sets_an_absolute_scale() {
        let runtime = ScriptRuntime::new(
            r#"
                function _init()
                    local entity = game.add_entity("model.glb", 1, 2, 1.5)
                    entity.set_scale(2.5)
                end
            "#,
            "test.lua",
        )
        .unwrap();
        runtime.initialize().unwrap();
        assert!(matches!(
            runtime.bridge.borrow().commands.as_slice(),
            [
                GameCommand::AddEntity { scale: 1.5, .. },
                GameCommand::SetScale {
                    handle: 0,
                    scale: 2.5
                }
            ]
        ));
    }

    #[test]
    fn entity_handle_rejects_invalid_scales() {
        for value in ["0", "-1", "math.huge", "0/0", "1e100", "1e-100"] {
            let source = format!(
                "function _init() local entity = game.add_entity('model.glb', 0, 0) entity.set_scale({value}) end"
            );
            let runtime = ScriptRuntime::new(&source, "test.lua").unwrap();
            assert!(runtime.initialize().is_err(), "accepted scale {value}");
            assert_eq!(runtime.bridge.borrow().commands.len(), 1);
        }
    }

    #[test]
    fn add_entity_rejects_a_non_positive_scale() {
        let source = r#"
            function _init()
                game.add_entity("a", 1, 2, 0)
            end
        "#;
        let runtime = ScriptRuntime::new(source, "test.lua").expect("test Lua parses");
        assert!(runtime.initialize().is_err());
    }

    #[test]
    fn lua_can_set_solver_parameters() {
        let source = r#"
            function _init()
                game.params.cell_stiffness = 0.25
                game.params.substeps = 8
                game.params.gravity = { 1, -2, 3 }
                game.params.ground = nil
            end
        "#;
        let mut runtime = ScriptRuntime::new(source, "test.lua").expect("test Lua parses");
        runtime.initialize().expect("_init runs");

        assert_eq!(
            runtime.drain_commands(),
            [
                GameCommand::SetSolverParam(SolverParam::CellStiffness(0.25)),
                GameCommand::SetSolverParam(SolverParam::Substeps(8)),
                GameCommand::SetSolverParam(SolverParam::Gravity([1.0, -2.0, 3.0])),
                GameCommand::SetSolverParam(SolverParam::Ground(None)),
            ]
        );
    }

    #[test]
    fn lua_rejects_invalid_solver_parameters() {
        let runtime = ScriptRuntime::new(
            r#"
                function _init()
                    game.params.substeps = 2.5
                end
            "#,
            "test.lua",
        )
        .expect("test Lua parses");

        assert!(runtime.initialize().is_err());
    }
}
