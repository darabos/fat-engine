use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use mlua::{Function, Lua, Table, Value};

use crate::physics::solver::SolverParams;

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
                    let scale = scale.unwrap_or(1.0);
                    if !(scale.is_finite() && scale > 0.0) {
                        return Err(mlua::Error::RuntimeError(format!(
                            "add_entity scale must be a positive number, got {scale}"
                        )));
                    }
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
                            scale: scale as f32,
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

        let input_bridge = Rc::clone(&bridge);
        game.set(
            "btnp",
            lua.create_function(move |_, button: String| {
                if !matches!(button.as_str(), "up" | "down" | "left" | "right") {
                    return Err(mlua::Error::RuntimeError(format!(
                        "unknown button {button:?}"
                    )));
                }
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

    pub fn update(&mut self, just_pressed: &[&str]) -> mlua::Result<()> {
        self.bridge.borrow_mut().just_pressed = just_pressed
            .iter()
            .map(|button| (*button).to_owned())
            .collect();
        self.call_hook("_update")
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
        lua.create_function(move |_, degrees: f64| {
            rotation_bridge
                .borrow_mut()
                .commands
                .push(GameCommand::SetRotation {
                    handle,
                    degrees: degrees as f32,
                });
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

        runtime.update(&["right"]).expect("_update runs");
        let commands = runtime.drain_commands();
        assert!(commands.iter().any(|command| matches!(
            command,
            GameCommand::SetRotation {
                handle,
                degrees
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
