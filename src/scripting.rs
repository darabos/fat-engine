use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use mlua::{Function, Lua, Table};

#[derive(Debug)]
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
    pub fn new(source: &str) -> mlua::Result<Self> {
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

        lua.globals().set("game", game)?;
        lua.load(source)
            .set_name("assets/scripts/logic.lua")
            .exec()?;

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
        let mut runtime = ScriptRuntime::new(source).expect("the sample Lua script parses");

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
        let runtime = ScriptRuntime::new(source).expect("test Lua parses");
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
        let runtime = ScriptRuntime::new(source).expect("test Lua parses");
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
        let runtime = ScriptRuntime::new(source).expect("test Lua parses");
        assert!(runtime.initialize().is_err());
    }
}
