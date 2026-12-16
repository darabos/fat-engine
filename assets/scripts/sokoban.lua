MAP = [[
  XXXXX
XXX   X
X.SO  X
XXX O.X
X.XXO X
X X . XX
XO 0OO.X
X   .  X
XXXXXXXX
]]

local tiles = {}
local boxes = {}
local player = { rot = 0, rrot = 0 }

function _init()
    game.params.cell_stiffness = 0.1
    game.params.deformation_damping = 20
    game.params.anchor_frequency = 2
    game.params.anchor_damping = 0.5

    local box_model = "../models/pumpkin.glb"
    local player_model = "../models/frog.glb"
    local wall_model = "../models/wall.glb"
    local target_model = "../models/bracket.glb"
    local width, height = 0, 0

    for line in MAP:gmatch("[^\n]+") do
        local y = height
        tiles[y] = {}
        width = math.max(width, #line)
        height = height + 1
        for i = 1, #line do
            local x = i - 1
            local tile = line:sub(i, i)
            tiles[y][x] = tile
            if tile == "X" then
                game.add_entity(wall_model, x, y, 1.3)
            end
            if tile == "." or tile == "0" then
                game.add_entity(target_model, x, y, 1.3)
            end
            if tile == "O" or tile == "0" then
                table.insert(boxes, {
                    x = x,
                    y = y,
                    rx = x,
                    ry = y,
                    entity = game.add_entity(box_model, x, y, 1.5),
                })
            end
            if tile == "S" then
                player.x, player.y = x, y
                player.rx, player.ry = x, y
                player.entity = game.add_entity(player_model, x, y, 1.5)
            end
        end
    end
    game.set_camera_view(-0.5, -0.5, width, height)
end

local function is_open(x, y)
    return tiles[y] and tiles[y][x] and tiles[y][x] ~= "X"
end

local function box_at(x, y)
    for _, box in ipairs(boxes) do
        if box.x == x and box.y == y then
            return box
        end
    end
end

local function move_player(dx, dy, rotation)
    player.rot = rotation
    local x, y = player.x + dx, player.y + dy
    if not is_open(x, y) then
        return
    end
    local box = box_at(x, y)
    if box then
        local box_x, box_y = x + dx, y + dy
        if not is_open(box_x, box_y) or box_at(box_x, box_y) then
            return
        end
        box.x, box.y = box_x, box_y
    end
    player.x, player.y = x, y
end

function _update()
    if game.btnp("up") then
        move_player(0, -1, 180)
    end
    if game.btnp("down") then
        move_player(0, 1, 0)
    end
    if game.btnp("left") then
        move_player(-1, 0, 270)
    end
    if game.btnp("right") then
        move_player(1, 0, 90)
    end
    for _, box in ipairs(boxes) do
        box.rx = 0.9 * box.rx + 0.1 * box.x
        box.ry = 0.9 * box.ry + 0.1 * box.y
        box.entity.move_to(box.rx, box.ry)
    end
    player.rx = 0.9 * player.rx + 0.1 * player.x
    player.ry = 0.9 * player.ry + 0.1 * player.y
    local rot_delta = ((player.rot - player.rrot + 180) % 360) - 180
    player.rrot = player.rrot + 0.1 * rot_delta
    player.entity.move_to(player.rx, player.ry)
    player.entity.set_rotation(player.rrot)
end
