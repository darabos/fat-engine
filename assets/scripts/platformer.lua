-- An example of a side-view game that is not grid-based.
MAP = [[

  P   H
  X  XXXXX

S      B    TT
XXXXXXXXXXXXXX
XXXXXXXXXXXXXX
]]

local MODELS = {
    X = "../models/wall.glb", -- Fixed and impenetrable.
    S = "../models/frog.glb", -- The player character.
    T = "../models/tree.glb", -- Same as the wall, just different model.
    B = "../models/beholder.glb", -- Walks left and right, turning at obstacles and edges.
    H = "../models/hippo.glb", -- Same.
    P = "../models/pumpkin.glb", -- Fixed, for now.
}

local tiles = {}
local enemies = {}
local player = {}
local width = 0
local height = 0
local half_width = 0.35
local half_height = 0.4
local gravity = 0.012
local epsilon = 0.000001

local function solid(x, y)
    if x < 0 or x >= width then
        return true
    end
    local tile = tiles[y] and tiles[y][x]
    return tile == "X" or tile == "T"
end

local function move_horizontal(actor, dx)
    local x = actor.x + dx
    local top = math.floor(actor.y - half_height + 0.5 + epsilon)
    local bottom = math.floor(actor.y + half_height + 0.5 - epsilon)
    local left = math.floor(math.min(actor.x, x) - half_width + 0.5)
    local right = math.floor(math.max(actor.x, x) + half_width + 0.5)
    local blocked = false

    for y = top, bottom do
        for column = left, right do
            if solid(column, y) then
                if dx > 0 and actor.x + half_width <= column - 0.5 + epsilon then
                    x = math.min(x, column - 0.5 - half_width)
                    blocked = true
                elseif dx < 0 and actor.x - half_width >= column + 0.5 - epsilon then
                    x = math.max(x, column + 0.5 + half_width)
                    blocked = true
                end
            end
        end
    end
    actor.x = x
    return blocked
end

local function move_vertical(actor)
    local y = actor.y + actor.vy
    local left = math.floor(actor.x - half_width + 0.5 + epsilon)
    local right = math.floor(actor.x + half_width + 0.5 - epsilon)
    local top = math.floor(math.min(actor.y, y) - half_height + 0.5)
    local bottom = math.floor(math.max(actor.y, y) + half_height + 0.5)
    local grounded = false
    local hit = false

    for row = top, bottom do
        for x = left, right do
            if solid(x, row) then
                if actor.vy > 0 and actor.y + half_height <= row - 0.5 + epsilon then
                    y = math.min(y, row - 0.5 - half_height)
                    grounded = true
                    hit = true
                elseif actor.vy < 0 and actor.y - half_height >= row + 0.5 - epsilon then
                    y = math.max(y, row + 0.5 + half_height)
                    hit = true
                end
            end
        end
    end
    actor.y = y
    actor.grounded = grounded
    if hit then
        actor.vy = 0
    end
end

function _init()
    game.params.ground = -1

    tiles = {}
    enemies = {}
    width, height = 0, 0
    for line in (MAP .. "\n"):gmatch("(.-)\n") do
        local y = height
        tiles[y] = {}
        width = math.max(width, #line)
        height = height + 1
        for i = 1, #line do
            local x = i - 1
            local tile = line:sub(i, i)
            tiles[y][x] = tile
            if MODELS[tile] then
                local entity = game.add_entity(MODELS[tile], x, y, 1.6)
                entity.set_rotation(90, 0, -90)
                if tile == "S" then
                    player = { x = x, y = y, vx = 0, vy = 0, entity = entity }
                elseif tile == "B" or tile == "H" then
                    table.insert(enemies, {
                        x = x, y = y, vy = 0, direction = -1, entity = entity,
                    })
                end
            end
        end
    end
    game.set_camera_view(0, -2, width-2, height-1)
end

function _update()
    if game.btn("left") then
        player.vx = -0.12
        player.entity.set_rotation(90, -140, -90)
    end
    if game.btn("right") then
        player.vx = 0.12
        player.entity.set_rotation(90, -40, -90)
    end
    if (game.btnp("up") or game.btnp("space")) and player.grounded then
        player.vy = -0.26
        player.grounded = false
    end

    if move_horizontal(player, player.vx) then
        player.vx = 0
    end
    player.vx = player.vx * 0.88
    player.vy = math.min(player.vy + gravity, 0.3)
    move_vertical(player)
    player.entity.move_to(player.x, player.y)

    for _, enemy in ipairs(enemies) do
        local ahead = math.floor(enemy.x + enemy.direction * (half_width + 0.05) + 0.5)
        local below = math.floor(enemy.y + half_height + 0.05 + 0.5)
        if enemy.grounded and not solid(ahead, below) then
            enemy.direction = -enemy.direction
        end
        if move_horizontal(enemy, enemy.direction * 0.025) then
            enemy.direction = -enemy.direction
        end
        enemy.vy = math.min(enemy.vy + gravity, 0.3)
        move_vertical(enemy)
        enemy.entity.move_to(enemy.x, enemy.y)
        enemy.entity.set_rotation(90, enemy.direction == 1 and -40 or -140, -90)
    end
end
