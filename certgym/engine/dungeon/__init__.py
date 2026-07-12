"""The DUNGEON substrate: a screen-per-room world built by COMPOSING grid rooms.

A ``DungeonEngine`` wraps one ``GridEngine`` per room, so every grid mechanic
(keys, doors, hazards, enemies, buttons, boxes, pickups) is reused unchanged. The
only new state is *which room is active* and a *shared key inventory* — both ride
into ``snapshot()``/``dedup_key()`` exactly like the grid's ``stage`` index, so the
generic complete BFS oracle certifies the whole dungeon with no oracle changes.
"""
