"""command -> a skin dict mapping each entity slot to (emoji, label).

Deterministic keyword match. Every slot has a sensible default so a bare prompt
still renders. Purely cosmetic: the returned glyphs feed rendering / the library
README only, never the engine, oracle, or certify gate.
"""
from __future__ import annotations

from typing import Dict, Tuple

Skin = Dict[str, object]

# slot -> ordered (keywords, emoji, label); first match wins, else the last (default)
_TABLE = {
    "enemy": [
        (("robber", "thief", "burglar", "bandit"), "🦹", "robber"),
        (("zombie", "undead"), "🧟", "zombie"),
        (("ghost", "spirit", "phantom"), "👻", "ghost"),
        (("guard", "sentry", "patrol", "soldier"), "💂", "guard"),
        (("drone", "robot", "turret"), "🛸", "drone"),
        (("monster", "beast", "creature"), "👹", "monster"),
        ((), "👾", "enemy"),
    ],
    "hazard": [
        (("lava", "magma"), "🌋", "lava"),
        (("fire", "flame", "burning"), "🔥", "fire"),
        (("spike", "spikes"), "🔺", "spikes"),
        (("acid", "poison", "toxic"), "🧪", "acid"),
        (("pit", "chasm", "abyss"), "🕳️", "pit"),
        ((), "☠️", "hazard"),
    ],
    "pickup": [
        (("gem", "gems", "jewel", "diamond"), "💎", "gem"),
        (("star", "stars"), "⭐", "star"),
        (("treasure", "loot", "gold"), "🏆", "treasure"),
        (("coin", "coins", "money"), "🪙", "coin"),
        ((), "🪙", "coin"),
    ],
    "goal": [
        (("treasure", "vault", "chest"), "💰", "treasure"),
        (("flag", "finish"), "🚩", "flag"),
        (("portal", "gateway"), "🌀", "portal"),
        ((), "🏁", "exit"),
    ],
    "projectile": [
        (("cannon", "artillery", "mortar"), "💥", "cannon"),
        (("bow", "arrow", "archer"), "🏹", "bow"),
        (("beanbag", "cornhole", "bag"), "🫘", "beanbag"),
        (("gun", "shoot", "rifle", "blaster", "fire at", "snipe"), "🔫", "gun"),
        ((), "•", "projectile"),
    ],
    "key": [
        (("keycard", "card"), "💳", "keycard"),
        ((), "🔑", "key"),
    ],
    "door": [
        (("gate",), "🚧", "gate"),
        (("vault",), "🏦", "vault door"),
        ((), "🚪", "door"),
    ],
    "box": [
        (("crate",), "📦", "crate"),
        (("boulder", "rock"), "🪨", "boulder"),
        ((), "📦", "box"),
    ],
    "target": [
        (("bullseye", "bull's-eye"), "🎯", "bullseye"),
        ((), "🎯", "target"),
    ],
    "agent": [
        (("aircraft", "plane", "jet"), "✈️", "aircraft"),
        (("tank",), "🛡️", "tank"),
        (("thief", "robber"), "🥷", "thief"),
        ((), "🤖", "agent"),
    ],
    "teleporter": [((), "🌀", "portal")],
    "button": [((), "🔘", "button")],
    "ice": [(("frozen", "glacier"), "❄️", "frost"), ((), "🧊", "ice")],
    "mud": [(("swamp", "bog", "marsh"), "🥾", "swamp"), ((), "🟤", "mud")],
}


def _pick(text: str, slot: str) -> Tuple[str, str]:
    for keywords, emoji, label in _TABLE[slot]:
        if not keywords or any(k in text for k in keywords):
            return (emoji, label)
    return _TABLE[slot][-1][1], _TABLE[slot][-1][2]


def skin_for(command: str) -> Skin:
    text = f" {command.lower()} "
    skin: Skin = {slot: _pick(text, slot) for slot in _TABLE}
    # a short human summary naming the chosen skins for the non-default slots
    named = [f"{v[0]} {v[1]}" for slot, v in skin.items()
             if slot in ("agent", "enemy", "goal", "hazard", "pickup")]
    skin["summary"] = "  ".join(named)
    return skin
