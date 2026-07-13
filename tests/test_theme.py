"""The semantic skin vocabulary: prompt nouns -> visual identity. Pure
presentation — it can never change the certified backend, only how it's drawn."""
from __future__ import annotations

from certgym.theme.skin import skin_for


def test_robber_skins_the_enemy():
    skin = skin_for("a robber hunts you through the maze to the exit")
    assert skin["enemy"][1] == "robber"
    assert skin["enemy"][0]  # has an emoji glyph


def test_gems_skin_the_pickup():
    skin = skin_for("collect all the gems in the dungeon")
    assert skin["pickup"][1] == "gem"


def test_lava_skins_the_hazard():
    skin = skin_for("cross the deadly lava to the goal")
    assert skin["hazard"][1] == "lava"


def test_gun_skins_the_projectile():
    skin = skin_for("shoot the target with your gun")
    assert skin["projectile"][1] in ("gun", "cannon", "bow")


def test_defaults_present_and_summary_nonempty():
    skin = skin_for("reach the exit")
    for slot in ("agent", "goal", "enemy", "key", "door", "hazard", "pickup"):
        assert slot in skin and skin[slot][0]
    assert isinstance(skin["summary"], str) and skin["summary"]


def test_skin_is_deterministic():
    assert skin_for("a zombie guards the coins") == skin_for("a zombie guards the coins")
