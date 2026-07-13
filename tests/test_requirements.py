"""Tests for the deterministic requirement extractor (prompt -> required DAG).

The extractor is the auditable ground-truth spec-oracle: it reads the *command*
(never the generator) and emits the typed requirements a coherent level must
satisfy. The coherence audit then checks the materialized Level against these.
"""
from __future__ import annotations

from certgym.dsl.schema import Substrate
from certgym.requirements.extract import extract, RequirementKind as RK


# --- grid: blocking mechanics ------------------------------------------------ #
def test_key_door_prompt_requires_load_bearing_gate():
    dag = extract("find the key to unlock the door blocking the way out")
    req = dag.get(RK.KEY_GATES_DOOR)
    assert req is not None
    assert req.load_bearing is True


def test_two_keys_two_doors_sets_count():
    dag = extract("a locked-door puzzle: two keys, two doors, then the exit")
    req = dag.get(RK.KEY_GATES_DOOR)
    assert req is not None
    assert req.count == 2


def test_button_prompt_requires_button_gate():
    dag = extract("step on the button to open the gate, then reach the goal")
    assert dag.get(RK.BUTTON_GATES_DOOR) is not None


def test_box_prompt_requires_push():
    dag = extract("push the boxes out of the way to reach the exit")
    req = dag.get(RK.BOX_PUSH)
    assert req is not None
    assert req.load_bearing is True


# --- grid: constraint / shortcut mechanics ---------------------------------- #
def test_patrol_enemy_prompt():
    dag = extract("navigate the corridors avoiding the patrolling guards")
    assert dag.get(RK.PATROL_ENEMY) is not None
    assert dag.get(RK.CHASE_ENEMY) is None


def test_chase_enemy_prompt():
    dag = extract("a robber hunts you through the maze to the exit")
    assert dag.get(RK.CHASE_ENEMY) is not None


def test_teleporter_prompt():
    dag = extract("use the teleporter to reach an unreachable exit")
    assert dag.get(RK.TELEPORTER_USED) is not None


def test_hazard_cross_is_flagged_unsatisfiable():
    # lethal grid hazards cannot be "crossed"; the intent is unsatisfiable and
    # must be surfaced, not silently "passed".
    dag = extract("a room full of deadly lava you must cross to reach the goal")
    req = dag.get(RK.HAZARD_PRESENT)
    assert req is not None
    assert req.unsatisfiable is True


def test_plain_avoid_hazard_not_unsatisfiable():
    dag = extract("a big open field with a few hazards between you and the goal")
    req = dag.get(RK.HAZARD_PRESENT)
    assert req is not None
    assert req.unsatisfiable is False


# --- grid: objectives -------------------------------------------------------- #
def test_collect_all_prompt():
    dag = extract("collect all the coins scattered around the rooms")
    assert dag.get(RK.COLLECT_N) is not None


def test_carry_prompt():
    dag = extract("carry the can to the target table on the other side")
    assert dag.get(RK.CARRY_ITEM) is not None


def test_plain_maze_only_requires_reach_goal():
    dag = extract("a twisty maze that leads to the exit")
    assert dag.get(RK.REACH_GOAL) is not None
    # no phantom mechanic requirements
    for k in (RK.KEY_GATES_DOOR, RK.BOX_PUSH, RK.PATROL_ENEMY, RK.TELEPORTER_USED):
        assert dag.get(k) is None


# --- staged order (the DAG edges) ------------------------------------------- #
def test_staged_prompt_emits_stage_order_requirement():
    assert extract("collect all the coins then reach the exit").get(RK.STAGE_ORDER) is not None
    assert extract("a twisty maze to the exit").get(RK.STAGE_ORDER) is None


def test_staged_order_button_then_goal():
    dag = extract("step on the button to open the gate, then reach the goal")
    order = dag.ordered_stages()
    assert order, "a 'then' prompt must produce an ordered quest"
    # the gate kind must come before REACH_GOAL
    kinds_in_order = [k for stage in order for k in stage]
    assert RK.REACH_GOAL in kinds_in_order
    assert kinds_in_order.index(RK.BUTTON_GATES_DOOR) < kinds_in_order.index(RK.REACH_GOAL)


# --- determinism ------------------------------------------------------------- #
def test_extract_is_deterministic():
    cmd = "a maze where I grab a key, unlock the door, and dodge lava to the exit"
    assert extract(cmd).requirements == extract(cmd).requirements


# --- heading substrate ------------------------------------------------------- #
def test_heading_hit_target():
    dag = extract("hit the bullseye over the wall", substrate=Substrate.HEADING)
    assert dag.get(RK.HIT_TARGET) is not None


def test_heading_land_in_zone():
    dag = extract("toss the beanbag into the cornhole zone", substrate=Substrate.HEADING)
    assert dag.get(RK.LAND_IN_ZONE) is not None
