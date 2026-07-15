"""Tests for the deterministic requirement extractor (prompt -> required DAG).

The extractor is the auditable ground-truth spec-oracle: it reads the *command*
(never the generator) and emits the typed requirements a coherent level must
satisfy. The coherence audit then checks the materialized Level against these.
"""
from __future__ import annotations

from certgym.generation.llm_client import LLMError
from certgym.requirements.extract import _LLM_CACHE, extract, RequirementKind as RK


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


# --- LLM backend (intent understanding; independent, command-only) ----------- #
def _req(kind, load_bearing=True, unsatisfiable=False, count=None, note=""):
    return {"kind": kind, "load_bearing": load_bearing,
            "unsatisfiable": unsatisfiable, "count": count, "note": note}


class _FakeClient:
    """Stand-in for LLMClient — never hits the network. Records call count so we can
    assert the per-command cache and the fallback path."""
    def __init__(self, payload=None, raise_err=False, available=True):
        self.available = available
        self._payload = payload if payload is not None else {"requirements": [], "stages": []}
        self._raise = raise_err
        self.calls = 0

    def structured(self, *, system, user, schema, schema_name, max_retries=2):
        self.calls += 1
        if self._raise:
            raise LLMError("simulated LLM failure")
        return self._payload


def test_llm_extractor_reads_intent_no_shoot_verb():
    # THE headline: "a switch sealed behind lava opens the gate" has NO shoot verb, so the
    # keyword parser misreads it as button + hazard and rejects a correct shoot-switch level.
    # The LLM reads the intent and asks for shoot_target instead.
    _LLM_CACHE.clear()
    cmd = "a switch sealed behind lava opens the gate, then reach the exit"

    # keyword path (the bug it fixes): button + hazard, no shoot_target
    kw = extract(cmd)
    assert kw.get(RK.BUTTON_GATES_DOOR) is not None
    assert kw.get(RK.SHOOT_TARGET) is None

    # LLM path: shoot_target present, the phantom button/hazard gone
    payload = {"requirements": [
        _req("shoot_target", note="fire a ray to trip the sealed switch"),
        _req("reach_goal", note="reach the exit"),
    ], "stages": [["shoot_target"], ["reach_goal"]]}
    client = _FakeClient(payload)
    dag = extract(cmd, client=client)
    assert dag.get(RK.SHOOT_TARGET) is not None
    assert dag.get(RK.BUTTON_GATES_DOOR) is None
    assert dag.get(RK.HAZARD_PRESENT) is None
    assert client.calls == 1


def test_llm_extractor_maps_flags_and_count():
    _LLM_CACHE.clear()
    payload = {"requirements": [
        _req("key_gates_door", count=2),
        _req("hazard_present", unsatisfiable=True),
        _req("multi_room", load_bearing=False),
    ], "stages": []}
    dag = extract("nuanced prompt A", client=_FakeClient(payload))
    assert dag.get(RK.KEY_GATES_DOOR).count == 2
    assert dag.get(RK.HAZARD_PRESENT).unsatisfiable is True
    assert dag.get(RK.MULTI_ROOM).load_bearing is False


def test_llm_extractor_falls_back_to_keyword_on_error():
    _LLM_CACHE.clear()
    cmd = "push the boxes out of the way to reach the exit"
    client = _FakeClient(raise_err=True)
    dag = extract(cmd, client=client)
    assert client.calls == 1                          # it tried
    assert dag.requirements == extract(cmd).requirements  # then returned the keyword result


def test_llm_extractor_skipped_when_unavailable():
    _LLM_CACHE.clear()
    cmd = "a twisty maze that leads to the exit"
    # even if the model WOULD hallucinate a chaser, an unavailable client is never called
    client = _FakeClient({"requirements": [_req("chase_enemy")], "stages": []}, available=False)
    dag = extract(cmd, client=client)
    assert client.calls == 0
    assert dag.get(RK.CHASE_ENEMY) is None            # keyword path, no phantom mechanic


def test_llm_extractor_caches_per_command():
    _LLM_CACHE.clear()
    cmd = "a uniquely-worded ranged gallery prompt for the cache test"
    client = _FakeClient({"requirements": [_req("shoot_target")], "stages": []})
    d1 = extract(cmd, client=client)
    d2 = extract(cmd, client=client)
    assert client.calls == 1                          # second call served from cache
    assert d1 is d2
