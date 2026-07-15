"""command -> RequirementDAG (LLM intent extraction).

The coherence gate's **answer-key**: an LLM reads a one-line command and emits the
typed *requirements* a coherent level must contain AND make load-bearing (not
generator knobs). It sees ONLY the command — never the generated level — so the
answer-key stays structurally independent of the (also-LLM) generator, which is
what makes the coherence cross-check meaningful.

Each ``Requirement`` carries whether it must be ``load_bearing`` (it has to matter to
the solution), whether the prompt asserts ``necessity`` (it is the *only* way — a
strictly stronger claim), and whether the intent is ``unsatisfiable`` under the
substrate's semantics (e.g. "cross the lava" when grid hazards are instant death). The
coherence audit (``checks/coherence.py``) consumes these against a concrete
``Level`` and *proves* each one load-bearing via the complete BFS ablation — so the
LLM only decides *what* to check; the certification rigor is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Tuple

from ..dsl.schema import Substrate
from ..generation.llm_client import LLMError


class RequirementKind(str, Enum):
    REACH_GOAL = "reach_goal"
    KEY_GATES_DOOR = "key_gates_door"
    BUTTON_GATES_DOOR = "button_gates_door"
    BOX_PUSH = "box_push"
    HAZARD_PRESENT = "hazard_present"
    PATROL_ENEMY = "patrol_enemy"
    CHASE_ENEMY = "chase_enemy"
    TELEPORTER_USED = "teleporter_used"
    COLLECT_N = "collect_n"
    CARRY_ITEM = "carry_item"
    MULTI_ROOM = "multi_room"
    STAGE_ORDER = "stage_order"       # a staged quest whose stages must be a real ordered sequence
    ICE_PRESENT = "ice_present"       # slide terrain the solution must ride
    MUD_PRESENT = "mud_present"       # slow terrain a required crossing must pass
    SHOOT_TARGET = "shoot_target"     # a fired ray must neutralise a gating switch/guard (aim-shoot)


@dataclass(frozen=True)
class Requirement:
    kind: RequirementKind
    count: Optional[int] = None          # explicit count if the prompt named one
    load_bearing: bool = True            # must this be necessary to the solution?
    unsatisfiable: bool = False          # intent can't be met under substrate semantics
    note: str = ""
    depends_on: Tuple[RequirementKind, ...] = ()
    # The prompt asserts this mechanic is the ONLY way through ("the sole route", "walled
    # off", "sealed", "no other path"). A strictly STRONGER claim than ``load_bearing``:
    # load_bearing asks "does it matter?" (a portal that merely saves ticks passes);
    # necessity asks "is the goal UNREACHABLE without it?". Defaults False, so a prompt
    # that makes no such claim is audited exactly as before.
    necessity: bool = False


@dataclass(frozen=True)
class RequirementDAG:
    command: str
    requirements: Tuple[Requirement, ...]
    stages: Tuple[Tuple[RequirementKind, ...], ...] = ()

    def get(self, kind: RequirementKind) -> Optional[Requirement]:
        return next((r for r in self.requirements if r.kind == kind), None)

    def kinds(self):
        return frozenset(r.kind for r in self.requirements)

    def ordered_stages(self) -> Tuple[Tuple[RequirementKind, ...], ...]:
        return self.stages


# --------------------------------------------------------------------------- #
# extraction (LLM-only; the coherence gate's answer-key)                        #
# --------------------------------------------------------------------------- #
def extract(command: str, substrate: Substrate = Substrate.GRID,
            client: Any = None) -> RequirementDAG:
    """command -> RequirementDAG via the LLM extractor.

    An LLM reads the *intent* (fuzzy language -> typed kinds) in a SEPARATE, isolated
    call that sees **only the command** — never the generated level/spec — so it can
    never misread in lockstep with the (also-LLM) generator. That structural
    independence is what keeps the coherence cross-check meaningful.

    Requires an available ``client`` and raises ``LLMError`` otherwise (there is no
    deterministic fallback). The certification RIGOR is unchanged: the LLM only decides
    *what* to check; ``checks/coherence.py`` still *proves* each requirement
    load-bearing via the complete BFS ablation. Callers that need to audit without an
    LLM (the test suite) build a ``RequirementDAG`` directly and pass it to
    ``audit_coherence(dag=...)``.
    """
    if client is None or not getattr(client, "available", False):
        raise LLMError("requirement extraction needs an LLM client (no offline extractor)")
    return _extract_llm(command, substrate, client)


# --------------------------------------------------------------------------- #
# LLM backend (intent -> typed requirements; independent, command-only)        #
# --------------------------------------------------------------------------- #
_LLM_CACHE: dict = {}   # command -> RequirementDAG (extraction is pure in the sentence;
                        #   the verify loop re-certifies N x per gen, so cache the answer-key)

# The feature catalog the engine actually supports. The extractor's job is to MATCH a
# command's intent to these — disambiguation falls out of the feature *meanings* (e.g. a
# walkable switch = button; a switch sealed behind lava = shoot), not ad-hoc keyword rules.
# Keyed by RequirementKind so the prompt stays in sync with the enum: add a kind -> add a line.
_FEATURE_CATALOG = {
    RequirementKind.REACH_GOAL:
        "the agent must stand on a goal/exit tile to win — the default terminal objective. "
        "load_bearing=true only when the command explicitly names an exit/goal/escape/finish.",
    RequirementKind.KEY_GATES_DOOR:
        "a KEY the agent walks over to pick up, which unlocks a locked DOOR blocking the route. "
        "Use for 'grab/find/fetch the key to unlock/open the door'.",
    RequirementKind.BUTTON_GATES_DOOR:
        "a floor BUTTON / lever / pressure-plate the agent WALKS ONTO (foot-presses) to open a "
        "gate. ONLY when the agent can physically reach and step on it.",
    RequirementKind.BOX_PUSH:
        "a sokoban BOX / crate the agent SHOVES (into a pocket, onto a plate, or to block a path). "
        "Requires an explicit box / crate / shove / push. A guard that 'blocks' is NOT a box.",
    RequirementKind.HAZARD_PRESENT:
        "lethal terrain (lava / spikes / pit / acid) that is INSTANT DEATH to step on — it can only "
        "force a DETOUR, never be walked across. If the command says to CROSS / wade / traverse it, "
        "that literal intent is impossible: set unsatisfiable=true.",
    RequirementKind.PATROL_ENEMY:
        "a guard on a fixed, timed PATROL route the agent must time and avoid (paces / patrols / sentry).",
    RequirementKind.CHASE_ENEMY:
        "a HOMING enemy that actively pursues the agent (hunts / chases / stalks / homes / pursues).",
    RequirementKind.TELEPORTER_USED:
        "a PORTAL / teleporter / warp linking two cells: a route the solution takes because it is "
        "shorter — and, when the command says the destination is sealed / the portal is the sole "
        "way in, the ONLY route (that is a necessity claim; see `necessity` below).",
    RequirementKind.COLLECT_N:
        "the agent must COLLECT all pickups (coins / gems / pickups) — an objective. Set count if named.",
    RequirementKind.CARRY_ITEM:
        "pick-and-place: the agent CARRIES / hauls / delivers an item to a drop point / target / plate. "
        "The destination plate is PART of this, not a separate button.",
    RequirementKind.MULTI_ROOM:
        "the level is explicitly multiple ROOMS / chambers / a dungeon. Structural only "
        "(load_bearing=false). Do NOT infer from the word 'maze'.",
    RequirementKind.STAGE_ORDER:
        "the quest has explicitly ORDERED stages — an ordering word ('then' / 'after' / "
        "'first…finally' / 'next') with a reach_goal after the gating step. A comma- or 'and'-joined "
        "list of actions is NOT staging.",
    RequirementKind.ICE_PRESENT:
        "ICE floor: stepping on it SLIDES the agent in the entry direction until a wall / box / edge "
        "(icy / slippery / frozen / slick terrain the solution must ride).",
    RequirementKind.MUD_PRESENT:
        "MUD floor: crossing it costs extra time / slows the agent (mud / swamp / bog / sludge / marsh "
        "a required path is forced through).",
    RequirementKind.SHOOT_TARGET:
        "a SWITCH or GUARD neutralised by FIRING a ray (the mouse-delta aim channel). Choose this when "
        "the target is SHOT (fire / snipe / gun / laser / aim / ranged) OR is UNREACHABLE ON FOOT — "
        "sealed / walled off, behind or across lava, on an island — so it can only be hit by a shot. A "
        "hit switch opens its door; a hit guard is removed. Any lava/wall that merely seals or lies "
        "between the agent and the shot target is PART of this, not a separate hazard/enemy.",
}

_CATALOG_TEXT = "\n".join(f"- {k.value}: {desc}" for k, desc in _FEATURE_CATALOG.items())

EXTRACTOR_SYSTEM = f"""You read a one-line command for a 2D grid puzzle and infer what the user \
actually wants, then MATCH that intent onto the features this engine supports. You are NOT designing \
a level — you name which features the command calls for and whether each must be necessary to the win.

AVAILABLE FEATURES (you may only emit these `kind`s; read each meaning and infer freely from it):
{_CATALOG_TEXT}

Interpret the intent GENEROUSLY — read nuance and implication, not just keywords (e.g. "sealed behind \
lava" implies the switch can't be walked to, so it must be shot). But be CONSERVATIVE about what you \
emit: only commit a feature when the intent genuinely calls for it. This asymmetry matters because \
each feature you emit becomes a REQUIRED check — a feature that isn't really asked for makes the gate \
falsely reject a correct level, while missing one lets a cosmetic level ship. When a detail is just \
theme/flavor rather than a real mechanic the user wants, leave it out.

For each requirement emit: `kind`, `load_bearing` (must it matter to the win?), `necessity`, \
`unsatisfiable` (is the literal intent impossible under the feature semantics above, e.g. walking \
across lethal lava?), `count` (only if the command names a number, e.g. "two doors" -> 2, else \
null), and a short `note`. Also emit ordered `stages` (groups of kinds) only for an \
explicitly-staged quest, else [].

`necessity` is a STRICTLY STRONGER claim than `load_bearing`, and you must only set it when the \
command ASSERTS IT IN WORDS. It means: without this mechanic the objective is literally \
UNREACHABLE — not merely slower, longer, or harder. Set necessity=true when the command says the \
mechanic is the ONLY way ("the sole way in", "the only route", "the only way to reach it", "no \
other path", "there is no way around") or that the target is OTHERWISE CUT OFF ("walled off", \
"sealed", "sealed vault", "unreachable except by...", "cut off from the rest"). Set \
necessity=false — the default — for a mechanic that is merely useful, faster, or a shortcut \
("warp across the room", "a portal saves time", "use the teleporter", "slide over the ice"), \
however emphatically the command recommends it. When in doubt, false: a false necessity claim \
makes the gate reject a level the user would have accepted."""


def _req_schema() -> dict:
    kinds = [k.value for k in RequirementKind]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "requirements": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "kind": {"type": "string", "enum": kinds},
                        "load_bearing": {"type": "boolean"},
                        "necessity": {"type": "boolean"},
                        "unsatisfiable": {"type": "boolean"},
                        "count": {"type": ["integer", "null"]},
                        "note": {"type": "string"},
                    },
                    "required": ["kind", "load_bearing", "necessity", "unsatisfiable",
                                 "count", "note"],
                },
            },
            "stages": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "string", "enum": kinds}},
            },
        },
        "required": ["requirements", "stages"],
    }


def _as_kind(value: str) -> Optional[RequirementKind]:
    try:
        return RequirementKind(value)
    except ValueError:
        return None


def _extract_llm(command: str, substrate: Substrate, client: Any) -> RequirementDAG:
    if command in _LLM_CACHE:
        return _LLM_CACHE[command]
    out = client.structured(system=EXTRACTOR_SYSTEM, user=command,
                            schema=_req_schema(), schema_name="requirements")

    reqs = []
    seen = set()
    for item in out.get("requirements", []):
        kind = _as_kind(item.get("kind", ""))
        if kind is None or kind in seen:
            continue
        seen.add(kind)
        reqs.append(Requirement(
            kind=kind,
            count=item.get("count"),
            load_bearing=bool(item.get("load_bearing", True)),
            necessity=bool(item.get("necessity", False)),
            unsatisfiable=bool(item.get("unsatisfiable", False)),
            note=str(item.get("note", "")),
        ))

    # stage groups (fidelity only — the audit checks order via level.resolved_stages();
    # STAGE_ORDER in the requirement list is what actually drives it).
    stages: Tuple[Tuple[RequirementKind, ...], ...] = tuple(
        grp for grp in (
            tuple(k for k in (_as_kind(s) for s in group)
                  if k is not None and k != RequirementKind.STAGE_ORDER)
            for group in out.get("stages", [])
        ) if grp
    )
    if stages and RequirementKind.STAGE_ORDER not in seen:
        reqs.append(Requirement(RequirementKind.STAGE_ORDER,
                                note="each stage of the quest must add real work"))

    dag = RequirementDAG(command=command, requirements=tuple(reqs), stages=stages)
    _LLM_CACHE[command] = dag
    return dag
