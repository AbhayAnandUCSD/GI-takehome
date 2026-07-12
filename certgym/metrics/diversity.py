"""Diversity metrics over generated levels and specs.

Two complementary views:

* ``coverage`` works on materialised ``Level``s and their derived (ground-truth)
  mechanics — it answers "did the batch actually exercise a broad, even set of
  mechanics / objectives / templates?".
* ``spec_distance`` works on the high-level ``EnvSpec`` intents — it featurises
  each spec into a numeric vector and reports how spread out the batch is in that
  feature space (mean / min pairwise Euclidean distance).
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from ..dsl.schema import (
    EnvSpec,
    Level,
    Mechanic,
    ObjectiveType,
    Template,
    derive_mechanics,
)


def coverage(levels: List[Level], specs: List[EnvSpec]) -> Dict[str, object]:
    """Mechanic / objective / template coverage over a batch of levels."""
    n = len(levels)

    # -- mechanic usage: fraction of levels that contain each mechanic -------- #
    mechanic_usage: Dict[str, float] = {m.value: 0.0 for m in Mechanic}
    mechanic_counts: Dict[str, int] = {m.value: 0 for m in Mechanic}
    combos: set = set()
    for lvl in levels:
        mechs = derive_mechanics(lvl)
        combos.add(frozenset(mechs))
        for m in mechs:
            mechanic_counts[m.value] += 1
    for k, cnt in mechanic_counts.items():
        mechanic_usage[k] = (cnt / n) if n else 0.0

    # -- objective distribution (fraction per objective value) --------------- #
    objective_dist: Dict[str, float] = {o.value: 0.0 for o in ObjectiveType}
    for lvl in levels:
        objective_dist[lvl.objective.type.value] += 1
    if n:
        for k in objective_dist:
            objective_dist[k] /= n

    # -- template distribution (from the specs) ------------------------------ #
    template_dist: Dict[str, float] = {t.value: 0.0 for t in Template}
    ns = len(specs)
    for sp in specs:
        template_dist[sp.generator.template.value] += 1
    if ns:
        for k in template_dist:
            template_dist[k] /= ns

    # -- mechanic evenness: normalized Shannon entropy of mechanic counts ---- #
    total_mech = sum(mechanic_counts.values())
    mechanic_evenness = _normalized_entropy(list(mechanic_counts.values()), total_mech)

    return {
        "n_levels": n,
        "mechanic_usage": mechanic_usage,
        "objective_dist": objective_dist,
        "template_dist": template_dist,
        "mechanic_evenness": mechanic_evenness,
        "distinct_mechanic_combos": len(combos),
    }


def _normalized_entropy(counts: List[int], total: int) -> float:
    """Shannon entropy of the count distribution, normalized to [0,1] by log(k)."""
    k = len(counts)
    if total <= 0 or k <= 1:
        return 0.0
    ent = 0.0
    for c in counts:
        if c <= 0:
            continue
        p = c / total
        ent -= p * math.log(p)
    return ent / math.log(k)


def spec_distance(specs: List[EnvSpec]) -> Dict[str, float]:
    """Mean and min pairwise Euclidean distance over featurised specs."""
    n = len(specs)
    if n < 2:
        return {"mean_pairwise": 0.0, "min_pairwise": 0.0, "n": n}

    feats = np.array([_featurize(s) for s in specs], dtype=float)

    dists: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(float(np.linalg.norm(feats[i] - feats[j])))

    arr = np.array(dists, dtype=float)
    return {
        "mean_pairwise": float(arr.mean()),
        "min_pairwise": float(arr.min()),
        "n": n,
    }


def _featurize(spec: EnvSpec) -> List[float]:
    """EnvSpec -> numeric feature vector.

    one-hot objective(3) + one-hot template(4) + normalized knobs(14, incl.
    enemy_chase) + quest structure(6: #stages + which of the 5 leaf kinds appear).
    The quest features are what let two envs sharing the same headline objective
    still separate in feature space (killing the min-pairwise=0.0 collisions).
    """
    g = spec.generator

    obj_order = [ObjectiveType.REACH_GOAL, ObjectiveType.COLLECT_ALL, ObjectiveType.PICK_AND_PLACE]
    obj_oh = [1.0 if spec.objective.type == o else 0.0 for o in obj_order]

    tmpl_order = [Template.OPEN, Template.MAZE, Template.ROOMS, Template.CORRIDORS]
    tmpl_oh = [1.0 if g.template == t else 0.0 for t in tmpl_order]

    knobs = [
        g.width / 24.0,
        g.height / 24.0,
        float(g.wall_density),
        g.n_rooms / 6.0,
        g.n_hazards / 12.0,
        g.n_keys / 4.0,
        g.n_buttons / 3.0,
        g.n_pickups / 8.0,
        g.n_boxes / 4.0,
        g.n_enemies / 4.0,
        g.n_teleporters / 3.0,
        1.0 if g.carry_item else 0.0,
        1.0 if g.enemy_chase else 0.0,
        spec.horizon / 400.0,
    ]

    # quest structure: number of stages + which leaf kinds the quest uses anywhere
    stages = spec.stages or ((spec.objective,),)
    leaf_kinds = {leaf.type for stage in stages for leaf in stage}
    leaf_order = [ObjectiveType.REACH_GOAL, ObjectiveType.COLLECT_ALL,
                  ObjectiveType.PICK_AND_PLACE, ObjectiveType.COLLECT_KEY,
                  ObjectiveType.PRESS_BUTTON]
    quest_feats = [len(stages) / 3.0] + [1.0 if k in leaf_kinds else 0.0 for k in leaf_order]

    return obj_oh + tmpl_oh + knobs + quest_feats
