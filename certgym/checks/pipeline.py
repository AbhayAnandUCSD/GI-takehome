"""The certify() gate — the heart of the harness.

Runs the reliability checks cheapest-first and fail-fast. Each stage is one row
of the metrics funnel. An env is *shipped* only if it clears every stage. The
5-part definition of "reliable-to-train-on" maps onto these stages:

    instantiates ......... 'instantiate'
    provably solvable .... 'oracle' + 'witness_replay'
    non-degenerate ....... 'degeneracy_pre' + 'degeneracy_post'
    terminates ........... 'static' (bounded horizon) + witness reaches a terminal win
    well-formed objective  'static' + 'instantiate' (predicate/obs evaluated w/o error)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Type

from ..config import RunConfig
from ..dsl.schema import Level
from ..engine.base import Engine
from ..engine.types import Action
from ..generation.llm_client import LLMClient
from ..oracle.base import Oracle
from ..oracle.result import OracleResult, OracleStatus
from .coherence import CoherenceReport, audit_coherence
from .degeneracy import already_solved, is_trivial, naive_solvable


@dataclass
class CheckOutcome:
    stage: str
    passed: bool
    detail: dict = field(default_factory=dict)
    cost_ms: float = 0.0


@dataclass
class CertResult:
    shipped: bool
    level: Level
    stages: List[CheckOutcome] = field(default_factory=list)
    witness: Optional[List[Action]] = None
    oracle_result: Optional[OracleResult] = None
    coherence: Optional[CoherenceReport] = None
    reject_stage: Optional[str] = None
    reject_reason: str = ""

    @property
    def solution_len(self) -> int:
        return len(self.witness) if self.witness else 0


def certify(level: Level, engine_cls: Type[Engine], oracle: Oracle, cfg: RunConfig,
            command: str = "", client: Optional[LLMClient] = None) -> CertResult:
    res = CertResult(shipped=False, level=level)

    def record(stage: str, passed: bool, detail: dict, t0: float) -> bool:
        res.stages.append(CheckOutcome(stage, passed, detail, (time.perf_counter() - t0) * 1000))
        if not passed and res.reject_stage is None:
            res.reject_stage = stage
            res.reject_reason = detail.get("reason", stage)
        return passed

    # 1. static invariants ------------------------------------------------- #
    t0 = time.perf_counter()
    reasons = engine_cls.validate(level)
    if not record("static", not reasons, {"reasons": reasons, "reason": "; ".join(reasons)}, t0):
        return res

    # 2. instantiate (build + reset + evaluate predicate/obs w/o error) ----- #
    t0 = time.perf_counter()
    try:
        engine = engine_cls.instantiate(level)
        engine.reset()
        _ = engine.state()          # observation is total
        _ = engine.is_success()     # goal predicate is total
        ok, detail = True, {}
    except Exception as e:  # noqa: BLE001
        ok, detail = False, {"reason": f"instantiate/reset raised: {e!r}"}
    if not record("instantiate", ok, detail, t0):
        return res

    # 3. degeneracy (pre): not already solved ------------------------------ #
    t0 = time.perf_counter()
    solved0 = already_solved(engine)
    if not record("degeneracy_pre", not solved0,
                  {"reason": "goal already satisfied at t=0"} if solved0 else {}, t0):
        return res

    # 4. oracle: prove solvable + obtain a witness ------------------------- #
    t0 = time.perf_counter()
    engine.reset()
    ores = oracle.solve(engine, cfg.budget)
    res.oracle_result = ores
    ok = ores.status == OracleStatus.SOLVABLE and ores.witness is not None
    detail = {"status": ores.status.value, "expanded": ores.expanded, "notes": ores.notes}
    if not ok:
        detail["reason"] = f"oracle {ores.status.value} (expanded {ores.expanded}): {ores.notes}"
    if not record("oracle", ok, detail, t0):
        return res

    # 5. witness replay: the shipped env carries a *verified* solution ----- #
    t0 = time.perf_counter()
    replay_ok, replay_len, why = _replay(level, engine_cls, ores.witness)
    if not record("witness_replay", replay_ok,
                  {"len": replay_len, "reason": why}, t0):
        return res
    res.witness = ores.witness[:replay_len]

    # 5b. degeneracy (naive): a brain-dead baseline must NOT already win. This is
    #     the difficulty gate — it gives the certificate teeth even where a long
    #     witness slips past the length floor below. Rejects only on a *demonstrated*
    #     naive win, so it never falsely rejects a hard level and can never cause a
    #     false ship (reject-only).
    t0 = time.perf_counter()
    naive_reason = naive_solvable(engine_cls, level)
    if not record("degeneracy_naive", naive_reason is None,
                  {"reason": naive_reason} if naive_reason else {}, t0):
        return res

    # 6. degeneracy (post): solution is non-trivial. The floor scales with the
    #    number of quest stages so a multi-step quest can't ship on a witness
    #    that only really did one stage's worth of work. (Single-stage envs are
    #    unchanged: len(resolved_stages) == 1.)
    t0 = time.perf_counter()
    resolve = getattr(level, "resolved_stages", None)
    n_stages = len(resolve()) if resolve else 1
    min_len = cfg.min_solution_len * n_stages
    trivial = is_trivial(replay_len, min_len)
    if not record("degeneracy_post", not trivial,
                  {"reason": f"trivial: solved in {replay_len} < {min_len} steps"}
                  if trivial else {"len": replay_len}, t0):
        return res

    # 7. coherence: every requested mechanic must be LOAD-BEARING. Runs LAST (it's
    #    the priciest — N ablation oracle runs — and only fully-passing envs pay it).
    #    Grid BFS is complete so the verdict is a proof ⇒ HARD-REJECT a cosmetic/
    #    missing/mis-ordered mechanic.
    if cfg.gate_coherence:
        t0 = time.perf_counter()
        # The answer-key is the LLM requirement extractor (it reads only `command`, keeping
        # it independent of the generator). It needs an available client — the real
        # entrypoints (CLI/web freeform) pass one. With no client (e.g. the test suite
        # constructs levels directly and audits via audit_coherence(dag=...)), there is no
        # extractor available, so this stage is recorded as skipped rather than run.
        coh_client = client if (client is not None and client.available) else None
        if coh_client is None:
            record("coherence", True, {"skipped": "no LLM client — coherence not audited"}, t0)
        else:
            report = audit_coherence(command, level, engine_cls, oracle, cfg.budget,
                                     witness=res.witness, client=coh_client)
            res.coherence = report
            if not record("coherence", report.ok,
                          {"reason": report.reject_reason} if not report.ok else {}, t0):
                return res

    res.shipped = True
    return res


def _replay(level: Level, engine_cls: Type[Engine], witness: List[Action]):
    """Replay a witness on a fresh engine; confirm it reaches a winning terminal
    state. Returns (ok, steps_to_win, reason)."""
    eng = engine_cls.instantiate(level)
    eng.reset()
    for i, act in enumerate(witness, start=1):
        sr = eng.step(act)
        if sr.terminated and sr.success:
            return True, i, ""
        if sr.terminated and not sr.success:
            return False, i, "witness led to a non-winning terminal (death) state"
        if sr.truncated:
            return False, i, "witness hit horizon without winning"
    return False, len(witness), "witness exhausted without reaching goal"
