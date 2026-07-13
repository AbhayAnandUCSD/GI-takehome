"""Deterministic requirement extraction: command -> required-elements DAG.

The auditable ground-truth spec-oracle. It reads the text command (never the
generator) and emits the typed requirements a *coherent* level must satisfy, so
the coherence audit can diff "what was asked" against "what was materialized".
"""
from .extract import Requirement, RequirementDAG, RequirementKind, extract

__all__ = ["Requirement", "RequirementDAG", "RequirementKind", "extract"]
