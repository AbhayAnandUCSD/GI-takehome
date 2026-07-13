"""Semantic skin vocabulary: prompt nouns -> visual identity (emoji/label).

Same certified backend, different frontend. A `chase_enemy` is a `chase_enemy`
to the oracle whether the prompt calls it a robber, a zombie, or a guard — the
theme layer only decides how it is *drawn/labelled*. It is pure presentation and
provably cannot affect certification, so it shares the requirement extractor's
noun front-end but feeds only rendering and the library README.
"""
from .skin import skin_for

__all__ = ["skin_for"]
