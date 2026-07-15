"""Provider-agnostic LLM client (OpenAI-compatible).

One thin wrapper used by both the env generator and the agent policy. Defaults to
OpenAI with *strict structured outputs* — the model's response is guaranteed to
conform to the JSON schema we pass, which is exactly the "syntactic garbage is
impossible" property the reliability gate relies on. Grok (xAI) works by swapping
``OPENAI_BASE_URL`` / ``LLM_PROVIDER`` — same code path.
"""

from __future__ import annotations

import json
from typing import List, Optional

from ..config import RunConfig
from . import usage


class LLMError(RuntimeError):
    pass


# Reasoning models (gpt-5 family, o-series) reject a non-default temperature.
_FIXED_TEMP_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def _png_data_uri(frame, min_side: int = 480) -> str:
    """Encode an (H, W, 3) uint8 frame as a base64 PNG data URI for a vision message.

    Small frames are integer-upscaled (NEAREST, so cells stay crisp) to at least ``min_side`` on the
    short side — a legibility fix, not a content change: a 9x8 grid renders ~224px, too small for a
    model to resolve individual wall tiles.
    """
    import base64
    import io

    import numpy as np
    from PIL import Image

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8), "RGB")
    w, h = img.size
    short = min(w, h)
    if 0 < short < min_side:
        s = (min_side + short - 1) // short
        img = img.resize((w * s, h * s), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class LLMClient:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self._client = None

    @property
    def available(self) -> bool:
        return (not self.cfg.offline) and bool(self.cfg.api_key())

    def _lazy(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except Exception as e:  # pragma: no cover
                raise LLMError(f"openai SDK unavailable: {e}")
            self._client = OpenAI(api_key=self.cfg.api_key(), base_url=self.cfg.resolved_base_url())
        return self._client

    def _temp(self, value: float) -> dict:
        """Temperature kwarg — omitted for reasoning models that reject it."""
        if self.cfg.model.startswith(_FIXED_TEMP_PREFIXES):
            return {}
        return {"temperature": value}

    # ------------------------------------------------------------------ #
    def structured(self, *, system: str, user: str, schema: dict, schema_name: str,
                   max_retries: int = 2) -> dict:
        """Return a dict conforming to ``schema`` (OpenAI strict json_schema)."""
        if not self.available:
            raise LLMError("LLM unavailable (offline or no API key)")
        client = self._lazy()
        last = None
        for attempt in range(max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=self.cfg.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": schema_name, "schema": schema, "strict": True},
                    },
                    **self._temp(0.7),
                )
                usage.record(self.cfg.model, getattr(resp, "usage", None))
                content = resp.choices[0].message.content
                return json.loads(content)
            except Exception as e:  # noqa: BLE001
                last = e
        raise LLMError(f"structured call failed after {max_retries + 1} tries: {last}")

    def complete(self, *, system: str, user: str, max_retries: int = 2) -> str:
        """Return the raw text completion, with NO schema constraint.

        This is the one primitive the freeform generator needs and the structured
        path deliberately lacks: instead of forcing a DSL-shaped JSON payload, we
        let the model author a level layout directly (ASCII grid + a JSON header)
        and parse it ourselves. Malformed output is expected and is itself data.
        """
        if not self.available:
            raise LLMError("LLM unavailable (offline or no API key)")
        client = self._lazy()
        last = None
        for attempt in range(max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=self.cfg.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    **self._temp(0.7),
                )
                usage.record(self.cfg.model, getattr(resp, "usage", None))
                content = resp.choices[0].message.content
                if not content:
                    raise LLMError("empty completion")
                return content
            except Exception as e:  # noqa: BLE001
                last = e
        raise LLMError(f"completion failed after {max_retries + 1} tries: {last}")

    def chat(self, *, messages: List[dict], max_retries: int = 2) -> str:
        """Multi-turn completion: pass the FULL conversation (system + prior user/assistant turns)
        so the model revises its OWN previous output. Used by the freeform verify loop, where each
        round shows the model its last drawing + a specific critique from the certify gate."""
        if not self.available:
            raise LLMError("LLM unavailable (offline or no API key)")
        client = self._lazy()
        last = None
        for attempt in range(max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=self.cfg.model, messages=messages, **self._temp(0.7))
                usage.record(self.cfg.model, getattr(resp, "usage", None))
                content = resp.choices[0].message.content
                if not content:
                    raise LLMError("empty completion")
                return content
            except Exception as e:  # noqa: BLE001
                last = e
        raise LLMError(f"chat failed after {max_retries + 1} tries: {last}")

    def choose_vision(self, *, system: str, user: str, frame, options: List[str],
                      schema_name: str = "vision_choice", max_retries: int = 2) -> str:
        """Pick one of ``options`` from a RENDERED FRAME (+ text) — the vision-policy path.

        ``frame`` is an (H, W, 3) uint8 array; it is sent as an inline PNG alongside ``user``.
        The action is still enum-constrained via strict json_schema, so the reply is always legal.
        """
        if not self.available:
            raise LLMError("LLM unavailable (offline or no API key)")
        client = self._lazy()
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "reason": {"type": "string", "description": "one short clause of reasoning"},
                "action": {"type": "string", "enum": list(options)},
            },
            "required": ["reason", "action"],
        }
        last = None
        for attempt in range(max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=self.cfg.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": [
                            {"type": "text", "text": user},
                            {"type": "image_url", "image_url": {"url": _png_data_uri(frame)}},
                        ]},
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": schema_name, "schema": schema, "strict": True},
                    },
                    **self._temp(0.3),
                )
                usage.record(self.cfg.model, getattr(resp, "usage", None))
                out = json.loads(resp.choices[0].message.content)
                act = out.get("action")
                if act not in options:
                    raise LLMError(f"model returned illegal option {act!r}")
                return act
            except Exception as e:  # noqa: BLE001
                last = e
        raise LLMError(f"vision choice failed after {max_retries + 1} tries: {last}")

    def choose(self, *, system: str, user: str, options: List[str],
               schema_name: str = "choice") -> str:
        """Force the model to pick exactly one of ``options``; return it."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "reason": {"type": "string", "description": "one short clause of reasoning"},
                "action": {"type": "string", "enum": list(options)},
            },
            "required": ["reason", "action"],
        }
        out = self.structured(system=system, user=user, schema=schema, schema_name=schema_name)
        act = out.get("action")
        if act not in options:
            raise LLMError(f"model returned illegal option {act!r}")
        return act
