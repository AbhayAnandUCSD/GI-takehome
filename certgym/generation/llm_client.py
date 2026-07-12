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


class LLMError(RuntimeError):
    pass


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
                    temperature=0.7,
                )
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
                    temperature=0.7,
                )
                content = resp.choices[0].message.content
                if not content:
                    raise LLMError("empty completion")
                return content
            except Exception as e:  # noqa: BLE001
                last = e
        raise LLMError(f"completion failed after {max_retries + 1} tries: {last}")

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
