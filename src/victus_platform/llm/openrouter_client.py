"""OpenRouter transport for the portfolio runtime; no self-hosted gateway."""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import httpx

from victus_platform.llm.contracts import LLMRequest, LLMResponse
from victus_platform.llm.litellm_client import LiteLLMClient
from victus_platform.telemetry.phoenix import (
    record_llm_response,
    record_llm_usage,
    trace_llm_call,
)

PRIMARY_MODEL = "deepseek/deepseek-v4.1-flash-1214"
FALLBACK_MODEL = "google/gemini-3.1-flash-lite"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterClient(LiteLLMClient):
    """Reuse the existing response normalization and async thread adapter."""

    def _models(self) -> list[str]:
        primary = os.getenv("OPENROUTER_MODEL") or PRIMARY_MODEL
        fallback = os.getenv("OPENROUTER_FALLBACK_MODEL") or FALLBACK_MODEL
        return list(dict.fromkeys((primary, fallback)))

    def _payload(self, request: LLMRequest, models: list[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "models": models,
            "messages": request.messages,
            "provider": {"require_parameters": True},
            "reasoning": {"effort": "none"},
            "max_tokens": min(request.max_tokens or 2400, 2400),
        }
        for name in ("temperature", "response_format", "tools", "tool_choice"):
            value = getattr(request, name)
            if value is not None:
                payload[name] = value
        return payload

    def complete(self, request: LLMRequest, *, parent_context: Any | None = None) -> LLMResponse:
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OpenRouter is selected but OPENROUTER_API_KEY is missing")
        models = self._models()
        # Do not send internal trace metadata or credentials in the body.
        traced = replace(request, model=models[0])
        with trace_llm_call(traced, parent_context=parent_context) as span:
            result = httpx.post(
                OPENROUTER_URL,
                json=self._payload(request, models),
                headers={"Authorization": f"Bearer {key}", "X-Title": "Victus"},
                timeout=httpx.Timeout(60.0, connect=10.0),
            )
            # A depleted key fails closed; never switch to an uncapped account.
            result.raise_for_status()
            raw = result.json()
            if not isinstance(raw, dict) or not raw.get("choices") or raw.get("error"):
                raise RuntimeError("OpenRouter returned an invalid completion")
            if span is not None and raw.get("model"):
                span.set_attribute("llm.model_name", str(raw["model"]))
            record_llm_response(span, raw, redact_content=request.redact_content)
            response = self._to_response(raw)
            record_llm_usage(span, response.usage)
            return response
