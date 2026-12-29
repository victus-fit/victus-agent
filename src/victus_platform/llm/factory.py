from __future__ import annotations

import os

from victus_platform.llm.contracts import LLMClient
from victus_platform.llm.litellm_client import LiteLLMClient
from victus_platform.llm.openrouter_client import OpenRouterClient


def llm_provider() -> str:
    return os.getenv("VICTUS_LLM_PROVIDER", "litellm").strip().lower()


def llm_configured() -> bool:
    if llm_provider() == "openrouter":
        return bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    return llm_provider() == "litellm" and bool(os.getenv("LITELLM_PROXY_API_BASE"))


def build_llm_client() -> LLMClient:
    if llm_provider() == "openrouter":
        return OpenRouterClient()
    if llm_provider() == "litellm":
        return LiteLLMClient()
    raise ValueError("Unsupported VICTUS_LLM_PROVIDER")
