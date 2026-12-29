import httpx
import pytest

from victus_platform.llm.contracts import LLMRequest
from victus_platform.llm.factory import build_llm_client, llm_configured
from victus_platform.llm.litellm_client import LiteLLMClient
from victus_platform.llm.openrouter_client import FALLBACK_MODEL, PRIMARY_MODEL, OpenRouterClient


def request(**kwargs):
    return LLMRequest(
        operation="test", model="litellm_proxy/gemini-flash-lite",
        messages=[{"role": "user", "content": "hola"}], **kwargs,
    )


def test_openrouter_primary_fallback_tool_call_and_usage(monkeypatch):
    monkeypatch.setenv("PHOENIX_TRACING_ENABLED", "false")
    monkeypatch.setenv("VICTUS_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_FALLBACK_MODEL", raising=False)
    requests = []

    def post(url, *, json, headers, timeout):
        requests.append(json)
        assert url == "https://openrouter.ai/api/v1/chat/completions"
        assert headers["Authorization"] == "Bearer test-only"
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "model": FALLBACK_MODEL,
            "choices": [{"message": {"content": "ok", "tool_calls": [
                {"id": "call-1", "function": {"name": "lookup", "arguments": '{"x":1}'}}
            ]}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5},
        })

    monkeypatch.setattr(httpx, "post", post)
    assert llm_configured()
    client = build_llm_client()
    assert isinstance(client, OpenRouterClient)
    response = client.complete(request(
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        response_format={"type": "json_object"}, max_tokens=500, redact_content=True,
    ))
    assert requests[0]["models"] == [PRIMARY_MODEL, FALLBACK_MODEL]
    assert requests[0]["provider"] == {"require_parameters": True}
    assert requests[0]["reasoning"] == {"effort": "none"}
    assert requests[0]["response_format"] == {"type": "json_object"}
    assert requests[0]["max_tokens"] == 500
    assert "metadata" not in requests[0]
    assert response.tool_calls == [{"id": "call-1", "name": "lookup", "arguments": {"x": 1}}]
    assert response.usage["completion_tokens"] == 5
    assert response.raw["model"] == FALLBACK_MODEL


def test_openrouter_missing_key_fails_closed(monkeypatch):
    monkeypatch.setenv("VICTUS_LLM_PROVIDER", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "http://litellm:4000")
    assert not llm_configured()
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        build_llm_client().complete(request())


def test_budget_exhausted_never_retries_local_gateway(monkeypatch):
    monkeypatch.setenv("PHOENIX_TRACING_ENABLED", "false")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    calls = []
    def post(url, **kwargs):
        calls.append(url)
        return httpx.Response(402, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(httpx.HTTPStatusError):
        OpenRouterClient().complete(request())
    assert len(calls) == 1


def test_legacy_provider_preserved(monkeypatch):
    monkeypatch.delenv("VICTUS_LLM_PROVIDER", raising=False)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "http://litellm:4000")
    assert llm_configured()
    assert type(build_llm_client()) is LiteLLMClient
