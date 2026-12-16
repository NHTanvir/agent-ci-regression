"""Turn a provider request into a stable key. Fields that change on every call are ignored."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from urllib.parse import urlsplit

#: Fields that differ between otherwise identical runs.
VOLATILE = frozenset(
    {
        "metadata",
        "user",
        "stream_options",
        "safety_identifier",
        "prompt_cache_key",
        "request_id",
        "service_tier",
        "store",
    }
)
PARAMS = (
    "temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "max_output_tokens", "stop",
    "stop_sequences", "tool_choice", "response_format", "reasoning_effort", "seed", "stream", "parallel_tool_calls",
)  # fmt: skip


def detect_provider(url: str) -> str | None:
    """Which API a URL belongs to, by its path. None means it is not an LLM call."""
    path = urlsplit(url).path.rstrip("/")
    if path.endswith("/messages"):
        return "anthropic"
    if path.endswith("/chat/completions"):
        return "openai-chat"
    if path.endswith("/responses"):
        return "openai-responses"
    return None


def normalize(body: dict[str, Any]) -> dict[str, Any]:
    """Keep what decides the model's answer: model, system, messages, tools and sampling parameters."""
    cleaned = {k: v for k, v in body.items() if k not in VOLATILE}
    result: dict[str, Any] = {
        "model": cleaned.get("model"),
        "system": cleaned.get("system")
        if cleaned.get("system") is not None
        else cleaned.get("instructions"),
        "messages": cleaned.get("messages")
        if cleaned.get("messages") is not None
        else cleaned.get("input"),
        "tools": cleaned.get("tools"),
        "params": {k: cleaned[k] for k in PARAMS if k in cleaned},
    }
    return {k: v for k, v in result.items() if v is not None and v != {}}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def key_for(provider: str, normalized: dict[str, Any]) -> str:
    return (
        "sha256:"
        + hashlib.sha256(canonical({"provider": provider, **normalized}).encode()).hexdigest()
    )
