"""Turn OpenTelemetry GenAI spans from a collector's file export into a case scaffold."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .cassette import Cassette, save
from .fingerprint import key_for
from .redact import Redactor
from .tools import jsonable

PROVIDERS = {"openai": "openai-chat", "azure.ai.openai": "openai-chat", "anthropic": "anthropic"}
MESSAGE_EVENTS = {
    "gen_ai.system.message": "system",
    "gen_ai.user.message": "user",
    "gen_ai.assistant.message": "assistant",
    "gen_ai.tool.message": "tool",
}


class OtlpError(Exception):
    """The file is not usable OTLP JSON, or the trace is not in it."""


def value_of(wrapped: dict[str, Any]) -> Any:
    for kind in ("stringValue", "boolValue", "doubleValue"):
        if kind in wrapped:
            return wrapped[kind]
    if "intValue" in wrapped:
        return int(wrapped["intValue"])
    if "arrayValue" in wrapped:
        return [value_of(v) for v in wrapped["arrayValue"].get("values", [])]
    if "kvlistValue" in wrapped:
        return {kv["key"]: value_of(kv["value"]) for kv in wrapped["kvlistValue"].get("values", [])}
    return None


def attributes(items: list[dict[str, Any]] | None) -> dict[str, Any]:
    return {item["key"]: value_of(item.get("value", {})) for item in items or []}


def spans_of(document: dict[str, Any], trace_id: str) -> list[dict[str, Any]]:
    found = []
    for resource in document.get("resourceSpans", []):
        for scope in resource.get("scopeSpans", []):
            for span in scope.get("spans", []):
                if span.get("traceId") == trace_id:
                    found.append(span)
    return sorted(found, key=lambda s: int(s.get("startTimeUnixNano", 0)))


def _json_or_text(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def messages_of(
    span: dict[str, Any], attrs: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """(input messages, assistant reply) from span events or from gen_ai.*.messages attributes."""
    prompt: list[dict[str, Any]] = []
    reply: dict[str, Any] | None = None
    for event in span.get("events", []):
        data = attributes(event.get("attributes"))
        if event["name"] in MESSAGE_EVENTS:
            prompt.append(
                {
                    "role": MESSAGE_EVENTS[event["name"]],
                    "content": _json_or_text(data.get("content", "")),
                }
            )
        elif event["name"] == "gen_ai.choice":
            message = _json_or_text(data.get("message"))
            reply = (
                message if isinstance(message, dict) else {"role": "assistant", "content": message}
            )
    if not prompt and "gen_ai.input.messages" in attrs:
        loaded = _json_or_text(attrs["gen_ai.input.messages"])
        prompt = loaded if isinstance(loaded, list) else []
    if reply is None and "gen_ai.output.messages" in attrs:
        loaded = _json_or_text(attrs["gen_ai.output.messages"])
        if isinstance(loaded, list) and loaded:
            reply = (
                loaded[0]
                if isinstance(loaded[0], dict)
                else {"role": "assistant", "content": loaded[0]}
            )
    return prompt, reply


def build_case(
    document: dict[str, Any], trace_id: str, redactor: Redactor | None = None
) -> tuple[Cassette, list[str]]:
    spans = spans_of(document, trace_id)
    if not spans:
        raise OtlpError(f"trace {trace_id} was not found in the file")
    redact = redactor or Redactor()
    cassette = Cassette(
        meta={
            "imported": {
                "from": "otlp",
                "traceId": trace_id,
                "note": "request keys are approximate; record the case again for exact replay",
            }
        }
    )
    tool_names: list[str] = []
    for span in spans:
        attrs = attributes(span.get("attributes"))
        if attrs.get("gen_ai.operation.name") == "execute_tool" or "gen_ai.tool.name" in attrs:
            name = str(attrs.get("gen_ai.tool.name", span.get("name", "tool")))
            tool_names.append(name)
            args = _json_or_text(attrs.get("gen_ai.tool.call.arguments", {}))
            cassette.tools.append(
                redact(
                    {
                        "seq": len(tool_names),
                        "tool": name,
                        "args": jsonable(args),
                        "result": jsonable(_json_or_text(attrs.get("gen_ai.tool.call.result"))),
                    }
                )
            )
        elif "gen_ai.request.model" in attrs:
            provider = PROVIDERS.get(
                str(attrs.get("gen_ai.provider.name") or attrs.get("gen_ai.system", "")),
                "openai-chat",
            )
            prompt, reply = messages_of(span, attrs)
            request = redact({"model": attrs["gen_ai.request.model"], "messages": prompt})
            usage = {
                k: attrs[f"gen_ai.usage.{k}_tokens"]
                for k in ("input", "output")
                if f"gen_ai.usage.{k}_tokens" in attrs
            }
            text = (reply or {}).get("content", "")
            body = (
                {"content": [{"type": "text", "text": text}]}
                if provider == "anthropic"
                else {
                    "choices": [
                        {"index": 0, "message": reply or {"role": "assistant", "content": ""}}
                    ]
                }
            )
            entry: dict[str, Any] = {
                "key": key_for(provider, request),
                "provider": provider,
                "request": request,
                "response": redact(
                    {"status": 200, "headers": {"content-type": "application/json"}, "body": body}
                ),
                "imported": True,
            }
            if usage:
                entry["usage"] = usage
            cassette.llm.append(entry)
    if not cassette.llm and not cassette.tools:
        raise OtlpError(f"trace {trace_id} has no gen_ai spans")
    return cassette, tool_names


def stub_for(name: str, tool_names: list[str]) -> str:
    function = re.sub(r"\W+", "_", name).strip("_")
    expected = json.dumps(tool_names)
    return (
        f'"""Scaffold imported from an OpenTelemetry trace. Call your agent, then run: pytest."""\n\n\n'
        f"def test_{function}(agent_case):\n"
        f"    # TODO: run your agent here with the same input as the trace\n"
        f"    agent_case.expect_tools({expected})\n"
    )


def import_trace(
    path: Path, trace_id: str, name: str, cases_dir: Path, stub_dir: Path | None
) -> tuple[Path, Path | None]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OtlpError(f"cannot read {path}: {exc}") from exc
    cassette, tool_names = build_case(document, trace_id)
    target = cases_dir / name
    save(target, cassette)
    stub_path = None
    if stub_dir is not None:
        stub_dir.mkdir(parents=True, exist_ok=True)
        stub_path = stub_dir / ("test_" + re.sub(r"\W+", "_", name).strip("_") + ".py")
        stub_path.write_text(stub_for(name, tool_names), encoding="utf-8")
    return target, stub_path
