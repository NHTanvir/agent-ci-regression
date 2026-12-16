"""Record or replay LLM calls at the HTTP transport layer.

Both `httpx` and `httpx2` are patched when installed: the current OpenAI and Anthropic SDKs use `httpx2`.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

from .drift import NoRecordedRequest, explain_miss
from .fingerprint import detect_provider, key_for, normalize
from .redact import clean_headers

if TYPE_CHECKING:
    from .case import AgentCase

BACKEND_NAMES = ("httpx", "httpx2")


@dataclass
class Backend:
    """One HTTP library and the original methods it had before we patched it."""

    name: str
    module: ModuleType
    sync_original: Any
    async_original: Any

    def stream(self, events: list[str]) -> Any:
        sync_base: Any = self.module.SyncByteStream
        async_base: Any = self.module.AsyncByteStream

        class EventStream(sync_base, async_base):  # type: ignore[misc]
            def __iter__(self) -> Iterator[bytes]:
                for event in events:
                    yield f"{event}\n\n".encode()

            async def __aiter__(self) -> AsyncIterator[bytes]:
                for event in events:
                    yield f"{event}\n\n".encode()

        return EventStream()


def load_backends() -> list[Backend]:
    found = []
    for name in BACKEND_NAMES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        found.append(
            Backend(
                name,
                module,
                module.HTTPTransport.handle_request,
                module.AsyncHTTPTransport.handle_async_request,
            )
        )
    return found


BACKENDS: list[Backend] = load_backends()


def backend_named(name: str) -> Backend:
    for backend in BACKENDS:
        if backend.name == name:
            return backend
    raise ImportError(f"{name} is not installed; install it or use the other HTTP backend")


def backend_of(request: Any) -> Backend:
    root = type(request).__module__.split(".")[0]
    return backend_named(root)


def extract_usage(provider: str, body: Any, events: list[str] | None = None) -> dict[str, int]:
    """Token counts from a response body, or from the last event that carries them."""
    candidates: list[Any] = [body] if body is not None else []
    for event in events or []:
        for line in event.splitlines():
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                try:
                    candidates.append(json.loads(line[5:]))
                except json.JSONDecodeError:
                    continue
    usage: dict[str, int] = {}
    for item in candidates:
        found = item.get("usage") if isinstance(item, dict) else None
        found = found or (
            item.get("message", {}).get("usage")
            if isinstance(item, dict) and isinstance(item.get("message"), dict)
            else None
        )
        found = found or (
            item.get("response", {}).get("usage")
            if isinstance(item, dict) and isinstance(item.get("response"), dict)
            else None
        )
        if isinstance(found, dict):
            for src, dst in (
                ("input_tokens", "input"),
                ("prompt_tokens", "input"),
                ("output_tokens", "output"),
                ("completion_tokens", "output"),
            ):
                if isinstance(found.get(src), int):
                    usage[dst] = found[src]
    return usage


def _prepare(case: AgentCase, request: Any) -> tuple[str, dict[str, Any], str] | None:
    provider = detect_provider(str(request.url))
    if provider is None:
        return None
    try:
        body = json.loads(request.content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(body, dict):
        return None
    normalized = case.redactor(normalize(body))
    return provider, normalized, key_for(provider, normalized)


def _replay(case: AgentCase, request: Any) -> Any:
    prepared = _prepare(case, request)
    if prepared is None:
        raise NoRecordedRequest(
            f"replay blocked a non-LLM HTTP request to {request.url}. Wrap that call in @agent_ci_regression.tool so its result is recorded."
        )
    _, normalized, key = prepared
    entry = case.next_llm(key)
    if entry is None:
        raise NoRecordedRequest(explain_miss(normalized, case.recorded_llm(), str(request.url)))
    response = entry.get("response") or entry["stream"]
    headers = response.get("headers", {})
    case.note_llm(entry)
    build = backend_of(request).module.Response
    if "events" in response:
        return build(
            response["status"],
            headers=headers,
            stream=backend_of(request).stream(response["events"]),
        )
    if "body" in response:
        return build(
            response["status"], headers=headers, content=json.dumps(response["body"]).encode()
        )
    return build(response["status"], headers=headers, content=response.get("text", "").encode())


def _entry(
    case: AgentCase,
    request: Any,
    response: Any,
    prepared: tuple[str, dict[str, Any], str],
) -> None:
    provider, normalized, key = prepared
    headers = clean_headers(dict(response.headers))
    content_type = response.headers.get("content-type", "")
    record: dict[str, Any] = {"status": response.status_code, "headers": headers}
    events: list[str] | None = None
    body: Any = None
    if content_type.startswith("text/event-stream"):
        events = [e for e in response.text.replace("\r\n", "\n").split("\n\n") if e.strip()]
        record["events"] = events
    else:
        try:
            body = response.json()
            record["body"] = body
        except ValueError:
            record["text"] = response.text
    entry = {
        "key": key,
        "provider": provider,
        "request": normalized,
        "response": case.redactor(record),
    }
    usage = extract_usage(provider, body, events)
    if usage:
        entry["usage"] = usage
    case.add_llm(entry)


def handle_sync(case: AgentCase, request: Any, send: Callable[[Any], Any]) -> Any:
    if case.mode == "replay":
        return _replay(case, request)
    prepared = _prepare(case, request)
    response = send(request)
    if prepared is not None:
        response.read()
        _entry(case, request, response, prepared)
    return response


async def handle_async(
    case: AgentCase,
    request: Any,
    send: Callable[[Any], Awaitable[Any]],
) -> Any:
    if case.mode == "replay":
        return _replay(case, request)
    prepared = _prepare(case, request)
    response = await send(request)
    if prepared is not None:
        await response.aread()
        _entry(case, request, response, prepared)
    return response


def case_transport(case: AgentCase, backend_name: str = "httpx") -> Any:
    """For a client you build yourself: httpx.Client(transport=case_transport(case))."""
    backend = backend_named(backend_name)
    module = backend.module
    base: Any = module.BaseTransport

    class CaseTransport(base):  # type: ignore[misc]
        def __init__(self) -> None:
            self._real = module.HTTPTransport()

        def handle_request(self, request: Any) -> Any:
            return handle_sync(case, request, lambda r: backend.sync_original(self._real, r))

    return CaseTransport()


def async_case_transport(case: AgentCase, backend_name: str = "httpx") -> Any:
    backend = backend_named(backend_name)
    module = backend.module
    base: Any = module.AsyncBaseTransport

    class AsyncCaseTransport(base):  # type: ignore[misc]
        def __init__(self) -> None:
            self._real = module.AsyncHTTPTransport()

        async def handle_async_request(self, request: Any) -> Any:
            return await handle_async(
                case, request, lambda r: backend.async_original(self._real, r)
            )

    return AsyncCaseTransport()


_active: list[AgentCase] = []


def install(case: AgentCase) -> None:
    """Intercept every client of every installed HTTP backend while the case is active."""
    _active.append(case)
    if len(_active) != 1:
        return
    for backend in BACKENDS:

        def sync(self: Any, request: Any, backend: Backend = backend) -> Any:
            return handle_sync(_active[-1], request, lambda r: backend.sync_original(self, r))

        async def asynchronous(self: Any, request: Any, backend: Backend = backend) -> Any:
            return await handle_async(
                _active[-1], request, lambda r: backend.async_original(self, r)
            )

        backend.module.HTTPTransport.handle_request = sync
        backend.module.AsyncHTTPTransport.handle_async_request = asynchronous


def uninstall(case: AgentCase) -> None:
    if case in _active:
        _active.remove(case)
    if not _active:
        for backend in BACKENDS:
            backend.module.HTTPTransport.handle_request = backend.sync_original
            backend.module.AsyncHTTPTransport.handle_async_request = backend.async_original
