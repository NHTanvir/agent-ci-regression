"""@tool: record a function's arguments and result, then return the recorded result on replay."""

from __future__ import annotations

import functools
import inspect
import json
from collections.abc import Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar

from .drift import NoRecordedRequest

if TYPE_CHECKING:
    from .case import AgentCase

F = TypeVar("F", bound=Callable[..., Any])
current_case: ContextVar[AgentCase | None] = ContextVar("agent_ci_case", default=None)


def jsonable(value: Any) -> Any:
    """Make a value JSON-safe: plain types stay, everything else becomes its repr."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return repr(value)


def _arguments(
    func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    bound = inspect.signature(func).bind(*args, **kwargs)
    return {k: jsonable(v) for k, v in bound.arguments.items()}


def _replayed(case: AgentCase, name: str, arguments: dict[str, Any]) -> Any:
    entry = case.next_tool(name)
    if entry is None:
        raise NoRecordedRequest(
            f"the agent called tool '{name}' more often than the recording did. Record the case again if that is intended."
        )
    wanted = case.redactor(arguments)
    if entry["args"] != wanted:
        raise NoRecordedRequest(
            f"tool '{name}' was called with different arguments than recorded.\nrecorded: {json.dumps(entry['args'], sort_keys=True)}\nthis run: {json.dumps(wanted, sort_keys=True)}"
        )
    case.note_tool(name)
    if "error" in entry:
        raise RuntimeError(entry["error"])
    return entry["result"]


def tool(func: F | None = None, *, name: str | None = None) -> Any:
    """Decorate a tool function. Outside a case it behaves exactly as before."""

    def wrap(inner: F) -> F:
        label = name or inner.__name__

        def around(
            args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> tuple[AgentCase | None, dict[str, Any]]:
            case = current_case.get()
            return case, (_arguments(inner, args, kwargs) if case else {})

        def record(
            case: AgentCase, arguments: dict[str, Any], result: Any = None, error: str | None = None
        ) -> None:
            entry: dict[str, Any] = {
                "seq": len(case.tool_entries()) + 1,
                "tool": label,
                "args": arguments,
            }
            entry["error" if error else "result"] = error if error else jsonable(result)
            case.add_tool(case.redactor(entry))
            case.note_tool(label)

        if inspect.iscoroutinefunction(inner):

            @functools.wraps(inner)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                case, arguments = around(args, kwargs)
                if case is None:
                    return await inner(*args, **kwargs)
                if case.mode == "replay":
                    return _replayed(case, label, arguments)
                try:
                    result = await inner(*args, **kwargs)
                except Exception as exc:
                    record(case, arguments, error=f"{type(exc).__name__}: {exc}")
                    raise
                record(case, arguments, result)
                return result

            return awrapper  # type: ignore[return-value]

        @functools.wraps(inner)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            case, arguments = around(args, kwargs)
            if case is None:
                return inner(*args, **kwargs)
            if case.mode == "replay":
                return _replayed(case, label, arguments)
            try:
                result = inner(*args, **kwargs)
            except Exception as exc:
                record(case, arguments, error=f"{type(exc).__name__}: {exc}")
                raise
            record(case, arguments, result)
            return result

        return wrapper  # type: ignore[return-value]

    return wrap(func) if func is not None else wrap
