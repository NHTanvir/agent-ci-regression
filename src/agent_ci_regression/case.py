"""One agent case: its mode, what it recorded or replays, and the assertions made about the run."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import cassette as store
from .cassette import Cassette
from .expect import ExpectationError, forbidden_calls, output_problems, tools_match
from .redact import Redactor
from .tools import current_case


class AgentCase:
    def __init__(
        self, name: str, directory: Path, mode: str, redactor: Redactor | None = None
    ) -> None:
        if mode not in ("record", "replay"):
            raise ValueError("mode must be 'record' or 'replay'")
        self.name, self.directory, self.mode = name, directory, mode
        self.redactor = redactor or Redactor()
        self.cassette: Cassette = store.load(directory) if mode == "replay" else Cassette()
        self.meta: dict[str, Any] = {}
        self.llm_calls: list[dict[str, Any]] = []
        self.tool_names: list[str] = []
        self.assertions: list[tuple[str, bool]] = []
        self._llm_seen: Counter[str] = Counter()
        self._tool_seen: Counter[str] = Counter()

    # --- state used by the transport and the @tool decorator -------------------------------
    def recorded_llm(self) -> list[dict[str, Any]]:
        return self.cassette.llm

    def next_llm(self, key: str) -> dict[str, Any] | None:
        """The next recording for this request. Identical requests replay in the order they were recorded."""
        matches = [e for e in self.cassette.llm if e["key"] == key]
        index = self._llm_seen[key]
        self._llm_seen[key] += 1
        return matches[index] if index < len(matches) else None

    def next_tool(self, name: str) -> dict[str, Any] | None:
        matches = [e for e in self.cassette.tools if e["tool"] == name]
        index = self._tool_seen[name]
        self._tool_seen[name] += 1
        return matches[index] if index < len(matches) else None

    def tool_entries(self) -> list[dict[str, Any]]:
        return self.cassette.tools

    def add_llm(self, entry: dict[str, Any]) -> None:
        self.cassette.llm.append(entry)
        self.llm_calls.append(entry)

    def add_tool(self, entry: dict[str, Any]) -> None:
        self.cassette.tools.append(entry)

    def note_llm(self, entry: dict[str, Any]) -> None:
        self.llm_calls.append(entry)

    def note_tool(self, name: str) -> None:
        self.tool_names.append(name)

    # --- running ----------------------------------------------------------------------------
    @contextmanager
    def activate(self) -> Iterator[AgentCase]:
        """Route every httpx call and every @tool function through this case."""
        from . import transport

        token = current_case.set(self)
        transport.install(self)
        try:
            yield self
        finally:
            transport.uninstall(self)
            current_case.reset(token)

    def client(self, backend: str = "httpx", **kwargs: Any) -> Any:
        """An HTTP client wired to this case, for SDKs that take `http_client=`."""
        from .transport import backend_named, case_transport

        return backend_named(backend).module.Client(
            transport=case_transport(self, backend), **kwargs
        )

    def async_client(self, backend: str = "httpx", **kwargs: Any) -> Any:
        from .transport import async_case_transport, backend_named

        return backend_named(backend).module.AsyncClient(
            transport=async_case_transport(self, backend), **kwargs
        )

    def commit(self) -> None:
        """Write the recording. Only called after the test passed and every redaction succeeded."""
        if self.mode == "record":
            self.cassette.meta.update(self.meta)
            store.save(self.directory, self.cassette)

    # --- assertions -------------------------------------------------------------------------
    def _check(self, label: str, problem: str | None) -> None:
        self.assertions.append((label, problem is None))
        if problem:
            raise ExpectationError(f"{self.name}: {problem}")

    def expect_tools(self, names: list[str], order: str = "subsequence") -> None:
        self._check(f"tools {names}", tools_match(self.tool_names, names, order))

    def expect_no_tool(self, pattern: str) -> None:
        bad = forbidden_calls(self.tool_names, pattern)
        self._check(
            f"no tool {pattern}",
            f"the agent called {bad}, which matches the forbidden pattern '{pattern}'"
            if bad
            else None,
        )

    def expect_output(self, output: Any, **checks: Any) -> None:
        problems = output_problems(output, **checks)
        self._check("output", "; ".join(problems) if problems else None)

    def max_llm_calls(self, limit: int) -> None:
        count = len(self.llm_calls)
        self._check(
            f"at most {limit} LLM calls",
            f"the agent made {count} LLM calls; the limit is {limit}" if count > limit else None,
        )

    def tokens_used(self) -> int:
        return sum(sum(e.get("usage", {}).values()) for e in self.llm_calls)

    def max_tokens(self, limit: int) -> None:
        used = self.tokens_used()
        self._check(
            f"at most {limit} tokens",
            f"the run used {used} tokens (from recorded usage); the limit is {limit}"
            if used > limit
            else None,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "llm_calls": len(self.llm_calls),
            "tokens": self.tokens_used(),
            "tools": list(self.tool_names),
            "assertions": list(self.assertions),
        }
