from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent_ci_regression import cassette
from agent_ci_regression.case import AgentCase
from agent_ci_regression.drift import NoRecordedRequest
from agent_ci_regression.expect import ExpectationError, schema_errors
from agent_ci_regression.fingerprint import detect_provider, key_for, normalize
from agent_ci_regression.redact import RedactionError, Redactor, luhn, redact, redact_text
from tests.conftest import recorded, replayed
from tests.sample_agent import KEY, REAL_CALLS, FakeProvider, run_agent


def record_run(provider: FakeProvider, cases: Path, name: str = "refund") -> str:
    case = recorded(cases, name)
    with case.activate():
        answer = run_agent(provider.url)
    case.commit()
    return answer


def test_fingerprint_stable_and_ignores_volatile_fields() -> None:
    a = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0,
        "metadata": {"user_id": "1"},
        "user": "a",
    }
    b = {
        "temperature": 0,
        "user": "b",
        "messages": [{"content": "hi", "role": "user"}],
        "model": "m",
        "metadata": {"user_id": "2"},
        "stream_options": {"x": 1},
    }
    assert key_for("openai-chat", normalize(a)) == key_for("openai-chat", normalize(b))
    assert key_for("openai-chat", normalize(a)).startswith("sha256:")
    changed = {**a, "temperature": 1}
    assert key_for("openai-chat", normalize(a)) != key_for("openai-chat", normalize(changed))
    assert key_for("openai-chat", normalize(a)) != key_for("anthropic", normalize(a))
    assert normalize({"model": "m", "instructions": "be brief", "input": "hi"}) == {
        "model": "m",
        "system": "be brief",
        "messages": "hi",
    }


@pytest.mark.parametrize(
    ("url", "provider"),
    [
        ("https://api.openai.com/v1/chat/completions", "openai-chat"),
        ("https://x.test/v1/responses", "openai-responses"),
        ("https://api.anthropic.com/v1/messages", "anthropic"),
        ("https://x.test/v1/embeddings", None),
        ("http://localhost:11434/v1/chat/completions/", "openai-chat"),
    ],
)
def test_provider_detection(url: str, provider: str | None) -> None:
    assert detect_provider(url) == provider


def test_record_then_replay_offline_sync_async(provider: FakeProvider, cases: Path) -> None:
    answer = record_run(provider, cases)
    assert answer == "Refunded 19.5 for order 42." and REAL_CALLS == ["lookup_order", "refund"]
    sent = len(provider.requests)
    assert sent == 3
    url = provider.url
    provider.stop()  # nothing is listening now: replay must not touch the network
    REAL_CALLS.clear()
    case = replayed(cases)
    with case.activate():
        assert run_agent(url) == answer
    assert REAL_CALLS == [], "replay must not run the real tools"
    assert case.tool_names == ["lookup_order", "refund"] and len(case.llm_calls) == 3
    again = replayed(cases)

    async def go() -> str:
        async with again.async_client() as client:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": "You are a support agent."},
                {"role": "user", "content": "refund order 42"},
            ]
            reply = await client.post(
                f"{url}/v1/chat/completions",
                json={"model": "fake-1", "messages": messages, "temperature": 0},
                headers={"Authorization": f"Bearer {KEY}"},
            )
            return str(reply.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"])

    assert asyncio.run(go()) == "lookup_order"


def test_async_recording_through_the_patched_transport(provider: FakeProvider, cases: Path) -> None:
    case = recorded(cases, "async-case")

    async def go() -> int:
        async with httpx.AsyncClient() as client:
            reply = await client.post(
                f"{provider.url}/v1/messages",
                json={
                    "model": "claude-x",
                    "max_tokens": 10,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                headers={"x-api-key": KEY},
            )
            return reply.status_code

    with case.activate():
        assert asyncio.run(go()) == 200
    case.commit()
    saved = cassette.load(cases / "async-case")
    assert saved.llm[0]["provider"] == "anthropic" and saved.llm[0]["usage"] == {
        "input": 7,
        "output": 3,
    }
    provider.stop()
    again = replayed(cases, "async-case")
    with again.activate():
        assert asyncio.run(go()) == 200


def test_sse_stream_replayed_chunk_by_chunk(provider: FakeProvider, cases: Path) -> None:
    body = {"model": "fake-1", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    case = recorded(cases, "stream")
    with (
        case.activate(),
        httpx.Client() as client,
        client.stream("POST", f"{provider.url}/v1/chat/completions", json=body) as live,
    ):
        live_text = live.read().decode()
    case.commit()
    saved = cassette.load(cases / "stream")
    events = saved.llm[0]["response"]["events"]
    assert (
        len(events) == 5
        and events[-1] == "data: [DONE]"
        and saved.llm[0]["usage"] == {"input": 6, "output": 3}
    )
    url = provider.url
    provider.stop()
    again = replayed(cases, "stream")
    with (
        again.activate(),
        httpx.Client() as client,
        client.stream("POST", f"{url}/v1/chat/completions", json=body) as replay,
    ):
        chunks = list(replay.iter_raw())
        assert replay.headers["content-type"] == "text/event-stream"
    assert [c.decode().strip() for c in chunks] == events
    assert "".join(c.decode() for c in chunks) == live_text


def test_auth_headers_never_written(provider: FakeProvider, cases: Path) -> None:
    record_run(provider, cases)
    seen = provider.requests[0]["headers"]
    assert (
        seen["Authorization"] == f"Bearer {KEY}" and seen["x-api-key"] == KEY
    )  # the real call did carry them
    for path in (cases / "refund").iterdir():
        text = path.read_text().lower()
        assert (
            KEY not in text
            and "bearer" not in text
            and "x-api-key" not in text
            and "set-cookie" not in text
            and "secret-cookie" not in text
        )


def test_redactor_error_aborts_recording(provider: FakeProvider, cases: Path) -> None:
    def broken(value: Any) -> Any:
        raise RuntimeError("regex engine exploded")

    case = AgentCase("refund", cases / "refund", "record", Redactor(broken))
    with pytest.raises(RedactionError, match="nothing was written"), case.activate():
        run_agent(provider.url)
    assert not (cases / "refund").exists() and not list(cases.glob("*")) if cases.exists() else True


def test_pii_and_keys_are_redacted_in_tool_results_and_requests(
    provider: FakeProvider, cases: Path
) -> None:
    record_run(provider, cases)
    tools = (cases / "refund" / "tools.jsonl").read_text()
    assert "buyer@example.com" not in tools and "[REDACTED:email]" in tools
    assert '"order_id": 42' in tools


def test_no_api_key_patterns_in_any_cassette(provider: FakeProvider, cases: Path) -> None:
    record_run(provider, cases)
    record_run(provider, cases, "second")
    from agent_ci_regression.scan import scan_cassettes

    assert scan_cassettes(cases) == []
    (cases / "refund" / "llm.jsonl").write_text('{"leak": "sk\x2dant-api03-abcdefghijklmnop"}\n')
    findings = scan_cassettes(cases)
    assert [(f.case, f.kind) for f in findings] == [("refund", "anthropic-key")]


def test_unmatched_request_shows_diff(provider: FakeProvider, cases: Path) -> None:
    record_run(provider, cases)
    url = provider.url
    case = replayed(cases)
    with pytest.raises(NoRecordedRequest) as raised, case.activate():
        run_agent(url, system="You are a pirate.")
    message = str(raised.value)
    assert "no recorded request matches this call" in message
    assert (
        '-      "content": "You are a support agent."' in message
        and '+      "content": "You are a pirate."' in message
    )
    assert "record the case again with --agent-record" in message
    assert "--- recorded" in message and "+++ this run" in message


def test_replay_blocks_non_llm_requests_and_unknown_cases(
    provider: FakeProvider, cases: Path
) -> None:
    record_run(provider, cases)
    case = replayed(cases)
    with pytest.raises(NoRecordedRequest, match="non-LLM HTTP request"), case.activate():
        httpx.get(f"{provider.url}/health")
    with pytest.raises(cassette.CassetteError, match="no recorded case"):
        replayed(cases, "never-recorded")


def test_identical_requests_replay_in_recorded_order(cases: Path) -> None:
    case = AgentCase("loop", cases / "loop", "record")
    request = {"model": "m", "messages": [{"role": "user", "content": "again"}]}
    key = key_for("openai-chat", normalize(request))
    for n in (1, 2):
        case.add_llm(
            {
                "key": key,
                "provider": "openai-chat",
                "request": normalize(request),
                "response": {"status": 200, "headers": {}, "body": {"n": n}},
            }
        )
    case.commit()
    replay = replayed(cases, "loop")
    assert [replay.next_llm(key)["response"]["body"]["n"] for _ in range(2)] == [1, 2]  # type: ignore[index]
    assert replay.next_llm(key) is None


def test_tool_arguments_must_match_the_recording(provider: FakeProvider, cases: Path) -> None:
    from tests.sample_agent import lookup_order, refund

    record_run(provider, cases)
    case = replayed(cases)
    with case.activate():
        assert lookup_order(42)["status"] == "delivered"
        with pytest.raises(NoRecordedRequest, match="different arguments than recorded"):
            refund(order_id=42, amount=99.0)
        with pytest.raises(NoRecordedRequest, match="more often than the recording"):
            lookup_order(42)


def test_tools_run_normally_outside_a_case() -> None:
    from tests.sample_agent import lookup_order

    REAL_CALLS.clear()
    assert lookup_order(7)["order_id"] == 7 and REAL_CALLS == ["lookup_order"]


def test_expect_tools_subsequence_and_forbidden(provider: FakeProvider, cases: Path) -> None:
    record_run(provider, cases)
    case = replayed(cases)
    with case.activate():
        run_agent(provider.url)
    case.expect_tools(["lookup_order", "refund"])
    case.expect_tools(["refund"])
    case.expect_tools(["lookup_order", "refund"], order="exact")
    case.expect_tools(["refund", "lookup_order"], order="any")
    case.expect_no_tool("delete_*")
    with pytest.raises(ExpectationError, match="in this order"):
        case.expect_tools(["refund", "lookup_order"])
    with pytest.raises(ExpectationError, match="forbidden pattern 'refund'"):
        case.expect_no_tool("refund")
    with pytest.raises(ExpectationError, match="exactly"):
        case.expect_tools(["lookup_order"], order="exact")
    with pytest.raises(ValueError, match="order must be"):
        case.expect_tools(["x"], order="sideways")
    case.max_llm_calls(3)
    with pytest.raises(ExpectationError, match="made 3 LLM calls; the limit is 2"):
        case.max_llm_calls(2)
    assert case.tokens_used() == 45
    case.max_tokens(45)
    with pytest.raises(ExpectationError, match="used 45 tokens"):
        case.max_tokens(44)
    assert [ok for _, ok in case.assertions].count(False) == 5


def test_expect_output_json_schema_and_text() -> None:
    case = AgentCase("o", Path("unused"), "record")
    case.expect_output("Refunded 19.5", contains="Refunded", regex=r"\d+\.\d")
    schema = {
        "type": "object",
        "required": ["id", "tags"],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "integer", "minimum": 1},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
    }
    case.expect_output('{"id": 3, "tags": ["a"]}', json_schema=schema)
    with pytest.raises(ExpectationError) as raised:
        case.expect_output('{"id": 0, "tags": [1], "extra": true}', json_schema=schema)
    for part in (
        "$.id: 0 is below the minimum 1",
        "$.tags[0]: expected string, got int",
        "unexpected property 'extra'",
    ):
        assert part in str(raised.value)
    with pytest.raises(ExpectationError, match="not JSON"):
        case.expect_output("plain text", json_schema=schema)
    with pytest.raises(ExpectationError, match="does not contain"):
        case.expect_output("x", contains=["x", "y"])
    assert schema_errors(True, {"type": "integer"}) == ["$: expected integer, got bool"]
    assert schema_errors("c", {"enum": ["a", "b"]}) == ["$: 'c' is not one of ['a', 'b']"]


def test_redaction_patterns_and_luhn() -> None:
    text = "key sk\x2dant-api03-abcdefghijkl and AK\x49AABCDEFGHIJKLMNOP token ghp\x5fabcdefghijklmnopqrstuv mail a.b@x.co card 4242 4242 4242 4242 order 1234567890123"
    cleaned = redact_text(text)
    for kind in ("anthropic-key", "aws-key", "github-token", "email", "card"):
        assert f"[REDACTED:{kind}]" in cleaned
    assert "1234567890123" in cleaned and luhn("4242424242424242") and not luhn("4242424242424241")
    assert redact({"a": ["Bearer abcdefghijklmnopqrstuvwxyz"], "n": 5}) == {
        "a": ["[REDACTED:bearer]"],
        "n": 5,
    }


def test_cassette_is_written_atomically_and_versioned(cases: Path) -> None:
    case = AgentCase("c", cases / "c", "record")
    case.meta["failToPass"] = {"base": "abc", "verified": True}
    case.add_tool({"seq": 1, "tool": "t", "args": {}, "result": 1})
    case.commit()
    folder = cases / "c"
    assert sorted(p.name for p in folder.iterdir()) == ["llm.jsonl", "meta.json", "tools.jsonl"]
    meta = json.loads((folder / "meta.json").read_text())
    assert (
        meta["schema"] == 1
        and re.match(r"\d{4}-\d\d-\d\dT", meta["recordedAt"])
        and meta["failToPass"]["base"] == "abc"
    )
    assert not [p for p in cases.iterdir() if p.name.startswith(".")]
    again = AgentCase("c", folder, "record")
    again.add_tool({"seq": 1, "tool": "t", "args": {}, "result": 2})
    again.commit()
    assert (
        json.loads((folder / "meta.json").read_text())["failToPass"]["verified"] is True
    )  # kept on re-record
    (folder / "meta.json").write_text('{"schema": 99}')
    with pytest.raises(cassette.CassetteError, match="schema 99"):
        cassette.load(folder)
    with pytest.raises(ValueError, match="mode must be"):
        AgentCase("x", folder, "sideways")
