"""The real OpenAI and Anthropic SDKs, and both HTTP backends, recorded and replayed offline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import anthropic
import openai
import pytest
from openai.types.chat import ChatCompletionMessageFunctionToolCall

from agent_ci_regression.drift import NoRecordedRequest
from agent_ci_regression.transport import BACKENDS, backend_named
from tests.conftest import recorded, replayed
from tests.sample_agent import KEY, FakeProvider

ANTHROPIC_KEY = "sk-ant-api03-abcdefghijklmnop"


def function_name(call: object) -> str:
    assert isinstance(call, ChatCompletionMessageFunctionToolCall)
    return call.function.name


def openai_client(url: str) -> openai.OpenAI:
    return openai.OpenAI(base_url=url + "/v1", api_key=KEY, max_retries=0)


def test_both_backends_are_patched() -> None:
    assert {b.name for b in BACKENDS} == {"httpx", "httpx2"}
    with pytest.raises(ImportError, match="not installed"):
        backend_named("requests")


def test_openai_sdk_record_and_offline_replay(provider: FakeProvider, cases: Path) -> None:
    case = recorded(cases, "oa")
    with case.activate():
        out = openai_client(provider.url).chat.completions.create(
            model="fake-1", messages=[{"role": "user", "content": "hello"}], temperature=0
        )
    case.commit()
    assert out.choices[0].message.tool_calls is not None and len(provider.requests) == 1
    url = provider.url
    provider.stop()
    again = replayed(cases, "oa")
    with again.activate():
        replay = openai_client(url).chat.completions.create(
            model="fake-1", messages=[{"role": "user", "content": "hello"}], temperature=0
        )
    assert replay.choices[0].message.tool_calls is not None
    assert function_name(replay.choices[0].message.tool_calls[0]) == "lookup_order"
    again.max_llm_calls(1)
    again.max_tokens(15)
    assert again.tokens_used() == 15


def test_openai_sdk_streaming_replay(provider: FakeProvider, cases: Path) -> None:
    def text(url: str, case_mode: str) -> str:
        case = (
            recorded(cases, "oa-stream") if case_mode == "record" else replayed(cases, "oa-stream")
        )
        with case.activate():
            stream = openai_client(url).chat.completions.create(
                model="fake-1", messages=[{"role": "user", "content": "hi"}], stream=True
            )
            joined = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
        case.commit()
        return joined

    live = text(provider.url, "record")
    url = provider.url
    provider.stop()
    assert text(url, "replay") == live == "Hello there"


def test_anthropic_sdk_record_and_offline_replay(provider: FakeProvider, cases: Path) -> None:
    def ask(url: str, case_mode: str) -> str:
        case = recorded(cases, "an") if case_mode == "record" else replayed(cases, "an")
        with case.activate():
            client = anthropic.Anthropic(base_url=url, api_key=ANTHROPIC_KEY, max_retries=0)
            message = client.messages.create(
                model="claude-x", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
            )
        case.commit()
        return str(message.content[0].text)  # type: ignore[union-attr]

    assert ask(provider.url, "record") == "hello"
    url = provider.url
    provider.stop()
    assert ask(url, "replay") == "hello"
    saved = (cases / "an" / "llm.jsonl").read_text()
    assert ANTHROPIC_KEY not in saved and json.loads(saved)["provider"] == "anthropic"


def test_async_sdks_through_httpx2(provider: FakeProvider, cases: Path) -> None:
    async def go(url: str, mode: str) -> str:
        case = recorded(cases, "async-oa") if mode == "record" else replayed(cases, "async-oa")
        with case.activate():
            client = openai.AsyncOpenAI(base_url=url + "/v1", api_key=KEY, max_retries=0)
            out = await client.chat.completions.create(
                model="fake-1", messages=[{"role": "user", "content": "go"}]
            )
        case.commit()
        calls = out.choices[0].message.tool_calls
        assert calls is not None
        return function_name(calls[0])

    assert asyncio.run(go(provider.url, "record")) == "lookup_order"
    url = provider.url
    provider.stop()
    assert asyncio.run(go(url, "replay")) == "lookup_order"


@pytest.mark.parametrize("backend", ["httpx", "httpx2"])
def test_case_client_for_each_backend(provider: FakeProvider, cases: Path, backend: str) -> None:
    body = {"model": "fake-1", "messages": [{"role": "user", "content": "x"}]}
    case = recorded(cases, f"client-{backend}")
    with case.client(backend) as client:
        assert client.post(provider.url + "/v1/chat/completions", json=body).status_code == 200
    case.commit()
    url = provider.url
    provider.stop()
    again = replayed(cases, f"client-{backend}")
    with again.client(backend) as client:
        assert client.post(url + "/v1/chat/completions", json=body).json()["model"] == "fake-1"

    with (
        pytest.raises(NoRecordedRequest, match="already replayed"),
        again.client(backend) as client,
    ):
        client.post(url + "/v1/chat/completions", json=body)
    fresh = replayed(cases, f"client-{backend}")

    async def go() -> int:
        async with fresh.async_client(backend) as aclient:
            return int((await aclient.post(url + "/v1/chat/completions", json=body)).status_code)

    assert asyncio.run(go()) == 200
