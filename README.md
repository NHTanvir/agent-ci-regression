# agent-ci-regression: regression tests for AI agents with recorded LLM and tool calls in pytest

Record an agent run once, replay it in CI for free, and fail the PR when the trajectory or output regresses. No platform, no API keys in CI, no judge model.

```
uv add --dev agent-ci-regression
pytest --agent-record tests/agent_cases/test_refund.py   # once, with real keys
pytest                                                   # CI: offline replay + assertions
```

## Use

```python
import agent_ci_regression as agent_ci


@agent_ci.tool  # records args + result, returns them on replay
def lookup_order(order_id: int) -> dict: ...


def test_refund(agent_case):
    run_agent("refund order 42")  # your agent, unchanged
    agent_case.expect_tools(["lookup_order", "refund"])  # subsequence by default
    agent_case.expect_no_tool("delete_*")
    agent_case.expect_output(answer, contains="refunded", json_schema=SCHEMA)
    agent_case.max_llm_calls(4)
    agent_case.max_tokens(6_000)  # from the usage recorded in the cassette
```

- `pytest --agent-record` runs the test with real calls and writes `tests/agent_cases/<test>/` **only if the test passes and redaction succeeded**.
- Plain `pytest` replays from those files. The network is not touched; any non-LLM HTTP request is blocked with a message telling you to wrap it in `@tool`.
- Recording is refused when `CI` / `GITHUB_ACTIONS` is set (it would spend money). Override with `--agent-record-in-ci`.

It intercepts the HTTP layer, so it works with the official OpenAI and Anthropic Python SDKs (sync, async and streaming; tested against openai 3.x and anthropic 2.x) and with any client built on `httpx` / `httpx2` that calls `/chat/completions`, `/responses` or `/messages`. Requests made with `requests`, `aiohttp` or other HTTP libraries are not intercepted. Both `httpx` and `httpx2` are patched when installed (current SDKs use `httpx2`).

## What is on disk

```
tests/agent_cases/test_refund/
  llm.jsonl     {"key":"sha256:…","provider":"openai-chat","request":{…redacted…},"response":{…},"usage":{"input":812,"output":143}}
  tools.jsonl   {"seq":3,"tool":"lookup_order","args":{…},"result":{…}}
  meta.json     {"schema":1,"recordedAt":"…","failToPass":{"base":"<sha>","verified":true}}
```

Review them in the same PR as the agent change. Streaming responses are stored as their server-sent events and replayed event by event. See [docs/cassette-format.md](docs/cassette-format.md).

## Safety

- `Authorization`, `x-api-key`, `api-key`, cookies and organisation headers are never stored.
- Request and response bodies, tool arguments and tool results are redacted (API keys, tokens, private keys, emails, Luhn-valid card numbers) before anything is written.
- If redaction raises, the recording aborts and nothing is written.
- `agent-ci check-cassettes` greps every case for the same patterns and fails CI if one slipped through.

Details: [How are API keys and PII kept out of cassettes?](docs/faq/keys-and-pii.md)

## Commands

```
agent-ci verify tests/test_refund.py::test_refund --base origin/main [--case test_refund --write]
agent-ci import-otlp trace.json --trace-id <id> --name from-prod --stub-dir tests
agent-ci check-cassettes tests/agent_cases
```

`verify` runs the case on the base commit in a throwaway git worktree (it must fail) and on HEAD (it must pass). Exit codes: 0 holds, 1 broken, 2 usage.

## FAQ

- [How do I test an AI agent in CI without API keys?](docs/faq/test-agent-in-ci.md)
- [How do I assert which tools my agent called?](docs/faq/assert-tool-calls.md)
- [Why did replay fail with "no recorded request matches"?](docs/faq/no-recorded-request.md)
- [How do I turn a production trace into a regression test?](docs/faq/trace-to-test.md)
- [How are API keys and PII kept out of cassettes?](docs/faq/keys-and-pii.md)
- [agent-ci-regression vs Tracely](docs/vs-tracely.md)

## Not included

A hosted platform, dashboards, live grading, failure clustering, LLM-as-judge scoring, multi-language SDKs, and trace ingestion servers.

MIT licensed.
