# Cassette format (schema 1)

One folder per case under `agent_ci_dir` (default `tests/agent_cases`).

| File | One line per | Fields |
|---|---|---|
| `llm.jsonl` | LLM request | `key`, `provider` (`openai-chat`, `openai-responses`, `anthropic`), `request`, `response`, `usage` (optional) |
| `tools.jsonl` | `@tool` call | `seq`, `tool`, `args`, `result` or `error` |
| `meta.json` | case | `schema`, `recordedAt`, optional `failToPass`, optional `imported` |

`response` is `{"status", "headers", "body"}` or `{"status", "headers", "events": [...]}` for server-sent events.

**Key.** SHA-256 of the provider plus the normalised request: model, system prompt (or `instructions`), messages (or `input`), tools and sampling parameters (`temperature`, `top_p`, `max_tokens`, `tool_choice`, `response_format`, `stream`, ...). `metadata`, `user`, `stream_options` and other per-call fields are ignored, so a changing request id does not break replay.

**Replay order.** Identical requests replay in the order they were recorded. A request made more often than recorded fails with "already replayed".

**Schema.** A case with a different `schema` fails with a message asking you to record it again.

**Writes** go to a temporary sibling folder and are swapped in, so a crash never leaves a half-written case. Re-recording keeps `failToPass`.
