# How do I test an AI agent in CI without API keys?

Record once on your machine, commit the cassette, replay in CI.

```
uv add --dev agent-ci-regression
pytest --agent-record tests/test_refund.py    # real keys, once
git add tests/agent_cases && git commit
pytest                                        # CI: no keys, no network, no spend
```

In replay mode every LLM call is answered from `llm.jsonl` and every `@agent_ci_regression.tool` function returns its recorded result, so the real tool does not run. Any other HTTP request is blocked, so a test can never silently reach the network.

CI never records: `--agent-record` is refused when `CI` or `GITHUB_ACTIONS` is set, unless you pass `--agent-record-in-ci`.

When the job finishes, the plugin writes a summary table to `$GITHUB_STEP_SUMMARY`.
