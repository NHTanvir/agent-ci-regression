# Why did replay fail with "no recorded request matches this call"?

Your agent sent an LLM request that is not in `llm.jsonl`. The message shows a unified diff against the closest recorded request:

```
--- recorded
+++ this run
@@ -3,5 +3,5 @@
-      "content": "You are a support agent."
+      "content": "You are a pirate."
```

- Intended change (new prompt, model, tools)? Record the case again: `pytest --agent-record`.
- Not intended? The diff is the regression. Fix the code.

Related messages:

- `this exact request was recorded N time(s) and every recording was already replayed`: the agent loops more often than when recorded.
- `replay blocked a non-LLM HTTP request`: wrap that call in `@agent_ci_regression.tool`.
- `no recorded case in …`: the case was never recorded.
