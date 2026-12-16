# agent-ci-regression vs Tracely

| | agent-ci-regression | [Tracely](https://github.com/Jwuthri/Tracely-ai) |
|---|---|---|
| Shape | pytest plugin + CLI | platform (API, worker, UI, Postgres, ClickHouse, Redis, MinIO) |
| Cases live in | JSONL files in your repo | the platform database and UI |
| Needs to run | nothing in CI but pytest | the stack, to ingest, cluster and promote |
| Assertions | deterministic (tools, output, schema, call and token limits) | evaluators, including model graders |
| Failure clustering, live grading, dashboards, alerts | no | yes |
| Fail-to-pass gate | `agent-ci verify --base` (git worktree) | `tracely gate` |
| Production traces | `import-otlp` from a collector file export | ingests OTLP continuously |

Use agent-ci-regression for reviewable regression tests next to the agent code. Use Tracely when you want to grade live traffic and see failures clustered, and you can run its stack. They can be combined: export a promoted case's trace and import it here.
