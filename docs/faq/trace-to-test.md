# How do I turn a production trace into a regression test?

Export spans from your collector (the OTLP JSON file exporter), then:

```
agent-ci import-otlp traces.json --trace-id 4bf92f3577b34da6a3ce929d0e0e4736 --name from-prod --stub-dir tests
```

This reads OpenTelemetry GenAI spans (`gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.tool.name`, message events or `gen_ai.input.messages` / `gen_ai.output.messages`), redacts them, writes `tests/agent_cases/from-prod/` and a test stub with `expect_tools([...])` from the trace.

The import is a scaffold: request keys are approximate because traces do not carry every request field. Fill in the stub so it calls your agent, then run `pytest --agent-record` once to get an exact cassette. Imported entries are marked `"imported": true`.
