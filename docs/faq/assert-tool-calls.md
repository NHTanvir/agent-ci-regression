# How do I assert which tools my agent called?

Decorate each tool function with `@agent_ci_regression.tool`, then assert on the `agent_case` fixture.

```python
agent_case.expect_tools(["lookup_order", "refund"])  # in this order, other calls allowed between
agent_case.expect_tools(["lookup_order", "refund"], order="exact")  # nothing else
agent_case.expect_tools(["refund", "lookup_order"], order="any")  # any order
agent_case.expect_no_tool("delete_*")  # glob
```

Failures say what happened: `expected ['refund', 'lookup_order'] in this order (other calls may sit between them); the agent called ['lookup_order', 'refund']`.

In replay a tool called with different arguments than recorded raises `NoRecordedRequest` showing both argument sets, and a tool called more often than recorded fails too.
