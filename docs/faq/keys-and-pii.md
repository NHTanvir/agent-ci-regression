# How are API keys and PII kept out of cassettes?

1. **Headers.** `Authorization`, `x-api-key`, `api-key`, `proxy-authorization`, cookies and organisation headers are never stored. Only `content-type` is kept from responses.
2. **Bodies.** Before anything is written, every string in the request, response, tool arguments and tool results is scanned for Anthropic, OpenAI, AWS, GitHub, Slack and Google keys, bearer tokens, private keys, email addresses and Luhn-valid card numbers. Matches become `[REDACTED:<kind>]`.
3. **Fail closed.** If redaction raises, `RedactionError` aborts the recording and nothing is written. A failing test never writes a cassette either.
4. **Check in CI.** `agent-ci check-cassettes tests/agent_cases` scans every file again and exits 1 if a pattern is still present.

Redaction is pattern based. Names, addresses and free-form secrets are not detected. Read new cassettes in review.
