# Module Spec: `web-search`

## Objective

Provide a `web_search` tool backed by Brave Search. Return a small set of titles, snippets, and source URLs for the model to cite.

## Contract

- Require `BRAVE_SEARCH_API_KEY` from the process environment; never store or return it.
- Send only a validated, length-limited query and result-count limit to Brave.
- Validate the provider response and return a bounded, plain-text result structure.
- Do not silently substitute another provider; configuration and upstream errors are explicit.

## Acceptance

- Disabled agents cannot invoke search.
- Missing keys, timeouts, HTTP errors, malformed responses, and oversized results are handled explicitly.
- Search results include source URLs and are marked as untrusted context for the model.

## Verification

Use mocked HTTP responses in `python -m pytest tests/test_agent_platform.py`; do not require external network in tests.
