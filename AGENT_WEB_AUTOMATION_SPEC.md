# Spec: Agent Web Tools and Browser Automation

## Objective

Allow a personal Agent to use explicitly granted tools to search the web, inspect and interact with browser pages, and return screenshots inline in its response. The Agent must remain useful without tools, and no model-generated request may grant itself permissions.

## Tech Stack

- Python 3.12, Flask, SQLite, `requests`, and the existing Ollama `/api/chat` integration.
- Playwright Python for isolated headless browser contexts.
- Existing inline HTML/CSS/JavaScript in `panel/templates/index.html`.
- Brave Search API, configured by `BRAVE_SEARCH_API_KEY`; do not store the key in the database or expose it to the browser.
- Browser access is disabled until `AGENT_BROWSER_ALLOWED_HOSTS` is set to a comma-separated list of exact domain names (for example, `docs.example.com,example.org`).
- Browser traffic is HTTPS-only, and the isolated Playwright runtime uses a DNS-validating proxy that pins each public destination address.
- Production setup pins Playwright and installs its Chromium runtime and operating-system dependencies in `scripts/setup.sh`.

## Commands

- Focused tests: `python -m pytest tests/test_agent_platform.py`
- Full tests: `python -m pytest`
- Local panel: from `panel`, run `python app.py` with the existing environment configured.
- Browser installation and runtime requirements must be included in `scripts/setup.sh`; do not install dependencies ad hoc.

## Project Structure

- `panel/agent_platform/providers.py`: Ollama transport and structured tool-call parsing.
- `panel/agent_platform/inference.py`: model lifecycle and tool-capable streaming interface.
- `panel/agent_platform/blueprint.py`: tool registry, orchestration, permission checks, SSE, and persistence.
- `panel/agent_platform/`: bounded web-search and browser implementations.
- `panel/templates/index.html`: per-Agent tool settings, live tool activity, approvals, and inline screenshots.
- `tests/test_agent_platform.py`: unit and Flask integration coverage with mocked external services and local fixture pages.
- `scripts/setup.sh`: reproducible Playwright/runtime installation.

## Code Style

Keep tools server-owned, allowlisted, and schema-validated before execution:

```python
tool = TOOL_REGISTRY.get(call["name"])
if tool is None or call["name"] not in agent_allowed_tools:
    raise ToolExecutionError("Tool is not enabled for this agent")
arguments = tool.validate_arguments(call["arguments"])
result = tool.execute(arguments, request_context)
```

Follow existing Flask route, parameterized SQLite, explicit error, and browser DOM-safe rendering patterns. Do not execute model-produced code or JavaScript.

## Testing Strategy

- Unit tests for schema validation, tool grants, bounded orchestration, search response parsing, URL/DNS policy, and screenshot size/metadata.
- Flask integration tests for tool settings, SSE events, approval decisions, and persisted assistant screenshots.
- Browser tests use local fixture pages only; no external network is required in CI.
- Manually verify a real Ollama model with tool-call support and a configured Brave key.

## Boundaries

- **Always:** deny tools unless explicitly granted; validate every argument and external response; cap tool steps, durations, and payloads; use an ephemeral unauthenticated browser; treat page text as untrusted; keep API keys server-side; confirm consequential actions; provide source URLs for search claims.
- **Ask first:** changing the chosen search provider, persisting browser cookies/login state, broadening browser access beyond configured hosts, or enabling actions that submit, publish, purchase, or delete without per-action confirmation.
- **Never:** evaluate model/browser JavaScript, expose internal network services, include credentials or full chat history in web-search requests, or render untrusted HTML.

## Success Criteria

- An Agent with an enabled tool can request it, receive a validated result, and continue to a user-facing answer; a disabled or unknown tool is rejected server-side.
- Web search returns bounded results with source URLs and fails explicitly when its key is missing or the provider fails.
- Browser use is disabled until hosts are configured, cannot reach private/local/reserved destinations, and cannot perform consequential actions without confirmation.
- The Agent can capture a page screenshot and return it inline; the screenshot remains visible after reloading the saved conversation.
- Tool activity and approval state are understandable in the UI, and ordinary chats without enabled tools preserve existing behavior.
- Focused and full test suites pass.

## Open Questions

- Initial defaults selected because the user was unavailable: Brave Search API, configured-host-only browsing, ephemeral unauthenticated contexts, and confirmation before consequential actions.
- Provider-specific model compatibility is limited to Ollama for this implementation.
