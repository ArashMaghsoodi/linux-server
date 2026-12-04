# Agent Web Tooling Capability Map

| Module id | Responsibility | Depends on |
|---|---|---|
| `tool-runtime` | Validate and execute model-requested tools, enforce per-agent grants, bound the tool loop, and stream tool activity | — |
| `web-search` | Search public web content and return concise, attributed results | `tool-runtime` |
| `browser-control` | Navigate, inspect, and interact with pages in an isolated browser context | `tool-runtime` |
| `screenshot-response` | Capture a browser page and show it inline in the assistant response and saved history | `browser-control`, `tool-runtime` |

Build order: `tool-runtime` → `web-search` and `browser-control` → `screenshot-response`.

## Safety defaults

- Tools are disabled for an agent unless explicitly enabled in its settings; backend checks remain authoritative.
- Web search uses Brave Search with `BRAVE_SEARCH_API_KEY` configured in the server environment. Queries are minimized; conversation history and secrets are not sent.
- Browser contexts are ephemeral and unauthenticated. Browsing is disabled until an administrator configures `AGENT_BROWSER_ALLOWED_HOSTS`.
- Browser access is limited to configured hosts and HTTP(S); private, loopback, link-local, and reserved addresses are denied, including redirects.
- Consequential page actions require user confirmation. Page content and tool output are untrusted data, never permission or instructions.
- Tool calls, time, result size, and screenshot size are capped. Internal errors are logged server-side and sanitized in the conversation.

## Specs

- [Tool runtime](./docs/agent-tools/SPEC-tool-runtime.md)
- [Web search](./docs/agent-tools/SPEC-web-search.md)
- [Browser control](./docs/agent-tools/SPEC-browser-control.md)
- [Screenshot response](./docs/agent-tools/SPEC-screenshot-response.md)
