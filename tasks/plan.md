# Implementation Plan: Agent Web Tools

## Overview

Deliver the capability map in `AGENT_CAPABILITY_MAP.md` as bounded vertical slices, starting with tool execution and web search, then browser control, approvals, and inline screenshots.

## Architecture Decisions

- Use Ollama's native `/api/chat` tool-call format; the server owns all tool definitions and execution.
- Keep tool permission default-deny and validate again in backend, regardless of UI state.
- Use Brave Search with a server-only environment key; browser navigation requires configured hosts.
- Use ephemeral browser contexts and require confirmation for consequential actions.
- Keep screenshots in existing assistant message metadata with strict limits; no schema migration unless existing metadata proves insufficient.

## Task List

### Phase 1: Tool Runtime
- Task 1: Define and validate the Agent tool registry and settings.
- Task 2: Add bounded Ollama tool-call orchestration and streamed activity.

### Checkpoint: Tool Runtime
- Confirm default-deny permissions, cancellation, and existing chat behavior.

### Phase 2: Web Search
- Task 3: Add the Brave Search adapter and `web_search` tool.

### Checkpoint: Search
- Verify citations, limits, missing-key and provider-error behavior.

### Phase 3: Browser and Screenshots
- Task 4: Add isolated, host-restricted browser navigation and inspection.
- Task 5: Add semantic interactions and per-action approval for consequential actions.
- Task 6: Return and persist screenshots inline in assistant responses.

### Checkpoint: Complete
- Run focused and full tests; manually verify search, browser restrictions, approval, screenshot delivery, and saved history.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Prompt injection from pages or search results | High | Treat tool output as untrusted data; permissions and approvals enforced in code |
| Server-side request forgery through browser navigation | High | Empty-by-default host allowlist, HTTP(S)-only validation, DNS/private-address checks, and redirect revalidation |
| Runaway or excessive model tool calls | Medium | Cap rounds, calls, durations, and result sizes; preserve cancellation |
| Browser binaries/dependencies missing in production | Medium | Install reproducibly in setup; report unavailable status explicitly |
| Screenshot metadata growth | Medium | Bound image dimensions and encoded size; use existing retention/deletion behavior |

## Open Questions

- Defaults are recorded in the capability map and spec; revise if product requirements change.
