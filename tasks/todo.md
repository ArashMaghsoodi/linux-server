# Agent Web Tools Tasks

## Phase 1: Tool Runtime

- [x] Task 1: Define and validate Agent tool permissions.
  - Acceptance: Only known tool IDs can be saved; new Agents default to no tools; Agent Settings exposes explicit tool grants.
  - Verify: Focused API/UI tests and full suite.
  - Files: `panel/agent_platform/blueprint.py`, `panel/templates/index.html`, `tests/test_agent_platform.py`.
  - Dependencies: None.
- [x] Task 2: Add bounded Ollama tool-call orchestration.
  - Acceptance: Valid granted calls execute, return results to Ollama, and stream activity; unknown/disabled calls are rejected; cancellation and round limits work.
  - Verify: Provider/orchestrator tests and streaming Flask tests.
  - Files: `panel/agent_platform/providers.py`, `panel/agent_platform/inference.py`, `panel/agent_platform/blueprint.py`, `tests/test_agent_platform.py`.
  - Dependencies: Task 1.

## Phase 2: Web Search

- [x] Task 3: Add Brave-backed web search.
  - Acceptance: Search output is bounded and attributed; missing key and provider failures are explicit; only enabled Agents can search.
  - Verify: Mocked provider tests and a manual search with an administrator-configured key.
  - Files: `panel/agent_platform/blueprint.py`, `panel/agent_platform/web_search.py`, `tests/test_agent_platform.py`, setup/environment documentation.
  - Dependencies: Task 2.

## Phase 3: Browser and Screenshots

- [x] Task 4: Add isolated, host-restricted browser navigation and inspection.
  - Acceptance: Browser is disabled without configured hosts; private/local destinations and redirects are blocked; contexts are ephemeral.
  - Verify: Local fixture page and URL/DNS policy tests.
  - Files: `panel/agent_platform/browser.py`, `panel/agent_platform/blueprint.py`, `scripts/setup.sh`, `tests/test_agent_platform.py`.
  - Dependencies: Task 2.
- [x] Task 5: Add semantic browser interactions and consequential-action approvals.
  - Acceptance: Click/fill operations use semantic locators; consequential actions pause for user approval; reject/cancel paths work.
  - Verify: Local fixture tests for approval, cancellation, and action rejection.
  - Files: `panel/agent_platform/browser.py`, `panel/agent_platform/blueprint.py`, `panel/templates/index.html`, `tests/test_agent_platform.py`.
  - Dependencies: Task 4.
- [x] Task 6: Deliver screenshots inline and persist them.
  - Acceptance: Browser screenshots render in assistant responses, survive reload, and are bounded/validated.
  - Verify: Screenshot metadata/API and template tests; manual local-browser check.
  - Files: `panel/agent_platform/blueprint.py`, `panel/templates/index.html`, `tests/test_agent_platform.py`.
  - Dependencies: Task 4.

## Checkpoint

- [x] `python -m pytest tests/test_agent_platform.py` and `python -m pytest` pass.
- [x] Chromium starts; the isolated page can be inspected and captured as a bounded screenshot.
- [x] URL/DNS restrictions, approval and cancellation, and persisted inline screenshots are covered by tests.

External browsing remains disabled until the administrator configures `AGENT_BROWSER_ALLOWED_HOSTS`; live navigation against an external host was not exercised.
