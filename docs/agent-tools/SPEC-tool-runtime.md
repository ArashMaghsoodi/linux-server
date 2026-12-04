# Module Spec: `tool-runtime`

## Objective

Add a bounded Ollama tool-call loop for Agent chats, with server-owned schemas, explicit per-agent grants, streamed activity, and safe handling of tool results.

## Contract

- The model receives only tools listed in the fixed registry and enabled for that Agent.
- Tool arguments are parsed as JSON objects and validated against each tool's schema before dispatch.
- The runtime permits at most five tool rounds and five calls per round. It stops on cancellation, deadline, invalid calls, or exhaustion.
- SSE adds bounded `tool_start` and `tool_result` events; raw secrets and stack traces are never emitted.
- Tool errors are explicit, sanitized results; existing thinking/content events remain compatible.

## Acceptance

- Unknown, malformed, or ungranted tool calls never execute.
- Tool results are appended as Ollama `role: tool` messages and the model can produce a final answer.
- Cancellation and limits stop execution without persisting an incomplete assistant answer as success.
- Agents default to no tools; existing conversations work unchanged.

## Verification

Run `python -m pytest tests/test_agent_platform.py`, then `python -m pytest`.
