# Module Spec: `screenshot-response`

## Objective

Let an Agent capture its browser page when useful and include that image inline in its response and saved conversation history.

## Contract

- Capture only the current isolated browser page; return a bounded JPEG/PNG image.
- Persist the screenshot as assistant-message attachment metadata using the existing message model.
- Render the image in the assistant response using the existing safe image-preview UI; do not make a composer attachment or expose a standalone screenshot button.
- Enforce image dimensions and byte-size limits before persistence and render.

## Acceptance

- A model-triggered screenshot appears inline with the final assistant response and can be enlarged accessibly.
- Reloading the conversation restores the image.
- Invalid, oversized, or unsupported image payloads are rejected.

## Verification

Use an in-memory/local fixture screenshot in Flask/UI tests; no external browser or network is required.
