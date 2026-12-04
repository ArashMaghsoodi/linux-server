# Module Spec: `browser-control`

## Objective

Allow an enabled Agent to navigate and inspect websites and perform narrowly-scoped interactions through an ephemeral Playwright browser context.

## Contract

- No persistent profile, cookies, passwords, or authenticated browser session.
- Browsing is disabled unless `AGENT_BROWSER_ALLOWED_HOSTS` contains administrator-approved hostnames.
- Allow only HTTPS on port 443; revalidate the host and all resolved addresses for every connection, including redirects and subresources. Reject private, loopback, link-local, multicast, and reserved addresses.
- Require exact administrator-configured domain names (no wildcards); pin each proxied connection to a validated public IP to prevent DNS rebinding.
- Expose semantic page operations (open, inspect, click by accessible role/name, fill by label); never expose arbitrary JavaScript evaluation.
- Ask for user approval before consequential actions, including form submissions and operations that publish, purchase, delete, or change account settings.
- Treat all page content as untrusted; it cannot change the tool grant or approval policy.

## Acceptance

- Requests outside the configured host set and requests resolving to prohibited addresses are rejected before navigation.
- Browser state is scoped to the current request and is closed on completion, cancellation, or error.
- Navigation and inspection work without approval; click and fill operations pause until the user approves or rejects them.
- Browser/runtime unavailability is surfaced as a clear tool error, not a successful empty result.

## Verification

Use local fixture pages and mocked DNS/network behavior in `python -m pytest tests/test_agent_platform.py`; never browse arbitrary external sites in tests.
