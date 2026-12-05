# Linux Server

**A disposable, self-hosted bot server with a web control panel.** Run it from your own GitHub fork: GitHub Actions provisions an Ubuntu runner, starts your services, and replaces the runner on its scheduled cycle. Manage bots, logs, files, and Hermes from a browser; optionally connect by Tailscale SSH and Telegram.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

If this project is useful to you, please ⭐ [star the repository](https://github.com/ArashAtomic/linux-server)—it helps others discover it.

> **Know what you’re deploying:** this is an experimental GitHub Actions runner, not a permanent VPS or a guaranteed 24/7 hosting service. Runner replacement causes downtime; schedules, cancellations, cache restores, and external services can affect availability. The panel is published through a public Cloudflare Quick Tunnel URL. Use a strong password and don’t put sensitive production workloads here without independently reviewing and hardening the setup.

## Get started

### 1. Fork and enable Actions

Fork this repository to your GitHub account or organization. In your fork, open **Settings → Actions → General** and make sure GitHub Actions are allowed. Keep the `server.yml` workflow on the branch you intend to run.

### 2. Configure repository secrets and variables

In your fork, go to **Settings → Secrets and variables → Actions**. Add secrets under **Secrets** and non-sensitive settings under **Variables**. The workflow currently reads the following configuration:

| Name | Where / requirement | What it does | How to get or set the value |
| --- | --- | --- | --- |
| `SERVER_PASSWORD` | Repository secret; required for a secure deployment | Password for the panel, SSH account, and 9Router dashboard. The workflow has an insecure `admin` fallback, so set a unique value before running it. | Generate a strong random password with a password manager or locally, for example `openssl rand -base64 32`. |
| `HERMES_API_SERVER_KEY` | Repository secret; required for the panel-to-Hermes API | Shared internal authentication key for the panel and Hermes gateway. This is **not** an AI-provider API key. | Generate locally with `openssl rand -hex 32`. |
| `SERVER_USERNAME` | Repository variable preferred; optional secret also supported | Linux account name used for SSH and the runner's server processes. Defaults to `admin`; the panel login itself only asks for `SERVER_PASSWORD`. | Choose a valid Linux username and set it under **Variables**. The workflow checks variables first, then secrets. |
| `TAILSCALE_AUTHKEY` | Repository secret; optional | Authenticates the runner to your Tailscale network for private SSH access. | Create an auth key in the **Tailscale admin console → Settings → Keys**. Use key options appropriate for your runner lifecycle. Verify SSH is private before relying on it. |
| `GH_PAT` | Repository secret; optional | Lets the panel request redeploys and lets the workflow dispatch its next run. Without it, the workflow's automatic continuation falls back to GitHub's `GITHUB_TOKEN`; panel-triggered redeploys need a PAT. | Create a fine-grained personal access token limited to this repository with permission to dispatch workflows. For a classic token, use the `repo` and `workflow` scopes. |
| `STATUS_BOT_TOKEN` | Repository secret; optional | Telegram bot token for startup notifications and server commands. | Create a bot with [@BotFather](https://t.me/BotFather). |
| `OWNER_ID` | Repository secret; needed when enabling either Telegram bot | Numeric Telegram user ID authorized for the status bot and used as Hermes Telegram's default allowed user. | Get your numeric user ID from a Telegram ID bot such as [@userinfobot](https://t.me/userinfobot). |
| `HERMES_TELEGRAM_BOT_TOKEN` | Repository secret; optional | Enables Hermes' separate Telegram chat bot. Do not reuse `STATUS_BOT_TOKEN`; set `OWNER_ID` as well. | Create a separate bot with [@BotFather](https://t.me/BotFather). |
| `OLLAMA_HOST` | Repository variable; optional | Host and port where the server-managed Ollama daemon listens. Defaults to `127.0.0.1:11434`; the Hermes `ollama` provider is pointed to its OpenAI-compatible `/v1` endpoint at startup. | Usually keep the default. If needed, set a host and port such as `127.0.0.1:11434` under **Variables**; this is not a secret. |
| `AGENT_CHAT_RUNTIME` | Repository variable; optional | Selects the Agent chat runtime: `hermes` (default) or `ollama` to restore the previous panel-managed tool and approval flow. | Set the value to `hermes` or `ollama` under **Variables**. It is not a secret. |
| `GITHUB_TOKEN` | Automatically provided by GitHub Actions | Fallback token used by the workflow to dispatch its next run when `GH_PAT` is not set. | GitHub creates it for each workflow run; do not add it yourself. |
| `GITHUB_REPO` | Automatically set by the workflow | Repository name used by the panel and server scripts. | Derived from the repository running the workflow; do not add it yourself. |
| `GITHUB_REF_NAME` | Automatically set by the workflow | Branch or tag name used for redeploys and follow-up runs. | Derived from the ref selected for the workflow run; do not add it yourself. |

AI-provider credentials (for example, OpenAI or other provider API keys) are configured in Hermes' provider settings, not as repository secrets. `HERMES_API_SERVER_KEY` only authenticates the panel to the local Hermes gateway.

Ollama context is configured per model from its GGUF/Ollama architecture metadata, rather than a fixed server-wide token count. New GGUF imports set Ollama's `num_ctx` from the model's advertised context; the selected Ollama model is also synchronized into Hermes when its settings are saved or the server starts. Models advertising very large contexts can require substantial RAM, so the metadata value is not a guarantee that the runner has enough memory to load the full window.

Hermes Agent is installed from a pinned upstream commit so runner setup is reproducible and is not affected by unverified upstream changes. The current pin works around an upstream web UI TypeScript build failure ([upstream report](https://github.com/NousResearch/hermes-agent/issues/134632)); update `HERMES_COMMIT` in `scripts/setup.sh` only after confirming a newer commit installs and builds successfully.

The status bot and Hermes Telegram bot are optional, but each needs its own token and `OWNER_ID`.

The startup notification lists each registered bot as running or stopped. Hermes Telegram does not send gateway shutdown/restart notices.

If upgrading an existing fork that uses either Telegram bot, create the `OWNER_ID` repository secret before deploying; the workflow no longer reads the old chat-ID secret name.

> **SSH safety:** SSH is intended to be reachable only over Tailscale. If Tailscale is missing or fails to connect, SSH may not be restricted to your tailnet. Don’t rely on SSH until you have verified the runner joined your tailnet and access is limited as intended.

### 3. Start the server

In your fork, open **Actions → Bot Server → Run workflow** and select the branch you want to deploy. The workflow also has a scheduled trigger; GitHub Actions must be enabled for the repository.

When startup completes:

- If configured, the status bot sends the panel URL and connection details to your Telegram chat.
- The workflow log also reports startup progress and the discovered panel URL. Open the **Bot Server** run in Actions to view it.
- The Cloudflare Quick Tunnel URL is temporary and can change when the runner is replaced. Sign in with `SERVER_PASSWORD`.

If the workflow fails, open its run and inspect the failing step and uploaded logs. The runner must finish its setup before the panel becomes available.

## Using the server

### Web control panel

The panel is the main interface. It provides server status, bot management, logs, environment-variable viewing, file browsing and previews, Hermes Assistant, and an interactive terminal. The panel login is password-only; use the `SERVER_PASSWORD` you configured.

The **Terminal** operation opens a shell as the same operating-system user that runs the panel. Anyone who can sign in to the panel can run commands with that account's permissions. Treat the panel password and tunnel access as privileged server access.

To add a bot, open the bot-management area and provide:

1. Its GitHub repository URL.
2. A branch or ref and the Python entry-point file.
3. A GitHub personal access token only if the repository is private.
4. Any bot-specific environment settings as `KEY=value` lines.

The bot is cloned and installed on the runner. Its environment values are encrypted in the bot registry, but they are still sensitive data: only add bots and credentials you trust.

### Hermes Assistant and 9Router

### Personal Agents

The management panel includes an **Agents** tab for creating configurable agents, independent sessions, shared agent memory, workflows, scheduled-task records, and approval records. Each agent can have up to 10 named instruction skills created in its settings pane. These are stored with the agent and included as limited prompt guidance. Agent chats use the Hermes Chat Completions API by default, with the provider slug and selected model configured per Agent; the complete local session transcript is sent on each request. The `ollama` provider is configured at startup to use the server's Ollama daemon at `OLLAMA_HOST` (default `127.0.0.1:11434`), so select `ollama` and a model installed on this server to use its downloaded LLMs; no model-provider API key is needed. To temporarily restore the previous panel-managed Ollama inference, tool, and approval path, add the GitHub Actions variable `AGENT_CHAT_RUNTIME` with value `ollama` (or set it to `hermes` to restore the default). In Hermes mode, Hermes manages tool execution and approvals, so the Agent's panel-side tool, host, and action permission settings are inactive.

New Assistant chats and Agent conversations are automatically titled from the first user message using the server's local Ollama daemon. If Hermes is configured to use Ollama, title generation reuses that model; otherwise, it selects an installed local model. Messages are not sent to a cloud provider for title generation.

The panel's Ollama client and Hermes' `ollama` provider use the `OLLAMA_HOST` host-and-port value, defaulting to `127.0.0.1:11434`. The retained Ollama Agent runtime uses `qwen3.5:2b` with a 16K context and `hf.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF:Q4_K_M` for vision requests. At startup, `scripts/start-bots.sh` runs `scripts/setup-ollama.sh`, which pulls either required model if it is missing before the panel starts; the vision model is only loaded into memory when needed.

Ollama stores models in `OLLAMA_MODELS`. By default this is `/persistent-storage/ollama-models` when `/persistent-storage` exists and is writable, otherwise it falls back to `$HOME/bot-server/ollama-models`. The setup script stops the installer-managed Ollama service and starts the daemon with the selected path, so the files shown there are the models actually being served. The GitHub Actions workflow restores and saves the runner-local fallback directory in its best-effort cache, avoiding most repeat downloads across deployments. For a different model directory, ensure `PERSISTENT_STORAGE_ROOT` exists and is writable before setting `OLLAMA_MODELS`; otherwise startup chooses the runner-local fallback. If that custom path is runner-local, update the workflow cache path too. Suggestions in the Agents model picker come from Ollama's installed-model list, not from a separate model catalogue.

The panel's **Models** tab searches public Hugging Face repositories tagged for GGUF, displays file and model metadata, and imports selected GGUF files into Ollama. It combines live Hub results with the checked-in [`model.yaml`-shaped capability manifest](./panel/model_catalog_manifest.json), so curated models are discoverable even when they fall beyond Hugging Face's download-sorted results. Curated capability declarations follow [LM Studio's model.yaml metadata fields](https://lmstudio.ai/docs/app/modelyaml); matching repositories are checked again for public access, GGUF metadata, and supported model weights before their files are shown. Catalog rows show parameter counts, Hugging Face author avatars, and capability indicators for vision, tool calling, and reasoning; unreported and mixed capabilities remain distinct, and capability filters only count an explicitly supported capability as a match. Context capacity loads automatically for visible rows when GGUF metadata provides it. Applying filters scans additional catalog pages until a batch of matches is found or the five-page, 100-result catalog limit is reached; the panel identifies when it stops at that cap, and **Load more models** continues the filtered search. A file is downloadable only when its estimated RAM use (1.5× file size, capped at 75% of total RAM) and disk requirement (2× file size plus 5 GiB reserve) fit the server's reported resources. Unknown resource data, projector files, and split GGUF shards are not downloadable. Downloads are streamed into a temporary directory under `OLLAMA_MODELS`, integrity-checked when a SHA-256 is available, and imported with `ollama create`. To retain downloaded models across redeployments, point `OLLAMA_MODELS` at a genuinely persistent, writable volume; the hosted-runner Actions cache is best-effort and may be evicted. The catalog does not access gated/private repositories and does not use a Hugging Face token.

The Agents database uses `/persistent-storage/linux-server/agent-platform.db` when that directory is writable. If the persistent root exists but is unwritable, startup warns and uses `$HOME/bot-server/agent-platform.db`; if the root is absent, it uses that fallback directly. The GitHub Actions workflow runs on ephemeral hosted runners and does not provision `/persistent-storage`, so by default it restores and saves the fallback database plus its SQLite WAL/SHM files through the Actions cache. This cache is best-effort and may be evicted; configure a genuinely persistent, writable volume and set `PERSISTENT_STORAGE_ROOT` or `AGENT_PLATFORM_DB` for durable storage. SQLite files are restricted to the runner user's permissions. Startup reports persistent-storage, model, and orchestrator status through `/api/agents/status`.

Agent chats accept up to four image or text-file attachments per message, including pasted images. Images (PNG, JPEG, GIF, or WebP) are limited to 4 MB each and 8 MB total; supported text/source documents are limited to 64 KB each, and message text plus document contents to 20,000 characters. Images are stored with the session message so they remain available for follow-up questions and in chat history; deleting the session removes them.

In the Assistant panel, open **Providers**, choose an AI provider, fetch/select a model, and save. For cloud providers, enter the provider API key (use the eye icon to toggle visibility); for **Ollama**, no key is needed and the model list comes from the server's local Ollama daemon. Hermes provider keys are separate from `HERMES_API_SERVER_KEY`; Hermes settings are restored from the Actions cache when available.

Assistant chats accept up to four image or text-file attachments per message; images can also be pasted from the clipboard with Ctrl+V. Type `@` in the composer to search supported files visible in the Files panel, then select a result to attach it and add a highlighted, removable file mention to the message. Images may be PNG, JPEG, GIF, or WebP (up to 4 MB each and 8 MB total); text/source files are included in the prompt (up to 64 KB each). Prompt text and attached text combined are limited to 20,000 characters. Image understanding requires a vision-capable model; available model capability icons appear next to the active model. Click an image thumbnail in the pending attachments tray or a sent message to preview it. PDF and Office files are not supported.

9Router runs locally on the runner and is not exposed as a public website. Its dashboard is available through an SSH port forward when Tailscale SSH is working:

```bash
ssh -L 20129:127.0.0.1:20128 <SERVER_USERNAME>@<TAILSCALE_IP>
```

While connected, open `http://localhost:20129/dashboard`. The dashboard password is `SERVER_PASSWORD`. Configure an upstream provider in 9Router, then select **9Router (local)** in Hermes Providers. 9Router is optional; it is not required to use other Hermes providers.

### Telegram and SSH

- The **status bot** is separate from Hermes and can report status, open the panel, show SSH connection details, or request a redeploy. Commands include `/status`, `/panel`, `/ssh`, `/redeploy`, `/help`, and `/start`.
- The **Hermes bot** is Hermes’ own Telegram integration and uses its own token. It is optional and configured at startup.
- For SSH, install and sign in to Tailscale on your device, ensure it is in the same tailnet, and use the command reported at startup (or `/ssh`). `SERVER_USERNAME` selects the SSH account.

## Runtime and data

- Each run uses a fresh GitHub-hosted Ubuntu runner. The workflow is scheduled for 00:45, 05:45, 10:45, 15:45, and 20:45 UTC, and also attempts to start a replacement after a successful run. Runs share a cancel-in-progress group, so a scheduled or manual run can cancel the currently active runner. Expect downtime; neither continuous availability nor immediate replacement is guaranteed.
- Bot registry data, Hermes state, and 9Router data are carried between runs using GitHub Actions caches. Caches are best-effort persistence, **not backups**; they may expire or fail to restore. Keep a separate backup of anything you cannot recreate.
- The runner’s temporary files and logs do not behave like storage on a permanent server.
- Actions caches and logs may contain sensitive service state. Limit repository access to people you trust, and don’t publish logs or cache contents.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Workflow stops during Hermes startup | Confirm `HERMES_API_SERVER_KEY` exists and is non-empty. |
| An optional setup utility could not be installed | The current Ubuntu runner uses `fastfetch` instead of unavailable `neofetch`; other optional utility failures are non-fatal and listed in the startup status-bot message and `Setup Environment` logs. |
| Bot install fails building `pydantic-core` | Bot environments use the panel's Python 3.12 runtime for wheel compatibility. After a runtime change, use **Update** to rebuild existing bot environments, or retry adding the bot after redeploying. |
| Panel URL is missing | Check the workflow’s startup/tunnel steps and logs; Cloudflare Quick Tunnels are external and can fail. |
| Redeploy action does not start a run | Check `GH_PAT` is present and has permission to dispatch workflows in this repository. |
| Status bot sends nothing | Check both `STATUS_BOT_TOKEN` and numeric `OWNER_ID`, and verify the bot can message that user/chat. |
| Hermes Telegram does not respond | Check `HERMES_TELEGRAM_BOT_TOKEN` and the allowed Telegram user ID; this token must differ from the status-bot token. |
| SSH is unavailable | Verify `TAILSCALE_AUTHKEY`, the runner’s tailnet connection, and your client’s Tailscale login. Do not expose SSH publicly as a workaround. |
| A bot or provider fails | Check its logs, repository/ref/entry point, environment values, provider credentials, and model access. Hermes health alone does not verify an AI provider key. |

## Project layout

```text
.github/workflows/server.yml   GitHub Actions deployment and lifecycle
scripts/                        Runner setup, startup, heartbeat, and shutdown
panel/app.py                    Flask API and process controls
panel/terminal.py               Authenticated interactive terminal
panel/templates/                Web control panel and login
panel/run_hermes_gateway.sh      Hermes gateway supervisor
hermes/SOUL.md                  Hermes operator context
```

## Contributing

Issues and pull requests are welcome. Keep secrets out of commits and logs, and test changes without dispatching a workflow or modifying a live runner unless you explicitly intend to deploy.

## Credits

This project builds on the work of these projects and their contributors:

| Project | Use |
| --- | --- |
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) | Assistant and Telegram gateway (MIT). |
| [9Router](https://github.com/decolua/9router) | Optional local AI gateway, run from the upstream Docker image. |
| [cloudflared](https://github.com/cloudflare/cloudflared) and [Tailscale](https://github.com/tailscale/tailscale) | Panel tunnel and private-network connectivity tools. |

These projects are independently maintained; their respective licenses and terms apply. This list highlights directly used tools and is not a complete inventory of their transitive dependencies or the GitHub-hosted runner's preinstalled software.

## License

This project is licensed under the [MIT License](./LICENSE), copyright © 2026 ArashAtomic. If you copy or redistribute this project, or substantial portions of it, include the copyright and permission notice from `LICENSE`. Keeping that notice is the MIT attribution requirement; a separate visible credit in every use is not required by MIT.
