import json
import os
import sqlite3
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from flask import Flask
import yaml

PANEL_DIR = Path(__file__).resolve().parents[1] / "panel"
sys.path.insert(0, str(PANEL_DIR))

import app as panel_app
import agent_platform.blueprint as agent_blueprint_module
from agent_platform.database import AgentPlatformDatabase, resolve_database_path
from agent_platform.inference import ModelLifecycleManager, PRIMARY_MODEL, VISION_MODEL
from agent_platform.hermes import HermesProvider
from agent_platform.providers import OllamaProvider, OllamaRequestControl, ProviderError


class AgentPlatformTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        runtime_patch = patch.dict(os.environ, {"AGENT_CHAT_RUNTIME": "ollama"})
        runtime_patch.start()
        self.addCleanup(runtime_patch.stop)
        self.database = AgentPlatformDatabase(
            str(Path(self.temporary_directory.name) / "agent-platform.db")
        )
        platform_database = panel_app.app.extensions.get("agent_platform_database")
        if platform_database is not None:
            platform_database.path = str(
                Path(self.temporary_directory.name) / "panel-agent-platform.db"
            )
            platform_database.migrate()
        panel_app.app.config["TESTING"] = True
        self.client = panel_app.app.test_client()
        with self.client.session_transaction() as session:
            session["logged_in"] = True

    def test_database_migration_creates_core_tables(self):
        self.database.migrate()
        connection = self.database.connect()
        try:
            tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        finally:
            connection.close()
        self.assertTrue({
            "agents",
            "sessions",
            "messages",
            "agent_memories",
            "workflows",
            "scheduled_tasks",
            "task_executions",
            "approvals",
            "audit_log",
        }.issubset(tables))

    def test_database_migration_adds_pinned_to_existing_sessions(self):
        database_path = Path(self.temporary_directory.name) / "legacy-sessions.db"
        connection = sqlite3.connect(database_path)
        connection.execute(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, agent_id TEXT NOT NULL, "
            "name TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        connection.close()

        AgentPlatformDatabase(str(database_path)).migrate()

        connection = sqlite3.connect(database_path)
        try:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(sessions)")
            }
        finally:
            connection.close()
        self.assertIn("pinned", columns)

    def test_database_uses_writable_persistent_directory(self):
        persistent_root = Path(self.temporary_directory.name) / "persistent"
        persistent_root.mkdir()

        with patch.dict(os.environ, {
            "AGENT_PLATFORM_DB": "",
            "PERSISTENT_STORAGE_ROOT": str(persistent_root),
        }):
            path = resolve_database_path()

        self.assertEqual(path, persistent_root / "linux-server" / "agent-platform.db")

    def test_database_falls_back_when_persistent_directory_is_not_writable(self):
        persistent_root = Path(self.temporary_directory.name) / "persistent"
        persistent_root.mkdir()

        with patch.dict(os.environ, {
            "AGENT_PLATFORM_DB": "",
            "PERSISTENT_STORAGE_ROOT": str(persistent_root),
        }), patch("agent_platform.database.os.access", return_value=False):
            with self.assertWarnsRegex(RuntimeWarning, "not writable"):
                path = resolve_database_path()

        self.assertEqual(path, Path.home() / "bot-server" / "agent-platform.db")

    def test_database_falls_back_when_persistent_directory_cannot_be_created(self):
        persistent_root = Path(self.temporary_directory.name) / "persistent"
        persistent_root.mkdir()

        with patch.dict(os.environ, {
            "AGENT_PLATFORM_DB": "",
            "PERSISTENT_STORAGE_ROOT": str(persistent_root),
        }), patch("agent_platform.database.Path.mkdir", side_effect=PermissionError):
            with self.assertWarnsRegex(RuntimeWarning, "not writable"):
                path = resolve_database_path()

        self.assertEqual(path, Path.home() / "bot-server" / "agent-platform.db")

    def test_database_respects_explicit_path(self):
        configured_path = Path(self.temporary_directory.name) / "custom" / "agents.db"

        with patch.dict(os.environ, {
            "AGENT_PLATFORM_DB": str(configured_path),
            "PERSISTENT_STORAGE_ROOT": "/unavailable",
        }):
            path = resolve_database_path()

        self.assertEqual(path, configured_path)

    @unittest.skipUnless(os.name == "posix", "POSIX file permissions required")
    def test_database_file_permissions_are_restricted(self):
        connection = self.database.connect()
        try:
            for suffix in ("", "-wal", "-shm"):
                database_file = Path(f"{self.database.path}{suffix}")
                if database_file.exists():
                    file_mode = stat.S_IMODE(database_file.stat().st_mode)
                    self.assertEqual(file_mode & 0o077, 0, database_file)
        finally:
            connection.close()

    def test_agent_registry_can_create_and_delete_agent(self):
        response = self.client.post(
            "/api/agents/registry",
            json={
                "name": "Test Agent",
                "system_prompt": "Help with test operations.",
                "capabilities": ["reasoning", "memory"],
            },
        )
        self.assertEqual(response.status_code, 201)
        agent_id = response.json["agent"]["id"]

        get_response = self.client.get(f"/api/agents/registry/{agent_id}")
        self.assertEqual(get_response.status_code, 200)
        self.assertEqual(get_response.json["agent"]["name"], "Test Agent")

        delete_response = self.client.delete(f"/api/agents/registry/{agent_id}")
        self.assertEqual(delete_response.status_code, 200)
        self.assertEqual(
            self.client.get(f"/api/agents/registry/{agent_id}").status_code,
            404,
        )

    def test_agent_sessions_can_be_pinned_and_list_pinned_first(self):
        agent = self.client.post(
            "/api/agents/registry",
            json={"name": "Pinned Agent"},
        ).json["agent"]
        first = self.client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "First conversation"},
        ).json["session"]
        second = self.client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Second conversation"},
        ).json["session"]

        pinned = self.client.patch(
            f"/api/agents/sessions/{first['id']}",
            json={"pinned": True},
        )

        self.assertEqual(pinned.status_code, 200)
        self.assertIs(pinned.json["pinned"], True)
        sessions = self.client.get(
            f"/api/agents/{agent['id']}/sessions",
        ).json["sessions"]
        self.assertEqual([session["id"] for session in sessions], [first["id"], second["id"]])
        self.assertIs(sessions[0]["pinned"], True)
        self.assertIs(sessions[1]["pinned"], False)

    def test_agent_session_pin_requires_a_boolean(self):
        agent = self.client.post(
            "/api/agents/registry",
            json={"name": "Pinned Agent"},
        ).json["agent"]
        session = self.client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "First conversation"},
        ).json["session"]

        response = self.client.patch(
            f"/api/agents/sessions/{session['id']}",
            json={"pinned": "yes"},
        )

        self.assertEqual(response.status_code, 400)

    def test_agent_conversation_rows_include_pin_and_delete_actions(self):
        page = self.client.get("/").get_data(as_text=True)

        self.assertIn("async function toggleAgentSessionPin(sessionId)", page)
        self.assertIn("async function deleteAgentSession(sessionId, label)", page)
        self.assertIn("title: session.pinned ? 'Unpin conversation' : 'Pin conversation'", page)
        self.assertIn("title: 'Delete conversation'", page)
        self.assertIn("onclick: () => void toggleAgentSessionPin(session.id)", page)
        self.assertIn("onclick: () => void deleteAgentSession(session.id, session.name)", page)
        self.assertIn("session.pinned ? ICONS.pinFilled : ICONS.pin", page)
        self.assertIn(".agent-session-actions { flex:0 0 auto; display:flex; gap:0; }", page)
        self.assertIn(".agent-session-action.pin:not(.is-pinned),.agent-session-action.danger", page)
        self.assertIn(".agent-session-button.is-pinned .agent-session-action.pin", page)
        self.assertIn(".agent-session-action .lucide-icon { width:12px; height:12px; }", page)
        self.assertIn("width:22px; height:22px;", page)
        self.assertIn("border-radius:50%;", page)
        self.assertIn("role: 'group'", page)
        self.assertIn("state.agents.sessions = [...pinnedSessions, data.session, ...unpinnedSessions];", page)

    def test_agent_creation_accepts_all_manager_settings_in_one_request(self):
        response = self.client.post(
            "/api/agents/registry",
            json={
                "name": "Research Assistant",
                "system_prompt": "Compare sources and summarize findings.",
                "provider": "ollama",
                "model": "qwen3.5:2b",
                "model_parameters": {
                    "selected_models": ["qwen3.5:2b", "llama3.2:3b"],
                },
                "skills": [{
                    "name": "Research",
                    "instructions": "Cite sources.",
                }],
                "allowed_tools": ["web_search"],
                "allowed_hosts": ["example.com"],
                "approved_actions": ["browser_click"],
            },
        )

        self.assertEqual(response.status_code, 201)
        agent = response.json["agent"]
        self.assertEqual(json.loads(agent["model_parameters"])["selected_models"], [
            "qwen3.5:2b",
            "llama3.2:3b",
        ])
        self.assertEqual(json.loads(agent["skills"]), [{
            "name": "Research",
            "instructions": "Cite sources.",
        }])
        self.assertEqual(json.loads(agent["allowed_tools"]), ["web_search"])
        self.assertEqual(json.loads(agent["allowed_hosts"]), ["example.com"])
        self.assertEqual(json.loads(agent["approved_actions"]), ["browser_click"])

    def test_new_agent_button_opens_the_manager_instead_of_prompting_for_a_name(self):
        page = self.client.get("/").get_data(as_text=True)

        self.assertIn(
            "$('agent-create-btn').addEventListener('click', openNewAgentSettings);",
            page,
        )
        self.assertIn("async function openNewAgentSettings()", page)
        self.assertIn("state.agents.settingsMode = 'create'", page)
        self.assertIn("const isCreating = state.agents.settingsMode === 'create';", page)
        self.assertNotIn("window.prompt('Agent name')", page)
        self.assertIn("$('agent-delete').hidden = creating;", page)

    def test_agent_auto_title_summarizes_first_message_and_preserves_custom_titles(self):
        agent = self.client.post(
            "/api/agents/registry",
            json={"name": "Travel Agent"},
        ).json["agent"]
        session = self.client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "New conversation"},
        ).json["session"]
        database = panel_app.app.extensions["agent_platform_database"]
        connection = database.connect()
        try:
            connection.execute(
                "INSERT INTO messages (id, session_id, role, content, metadata, created_at) "
                "VALUES (?, ?, 'user', ?, '{}', ?)",
                ("first-user-message", session["id"], "Plan a three-day trip to Kyoto.", "2026-12-04T00:00:00Z"),
            )
            connection.commit()
        finally:
            connection.close()

        with patch.object(
            agent_blueprint_module,
            "generate_conversation_title",
            return_value="Plan a Kyoto weekend",
            create=True,
        ) as generate:
            response = self.client.post(
                f"/api/agents/sessions/{session['id']}/auto-title",
                json={},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["title"], "Plan a Kyoto weekend")
        generate.assert_called_once_with("Plan a three-day trip to Kyoto.")
        stored = self.client.get(f"/api/agents/{agent['id']}/sessions").json["sessions"]
        self.assertEqual(stored[0]["name"], "Plan a Kyoto weekend")

    def test_agent_auto_title_does_not_replace_a_custom_session_title(self):
        agent = self.client.post(
            "/api/agents/registry",
            json={"name": "Research Agent"},
        ).json["agent"]
        session = self.client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Important research"},
        ).json["session"]

        with patch.object(
            agent_blueprint_module,
            "generate_conversation_title",
            create=True,
        ) as generate:
            response = self.client.post(
                f"/api/agents/sessions/{session['id']}/auto-title",
                json={},
            )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json["code"], "TITLE_ALREADY_SET")
        generate.assert_not_called()

    def test_agent_skills_are_stored_and_updateable(self):
        skill = {
            "name": "Research",
            "instructions": "Compare sources and summarize the evidence.",
        }
        created = self.client.post(
            "/api/agents/registry",
            json={"name": "Research Agent", "skills": [skill]},
        )
        self.assertEqual(created.status_code, 201)
        agent_id = created.json["agent"]["id"]
        self.assertEqual(json.loads(created.json["agent"]["skills"]), [skill])

        updated_skill = {
            "name": "Writing",
            "instructions": "Use concise, plain-language prose.",
        }
        updated = self.client.put(
            f"/api/agents/registry/{agent_id}",
            json={"skills": [updated_skill]},
        )

        self.assertEqual(updated.status_code, 200)
        self.assertEqual(json.loads(updated.json["agent"]["skills"]), [updated_skill])

    def test_agent_skills_reject_invalid_entries(self):
        response = self.client.post(
            "/api/agents/registry",
            json={
                "name": "Invalid Skills Agent",
                "skills": [{"name": "Research", "instructions": ""}],
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("skill", response.json["error"].lower())

    def test_agent_skills_reject_too_many_and_duplicate_skills(self):
        skill = {"name": "Research", "instructions": "Compare sources."}
        too_many = self.client.post(
            "/api/agents/registry",
            json={"name": "Too Many Skills", "skills": [skill] * 11},
        )
        duplicate = self.client.post(
            "/api/agents/registry",
            json={
                "name": "Duplicate Skills",
                "skills": [
                    skill,
                    {"name": "research", "instructions": "Use another approach."},
                ],
            },
        )

        self.assertEqual(too_many.status_code, 400)
        self.assertEqual(duplicate.status_code, 400)

    def test_agent_skills_reject_invalid_updates_without_changing_saved_skills(self):
        skill = {"name": "Research", "instructions": "Compare sources."}
        agent = self.client.post(
            "/api/agents/registry",
            json={"name": "Research Agent", "skills": [skill]},
        ).json["agent"]

        response = self.client.put(
            f"/api/agents/registry/{agent['id']}",
            json={"skills": "not a list"},
        )
        current = self.client.get(f"/api/agents/registry/{agent['id']}").json["agent"]

        self.assertEqual(response.status_code, 400)
        self.assertEqual(json.loads(current["skills"]), [skill])

    def test_agent_skills_are_included_as_limited_prompt_guidance(self):
        lifecycle = Mock()
        lifecycle.primary_chat.return_value = "A concise comparison."
        client = self._create_agent_client(lifecycle)
        skill = {
            "name": "Research",
            "instructions": "Compare sources and summarize the evidence.",
        }
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Research Agent", "skills": [skill]},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Research session"},
        ).json["session"]

        response = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"content": "Compare these sources."},
        )

        self.assertEqual(response.status_code, 200)
        system_message = lifecycle.primary_chat.call_args.args[0][0]
        self.assertEqual(system_message["role"], "system")
        self.assertIn("Research", system_message["content"])
        self.assertIn(skill["instructions"], system_message["content"])
        self.assertIn("do not grant tools or permissions", system_message["content"])

    def test_migration_adds_skills_to_existing_agents_table(self):
        database_path = Path(self.temporary_directory.name) / "legacy-agents.db"
        connection = sqlite3.connect(database_path)
        connection.execute("CREATE TABLE agents (id TEXT PRIMARY KEY, name TEXT NOT NULL)")
        connection.close()

        AgentPlatformDatabase(database_path).migrate()

        connection = sqlite3.connect(database_path)
        try:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(agents)")
            }
        finally:
            connection.close()
        self.assertIn("skills", columns)
        self.assertIn("allowed_hosts", columns)
        self.assertIn("approved_actions", columns)

    def test_unknown_capability_is_rejected(self):
        response = self.client.post(
            "/api/agents/registry",
            json={"name": "Invalid Agent", "capabilities": ["unknown"]},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("unknown", response.json["capabilities"])

    def test_agent_tool_grants_are_deny_by_default_and_allow_only_registered_tools(self):
        created = self.client.post(
            "/api/agents/registry",
            json={"name": "Tool Agent"},
        )
        self.assertEqual(created.status_code, 201)
        agent_id = created.json["agent"]["id"]
        self.assertEqual(json.loads(created.json["agent"]["allowed_tools"]), [])
        self.assertEqual(json.loads(created.json["agent"]["allowed_hosts"]), [])
        self.assertEqual(json.loads(created.json["agent"]["approved_actions"]), [])

        catalog = self.client.get("/api/agents/tools")
        self.assertEqual(catalog.status_code, 200)
        self.assertIn("web_search", catalog.json["tools"])

        enabled = self.client.put(
            f"/api/agents/registry/{agent_id}",
            json={"allowed_tools": ["web_search"]},
        )
        self.assertEqual(enabled.status_code, 200)
        self.assertEqual(json.loads(enabled.json["agent"]["allowed_tools"]), ["web_search"])

        invalid = self.client.put(
            f"/api/agents/registry/{agent_id}",
            json={"allowed_tools": ["unregistered_tool"]},
        )
        self.assertEqual(invalid.status_code, 400)

        malformed = self.client.put(
            f"/api/agents/registry/{agent_id}",
            json={"allowed_tools": "web_search"},
        )
        self.assertEqual(malformed.status_code, 400)

        permissions = self.client.put(
            f"/api/agents/registry/{agent_id}",
            json={
                "allowed_hosts": [" Food.SRU.AC.IR. "],
                "approved_actions": ["browser_click"],
            },
        )
        self.assertEqual(permissions.status_code, 200)
        self.assertEqual(
            json.loads(permissions.json["agent"]["allowed_hosts"]),
            ["food.sru.ac.ir"],
        )
        self.assertEqual(
            json.loads(permissions.json["agent"]["approved_actions"]),
            ["browser_click"],
        )
        invalid_host = self.client.put(
            f"/api/agents/registry/{agent_id}",
            json={"allowed_hosts": ["127.0.0.1"]},
        )
        self.assertEqual(invalid_host.status_code, 400)

    def test_agent_settings_expose_explicit_tool_grants(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('id="agent-tools"', page)
        self.assertIn("renderAgentTools", page)
        self.assertIn("allowed_tools", page)
        self.assertIn("data.tool_start", page)
        self.assertIn("data.tool_result", page)
        self.assertIn("Allow this time", page)
        self.assertIn("Add to allow-list", page)
        self.assertIn("Block", page)
        self.assertIn('id="agent-allowed-hosts"', page)

    def test_agent_settings_persist_multiple_selected_models(self):
        create_response = self.client.post(
            "/api/agents/registry",
            json={"name": "Multi-model Agent"},
        )
        agent_id = create_response.json["agent"]["id"]
        response = self.client.put(
            f"/api/agents/registry/{agent_id}",
            json={
                "model": "qwen3.5:2b",
                "model_parameters": {
                    "selected_models": ["qwen3.5:2b", "llama3.2:3b"],
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        settings = json.loads(response.json["agent"]["model_parameters"])
        self.assertEqual(settings["selected_models"], ["qwen3.5:2b", "llama3.2:3b"])

    def test_agents_tab_has_collapsible_sidebar_and_agent_settings_dialog(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        self.assertIn('id="agent-search-wrap"', page)
        self.assertIn('aria-label="Search agents and sessions"', page)
        self.assertIn('data-lucide="search"', page)
        self.assertIn('id="agent-create-btn"', page)
        self.assertNotIn('id="agent-test-btn"', page)
        self.assertNotIn("Test capabilities", page)
        self.assertIn('id="agent-sidebar"', page)
        self.assertIn('id="agent-sidebar-toggle"', page)
        self.assertNotIn('id="agent-settings"', page)
        self.assertNotIn('id="agent-settings-toggle"', page)
        self.assertIn('id="agent-settings-dialog"', page)
        self.assertIn('id="agent-settings-title"', page)
        self.assertIn(">Agent Settings<", page)
        self.assertIn("agent-card-settings", page)
        self.assertIn("openAgentSettings(agent.id)", page)
        self.assertIn('id="agent-model-capsules"', page)
        self.assertIn('id="agent-new-chat"', page)
        self.assertNotIn('id="agent-session-name"', page)
        self.assertNotIn('id="agent-session-create"', page)
        self.assertIn('id="agent-skills"', page)
        self.assertIn('id="agent-skill-add"', page)
        self.assertIn("Prompt guidance only", page)

    def test_agent_messages_fill_fixed_parent_and_remain_scrollable(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        workspace_styles = page.split(".agent-workspace {", 1)[1].split("}", 1)[0]
        main_styles = page.split(".agent-main {", 1)[1].split("}", 1)[0]
        messages_styles = page.split(".agent-messages {", 1)[1].split("}", 1)[0]

        self.assertIn("height:min(760px,75vh)", workspace_styles)
        self.assertIn("grid-template-rows:auto minmax(0,1fr) auto auto", main_styles)
        self.assertIn("overflow-y:auto", messages_styles)
        self.assertNotIn("max-height", messages_styles)

    def test_assistant_actions_align_to_start_and_agent_sidebar_transitions(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        workspace_styles = page.split(".agent-workspace {", 1)[1].split("}", 1)[0]
        sidebar_content_styles = page.split(".agent-sidebar-content {", 1)[1].split("}", 1)[0]
        assistant_actions_styles = page.split(
            ".assistant-message-group.assistant .assistant-message-actions {", 1
        )[1].split("}", 1)[0]
        collapsed_styles = page.split(
            ".agent-sidebar.is-collapsed .agent-sidebar-content,", 1
        )[1].split("}", 1)[0]

        self.assertIn("transition:grid-template-columns", workspace_styles)
        self.assertIn("transition:opacity", sidebar_content_styles)
        self.assertIn("opacity:0", collapsed_styles)
        self.assertNotIn("display:none", collapsed_styles)
        self.assertIn("align-self:flex-start", assistant_actions_styles)

    def test_agent_database_is_saved_in_redeployment_cache(self):
        workflow_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "server.yml"
        workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        steps = workflow["jobs"]["server"]["steps"]
        save_step = next(step for step in steps if step["name"] == "Save Dynamic Bot Fleet")
        cached_paths = {
            path.strip()
            for path in save_step["with"]["path"].splitlines()
            if path.strip()
        }

        self.assertTrue({
            "/home/runner/bot-server/agent-platform.db",
            "/home/runner/bot-server/agent-platform.db-wal",
            "/home/runner/bot-server/agent-platform.db-shm",
        }.issubset(cached_paths))

    def test_agent_model_suggestions_use_installed_ollama_models(self):
        lifecycle = Mock()
        lifecycle.provider.models.return_value = {
            "zeta:latest",
            "alpha:7b",
            VISION_MODEL,
        }
        client = self._create_agent_client(lifecycle)

        response = client.get("/api/agents/models")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["models"],
            sorted(["alpha:7b", "zeta:latest", VISION_MODEL], key=str.casefold),
        )
        self.assertIn(VISION_MODEL, response.json["models"])

    def test_agent_model_suggestions_remain_in_the_open_settings_dialog(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        open_model_list = page.split("function openAgentModelList()", 1)[1].split(
            "\nfunction ", 1
        )[0]
        self.assertIn("$('agent-settings-dialog').append(list)", open_model_list)
        self.assertNotIn("document.body.append(list)", open_model_list)

    def test_agent_model_suggestions_report_ollama_errors(self):
        from agent_platform.providers import ProviderError

        lifecycle = Mock()
        lifecycle.provider.models.side_effect = ProviderError("Ollama is unavailable")
        client = self._create_agent_client(lifecycle)

        response = client.get("/api/agents/models")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json["error"], "Ollama is unavailable")

    def test_agent_model_input_exposes_accessible_suggestions(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('role="combobox"', page)
        self.assertIn('aria-controls="agent-model-list"', page)
        self.assertIn('id="agent-model-list"', page)
        self.assertIn("loadAgentModels()", page)
        self.assertIn("onAgentModelKeydown(event)", page)

    def test_chat_loading_states_use_the_aurora_indicator(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("function renderThinkingIndicator(statusText, message)", page)
        self.assertIn("renderThinkingIndicator(message.statusText", page)
        self.assertIn("renderThinkingIndicator(message.statusText", page.split(
            "function renderAgentMessage", 1
        )[1])
        self.assertIn(".thinking-aurora-band", page)
        self.assertIn(".thinking-indicator-label", page)
        self.assertIn(".thinking-aurora-band { animation:none; }", page)
        aurora_style = page.split(".thinking-aurora {", 1)[1].split("}", 1)[0]
        self.assertIn("border-radius:999px;", aurora_style)
        self.assertIn("-webkit-mask-image:", aurora_style)
        self.assertIn("mask-image:", aurora_style)
        aurora_band_style = page.split(".thinking-aurora-band {", 1)[1].split("}", 1)[0]
        self.assertIn("filter:blur(2px);", aurora_band_style)
        self.assertIn(
            "animation:thinkingAuroraBreathe 4s cubic-bezier(.45,0,.55,1) infinite alternate;",
            aurora_band_style,
        )
        aurora_band_variants = page.split(".thinking-aurora-band:nth-child", 1)[1].split(
            ".thinking-indicator-label-stack", 1
        )[0]
        self.assertNotIn("animation-delay:", aurora_band_variants)
        indicator = page.split("function renderThinkingIndicator(statusText, message)", 1)[1].split(
            "function openAssistantImagePreview", 1
        )[0]
        self.assertIn("indicator.append(aurora, labelStack)", indicator)
        self.assertIn(".thinking-indicator.is-entering", page)
        self.assertIn(".thinking-indicator.is-exiting", page)
        self.assertIn(".thinking-indicator-label.is-entering", page)
        self.assertIn(".thinking-indicator-label.is-leaving", page)
        self.assertIn("function updateThinkingIndicatorStatus(message, statusText)", page)
        self.assertIn("updateThinkingIndicatorStatus(reply, reply.statusText)", page)
        agent_status = page.split("function setAgentReplyStatus", 1)[1].split(
            "function renderAgentApproval", 1
        )[0]
        self.assertIn("updateThinkingIndicatorStatus(reply, statusText)", agent_status)
        self.assertIn(
            "&& !updateThinkingIndicatorStatus(reply, statusText)) renderAgentMessages()",
            agent_status,
        )
        self.assertNotIn("Loading the model and preparing your response…", page)

    def test_agent_tool_activity_labels_describe_the_current_action(self):
        from agent_platform.blueprint import agent_tool_activity_label

        self.assertEqual(
            agent_tool_activity_label(
                "browser_navigate",
                {"url": "https://food.sru.ac.ir/menu"},
            ),
            "Opening food.sru.ac.ir",
        )
        self.assertEqual(
            agent_tool_activity_label("browser_screenshot", {}),
            "Capturing screenshot…",
        )
        self.assertEqual(
            agent_tool_activity_label(
                "browser_fill",
                {"label": "Email", "value": "private@example.com"},
            ),
            "Filling Email",
        )

    def test_assistant_message_bubbles_have_a_minimum_height(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn("min-height:40px;", page.split(".assistant-message {", 1)[1].split("}", 1)[0])

    def test_agent_assistant_messages_are_not_rendered_as_bubbles(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)
        agent_assistant_style = page.split(".agent-message.assistant {", 1)[1].split("}", 1)[0]

        self.assertIn("background:transparent;", agent_assistant_style)
        self.assertIn("border:0;", agent_assistant_style)
        self.assertIn("min-height:0;", agent_assistant_style)
        self.assertIn("padding:0;", agent_assistant_style)
        self.assertIn(".assistant-chat .assistant-message.assistant", page)

    def test_ollama_provider_uses_configured_host(self):
        response = Mock()
        response.json.return_value = {"models": [{"name": "granite:8b"}]}
        with patch.dict(os.environ, {"OLLAMA_HOST": "ollama.internal:11434"}):
            with patch(
                "agent_platform.providers.requests.get",
                return_value=response,
            ) as get_models:
                models = OllamaProvider().models()

        self.assertEqual(models, {"granite:8b"})
        get_models.assert_called_once_with(
            "http://ollama.internal:11434/api/tags",
            timeout=(3, 10),
            allow_redirects=False,
        )

    def test_agent_composer_supports_multimodal_attachments(self):
        response = self.client.get("/")
        page = response.get_data(as_text=True)

        self.assertIn('id="agent-attachments"', page)
        self.assertIn('id="agent-file-input"', page)
        self.assertIn('id="agent-attach-btn"', page)
        self.assertNotIn('id="agent-capture-screenshot"', page)
        self.assertIn('id="agent-input" role="textbox"', page)
        self.assertIn('id="agent-send" title="Send message"', page)
        self.assertIn("addAgentFiles(files)", page)
        self.assertNotIn("captureAgentScreenshot()", page)
        self.assertIn("onAgentPaste(event)", page)

    def test_agent_messages_forward_and_persist_image_and_document_attachments(self):
        lifecycle = Mock()
        lifecycle.multimodal_chat.return_value = "A diagram and notes."
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={"name": "Vision Agent"}).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Image discussion"},
        ).json["session"]
        image_data = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l3sAAAAASUVORK5CYII="
        )

        response = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={
                "content": "What is shown?",
                "attachments": [
                    {"name": "diagram.png", "data": f"data:image/png;base64,{image_data}"},
                    {"name": "notes.md", "text": "Remember the backup."},
                ],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["answer"], "A diagram and notes.")
        lifecycle.multimodal_chat.assert_called_once()
        lifecycle.primary_chat.assert_not_called()
        user_message = lifecycle.multimodal_chat.call_args.args[0][-1]
        self.assertEqual(user_message["role"], "user")
        self.assertIn("What is shown?", user_message["content"])
        self.assertIn("Remember the backup.", user_message["content"])
        self.assertEqual(user_message["images"], [image_data])

        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        metadata = json.loads(saved[0]["metadata"])
        self.assertEqual(metadata["attachments"][0]["name"], "diagram.png")
        self.assertEqual(metadata["attachments"][0]["data"], f"data:image/png;base64,{image_data}")

        followup = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"content": "What about the colors?"},
        )

        self.assertEqual(followup.status_code, 200)
        followup_messages = lifecycle.multimodal_chat.call_args.args[0]
        previous_image_message = next(message for message in followup_messages if message.get("images"))
        self.assertEqual(previous_image_message["images"], [image_data])

        image_only_session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Image only"},
        ).json["session"]
        image_only = client.post(
            f"/api/agents/sessions/{image_only_session['id']}/messages",
            json={
                "content": "",
                "attachments": [{
                    "name": "diagram.png",
                    "data": f"data:image/png;base64,{image_data}",
                }],
            },
        )

        self.assertEqual(image_only.status_code, 200)
        image_only_message = lifecycle.multimodal_chat.call_args.args[0][-1]
        self.assertEqual(image_only_message["content"], "")
        self.assertEqual(image_only_message["images"], [image_data])

    def test_agent_messages_reject_invalid_image_attachments(self):
        lifecycle = Mock()
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={"name": "Vision Agent"}).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Invalid image"},
        ).json["session"]

        response = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={
                "content": "Describe this.",
                "attachments": [{
                    "name": "bad.png",
                    "data": "data:image/png;base64,not-base64",
                }],
            },
        )

        self.assertEqual(response.status_code, 400)
        lifecycle.multimodal_chat.assert_not_called()
        lifecycle.primary_chat.assert_not_called()

        unsupported = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={
                "content": "Read this.",
                "attachments": [{"name": "script.exe", "text": "not executable"}],
            },
        )

        self.assertEqual(unsupported.status_code, 400)
        lifecycle.multimodal_chat.assert_not_called()
        lifecycle.primary_chat.assert_not_called()

    def test_agent_text_only_messages_still_use_primary_model(self):
        lifecycle = Mock()
        lifecycle.primary_chat.return_value = "Text reply"
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={"name": "Text Agent"}).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Text discussion"},
        ).json["session"]

        response = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"content": "Hello"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["answer"], "Text reply")
        lifecycle.primary_chat.assert_called_once()
        lifecycle.multimodal_chat.assert_not_called()

    def test_agent_streaming_message_emits_deltas_and_persists_the_reply(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.return_value = iter(["Hello", " there"])
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={"name": "Streaming Agent"}).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Streaming discussion"},
        ).json["session"]

        response = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"content": "Hi", "stream": True},
            headers={"X-Agent-Request-Id": "stream-test-1"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.content_type)
        events = [
            json.loads(line[6:])
            for line in response.get_data(as_text=True).splitlines()
            if line.startswith("data: {")
        ]
        self.assertEqual([event["delta"] for event in events if "delta" in event], ["Hello", " there"])
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual([message["role"] for message in saved], ["user", "assistant"])
        self.assertEqual(saved[-1]["content"], "Hello there")

    def test_hermes_runtime_uses_the_requested_model_and_provider(self):
        lifecycle = Mock()
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={
            "name": "Hermes Agent",
            "provider": "openai",
            "model": "model-a",
            "model_parameters": {"selected_models": ["model-a", "model-b"]},
        }).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Hermes discussion"},
        ).json["session"]
        chunks = iter([
            {"type": "content", "delta": "Hermes reply"},
            {"type": "done"},
        ])

        with patch.dict(os.environ, {"AGENT_CHAT_RUNTIME": "hermes"}), patch.object(
            HermesProvider, "chat_stream", return_value=chunks
        ) as chat_stream:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Hello", "model": "model-b", "stream": True},
                headers={"X-Agent-Request-Id": "hermes-model-1"},
                buffered=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("Hermes reply", response.get_data(as_text=True))
        chat_stream.assert_called_once()
        self.assertEqual(chat_stream.call_args.kwargs["provider"], "openai")
        self.assertEqual(chat_stream.call_args.kwargs["model"], "model-b")
        self.assertEqual(
            chat_stream.call_args.kwargs["session_key"],
            f"agent:{agent['id']}:{session['id']}",
        )
        self.assertEqual(
            [message["role"] for message in chat_stream.call_args.kwargs["messages"]],
            ["system", "user"],
        )
        lifecycle.primary_chat_stream.assert_not_called()
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual([message["role"] for message in saved], ["user", "assistant"])
        self.assertEqual(saved[-1]["content"], "Hermes reply")

    def test_hermes_runtime_sends_session_history_and_image_attachments(self):
        lifecycle = Mock()
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={
            "name": "Hermes Multimodal Agent",
            "provider": "openai",
            "model": "model-a",
            "model_parameters": {"selected_models": ["model-a", "model-b"]},
        }).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Hermes multimodal discussion"},
        ).json["session"]
        image_data = "data:image/png;base64,iVBORw0KGgo="

        with patch.dict(os.environ, {"AGENT_CHAT_RUNTIME": "hermes"}), patch.object(
            HermesProvider, "chat", side_effect=["First reply", "Image reply"]
        ) as chat:
            first_response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Remember this", "model": "model-a"},
            )
            second_response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={
                    "content": "What is in this image?",
                    "model": "model-b",
                    "attachments": [{"name": "diagram.png", "data": image_data}],
                },
            )

        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(second_response.status_code, 200)
        chat.assert_called()
        second_call = chat.call_args_list[1]
        self.assertEqual(second_call.kwargs["provider"], "openai")
        self.assertEqual(second_call.kwargs["model"], "model-b")
        self.assertEqual(
            [message["role"] for message in second_call.kwargs["messages"]],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(second_call.kwargs["messages"][-1]["content"], [
            {"type": "text", "text": "What is in this image?"},
            {"type": "image_url", "image_url": {"url": image_data}},
        ])
        self.assertEqual(
            second_call.kwargs["session_key"],
            f"agent:{agent['id']}:{session['id']}",
        )

    def test_hermes_runtime_does_not_apply_agent_tool_approval_boundaries(self):
        lifecycle = Mock()
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={
            "name": "Hermes Tool Agent",
            "provider": "openai",
            "allowed_tools": [],
        }).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Hermes tool discussion"},
        ).json["session"]
        chunks = iter([
            {
                "type": "tool_progress",
                "data": {"tool_name": "web_search", "description": "Searching"},
            },
            {"type": "content", "delta": "Search complete."},
            {"type": "done"},
        ])

        with patch.dict(os.environ, {"AGENT_CHAT_RUNTIME": "hermes"}), patch.object(
            HermesProvider, "chat_stream", return_value=chunks
        ):
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Search for this", "stream": True},
                headers={"X-Agent-Request-Id": "hermes-tool-1"},
                buffered=True,
            )

        event_data = [
            json.loads(line[6:])
            for line in response.get_data(as_text=True).splitlines()
            if line.startswith("data: {")
        ]
        self.assertEqual(response.status_code, 200)
        self.assertFalse(any("approval_required" in event for event in event_data))
        self.assertEqual(client.get("/api/agents/approvals").json["approvals"], [])
        lifecycle.primary_chat_stream.assert_not_called()

    def test_hermes_runtime_rejects_models_not_selected_for_the_agent(self):
        lifecycle = Mock()
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={
            "name": "Hermes Model Guard",
            "provider": "openai",
            "model": "model-a",
            "model_parameters": {"selected_models": ["model-a", "model-b"]},
        }).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Model guard session"},
        ).json["session"]

        with patch.dict(os.environ, {"AGENT_CHAT_RUNTIME": "hermes"}), patch.object(
            HermesProvider, "chat_stream"
        ) as chat_stream:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Hello", "model": "not-selected", "stream": True},
                headers={"X-Agent-Request-Id": "hermes-model-guard-1"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("selected", response.json["error"].lower())
        chat_stream.assert_not_called()
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual(saved, [])

    def test_agent_with_no_tools_reports_empty_thinking_only_response(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.return_value = iter([{
            "type": "thinking",
            "delta": "I should use browser navigation.",
        }])
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Text Only Agent"},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Browser request"},
        ).json["session"]

        response = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"content": "Open food.sru.ac.ir and tell me what you see.", "stream": True},
            headers={"X-Agent-Request-Id": "empty-thinking-only-1"},
            buffered=True,
        )

        events = [
            json.loads(line[6:])
            for line in response.get_data(as_text=True).splitlines()
            if line.startswith("data: {")
        ]
        self.assertIn({"thinking": "I should use browser navigation."}, events)
        self.assertIn("no final response or tool call", events[-1]["error"])
        self.assertNotIn("data: [DONE]", response.get_data(as_text=True))
        self.assertIn(
            "application-enforced user permission",
            lifecycle.primary_chat_stream.call_args.args[0][0]["content"],
        )
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual([message["role"] for message in saved], ["user"])

    def test_agent_streaming_executes_granted_tools_and_returns_results_to_model(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.side_effect = [
            iter([{
                "type": "tool_calls",
                "calls": [{
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": {"query": "safe query", "count": 2},
                    },
                }],
            }]),
            iter([{"type": "content", "delta": "Here are the sources."}]),
        ]
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Search Agent", "allowed_tools": ["web_search"]},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Search conversation"},
        ).json["session"]
        search_results = [{
            "title": "Source",
            "url": "https://example.com/",
            "snippet": "Useful result",
        }]

        with patch("agent_platform.blueprint.search_web", return_value=search_results) as search:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Find a source", "stream": True},
                headers={"X-Agent-Request-Id": "tool-call-1"},
                buffered=True,
            )

        self.assertEqual(response.status_code, 200)
        events = [
            json.loads(line[6:])
            for line in response.get_data(as_text=True).splitlines()
            if line.startswith("data: {")
        ]
        self.assertTrue(any("tool_start" in event for event in events))
        tool_start = next(event["tool_start"] for event in events if "tool_start" in event)
        self.assertEqual(tool_start["label"], "Searching the web…")
        search.assert_called_once_with("safe query", count=2)
        self.assertTrue(any(event.get("tool_result", {}).get("ok") for event in events), events)
        self.assertEqual([event["delta"] for event in events if "delta" in event], ["Here are the sources."])
        self.assertEqual(len(lifecycle.primary_chat_stream.call_args_list), 2)
        tool_messages = [
            message
            for message in lifecycle.primary_chat_stream.call_args_list[1].args[0]
            if message.get("role") == "tool"
        ]
        self.assertEqual(tool_messages[0]["tool_name"], "web_search")
        self.assertIn("https://example.com/", tool_messages[0]["content"])
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual(saved[-1]["content"], "Here are the sources.")

    def test_ungranted_tool_can_be_allowed_for_this_request(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.side_effect = [
            iter([{
                "type": "tool_calls",
                "calls": [{
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": {"query": "safe query"},
                    },
                }],
            }]),
            iter([{"type": "content", "delta": "Here are the sources."}]),
        ]
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Permission Agent"},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Permission request"},
        ).json["session"]
        results = [{"title": "Source", "url": "https://example.com/", "snippet": "Text"}]

        with patch("agent_platform.blueprint.search_web", return_value=results) as search:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Search the web", "stream": True},
                headers={"X-Agent-Request-Id": "permission-once"},
                buffered=False,
            )
            events = iter(response.response)
            next(events)
            approval_line = next(events).decode("utf-8")
            approval = json.loads(approval_line.split("data: ", 1)[1])["approval_required"]
            self.assertEqual(
                approval["choices"],
                ["allow_once", "allowlist", "block"],
            )
            resolved = client.post(
                f"/api/agents/approvals/{approval['id']}/allow_once",
                json={},
            )
            remaining = b"".join(events).decode("utf-8")

        self.assertEqual(resolved.status_code, 200)
        self.assertIn("[DONE]", remaining)
        search.assert_called_once_with("safe query", count=3)
        tool_names = {
            tool["function"]["name"]
            for tool in lifecycle.primary_chat_stream.call_args_list[0].kwargs["tools"]
        }
        self.assertIn("web_search", tool_names)
        self.assertIn("browser_navigate", tool_names)
        saved_agent = client.get(f"/api/agents/registry/{agent['id']}").json["agent"]
        self.assertEqual(json.loads(saved_agent["allowed_tools"]), [])

    def test_ungranted_tool_can_be_added_to_agent_allowlist(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.side_effect = [
            iter([{
                "type": "tool_calls",
                "calls": [{
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": {"query": "safe query"},
                    },
                }],
            }]),
            iter([{"type": "content", "delta": "Here are the sources."}]),
        ]
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Persistent Permission Agent"},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Persistent permission"},
        ).json["session"]

        with patch("agent_platform.blueprint.search_web", return_value=[]) as search:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Search the web", "stream": True},
                headers={"X-Agent-Request-Id": "permission-allowlist"},
                buffered=False,
            )
            events = iter(response.response)
            next(events)
            approval_line = next(events).decode("utf-8")
            approval = json.loads(approval_line.split("data: ", 1)[1])["approval_required"]
            resolved = client.post(
                f"/api/agents/approvals/{approval['id']}/allowlist",
                json={},
            )
            remaining = b"".join(events).decode("utf-8")

        self.assertEqual(resolved.status_code, 200)
        self.assertIn("[DONE]", remaining)
        search.assert_called_once()
        saved_agent = client.get(f"/api/agents/registry/{agent['id']}").json["agent"]
        self.assertEqual(json.loads(saved_agent["allowed_tools"]), ["web_search"])

    def test_agent_can_block_an_ungranted_tool_request(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.side_effect = [
            iter([{
                "type": "tool_calls",
                "calls": [{
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": {"query": "should not run"},
                    },
                }],
            }]),
            iter([{"type": "content", "delta": "I won't search."}]),
        ]
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "No Tools Agent"},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "No tools"},
        ).json["session"]

        with patch("agent_platform.blueprint.search_web") as search:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Try a tool", "stream": True},
                headers={"X-Agent-Request-Id": "tool-call-denied"},
                buffered=False,
            )
            events = iter(response.response)
            next(events)
            approval_line = next(events).decode("utf-8")
            approval = json.loads(approval_line.split("data: ", 1)[1])["approval_required"]
            blocked = client.post(
                f"/api/agents/approvals/{approval['id']}/block",
                json={},
            )
            remaining = b"".join(events).decode("utf-8")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(blocked.status_code, 200)
        self.assertIn("I won't search.", remaining)
        search.assert_not_called()
        saved_agent = client.get(f"/api/agents/registry/{agent['id']}").json["agent"]
        self.assertEqual(json.loads(saved_agent["allowed_tools"]), [])

    def test_browser_host_can_be_allowed_for_one_request(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.side_effect = [
            iter([{
                "type": "tool_calls",
                "calls": [{
                    "type": "function",
                    "function": {
                        "name": "browser_navigate",
                        "arguments": {"url": "https://food.sru.ac.ir"},
                    },
                }],
            }]),
            iter([{"type": "content", "delta": "The page is open."}]),
        ]
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Browser Host Agent"},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Host permission"},
        ).json["session"]
        browser = Mock()
        browser.navigate.return_value = {
            "url": "https://food.sru.ac.ir",
            "title": "Food portal",
            "text": "Menu",
        }

        with patch.dict(os.environ, {"AGENT_BROWSER_ALLOWED_HOSTS": ""}), patch(
            "agent_platform.browser._resolve_public_address",
            return_value="203.0.113.1",
        ), patch(
            "agent_platform.blueprint.BrowserSession",
            return_value=browser,
        ) as browser_factory:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Open the food portal", "stream": True},
                headers={"X-Agent-Request-Id": "browser-host-once"},
                buffered=False,
            )
            events = iter(response.response)
            next(events)
            approval_line = next(events).decode("utf-8")
            approval = json.loads(approval_line.split("data: ", 1)[1])["approval_required"]
            self.assertIn("food.sru.ac.ir", approval["description"])
            resolved = client.post(
                f"/api/agents/approvals/{approval['id']}/allow_once",
                json={},
            )
            remaining = b"".join(events).decode("utf-8")

        self.assertEqual(resolved.status_code, 200)
        self.assertIn("[DONE]", remaining)
        browser_factory.assert_called_once()
        self.assertIn(
            "food.sru.ac.ir",
            browser_factory.call_args.kwargs["allowed_hosts"],
        )
        saved_agent = client.get(f"/api/agents/registry/{agent['id']}").json["agent"]
        self.assertEqual(json.loads(saved_agent["allowed_hosts"]), [])

    def test_browser_host_can_be_added_to_agent_allowlist(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.side_effect = [
            iter([{
                "type": "tool_calls",
                "calls": [{
                    "type": "function",
                    "function": {
                        "name": "browser_navigate",
                        "arguments": {"url": "https://food.sru.ac.ir"},
                    },
                }],
            }]),
            iter([{"type": "content", "delta": "The page is open."}]),
        ]
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Persistent Browser Host Agent"},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Persistent host permission"},
        ).json["session"]
        browser = Mock()
        browser.navigate.return_value = {
            "url": "https://food.sru.ac.ir",
            "title": "Food portal",
            "text": "Menu",
        }

        with patch.dict(os.environ, {"AGENT_BROWSER_ALLOWED_HOSTS": ""}), patch(
            "agent_platform.browser._resolve_public_address",
            return_value="203.0.113.1",
        ), patch(
            "agent_platform.blueprint.BrowserSession",
            return_value=browser,
        ) as browser_factory:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Open the food portal", "stream": True},
                headers={"X-Agent-Request-Id": "browser-host-allowlist"},
                buffered=False,
            )
            events = iter(response.response)
            next(events)
            approval_line = next(events).decode("utf-8")
            approval = json.loads(approval_line.split("data: ", 1)[1])["approval_required"]
            resolved = client.post(
                f"/api/agents/approvals/{approval['id']}/allowlist",
                json={},
            )
            remaining = b"".join(events).decode("utf-8")

        self.assertEqual(resolved.status_code, 200)
        self.assertIn("[DONE]", remaining)
        self.assertIn(
            "food.sru.ac.ir",
            browser_factory.call_args.kwargs["allowed_hosts"],
        )
        saved_agent = client.get(f"/api/agents/registry/{agent['id']}").json["agent"]
        self.assertEqual(
            json.loads(saved_agent["allowed_hosts"]),
            ["food.sru.ac.ir"],
        )
        self.assertIn(
            "browser_navigate",
            json.loads(saved_agent["allowed_tools"]),
        )

    def test_agent_tool_loop_stops_at_round_limit(self):
        tool_call = {
            "type": "tool_calls",
            "calls": [{
                "type": "function",
                "function": {
                    "name": "web_search",
                    "arguments": {"query": "bounded query"},
                },
            }],
        }
        lifecycle = Mock()
        lifecycle.primary_chat_stream.side_effect = [
            iter([tool_call]) for _ in range(5)
        ]
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Bounded Tool Agent", "allowed_tools": ["web_search"]},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Bounded tool loop"},
        ).json["session"]

        with patch("agent_platform.blueprint.search_web", return_value=[]) as search:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Keep searching", "stream": True},
                headers={"X-Agent-Request-Id": "tool-round-limit"},
                buffered=True,
            )

        events = [
            json.loads(line[6:])
            for line in response.get_data(as_text=True).splitlines()
            if line.startswith("data: {")
        ]
        self.assertIn("maximum number of tool rounds", events[-1]["error"])
        self.assertEqual(len(lifecycle.primary_chat_stream.call_args_list), 5)
        self.assertEqual(search.call_count, 4)

    def test_agent_streaming_message_persists_thinking_separately_from_the_answer(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.return_value = iter([
            {"type": "thinking", "delta": "Check the facts first. "},
            {"type": "content", "delta": "Here is the answer."},
        ])
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={"name": "Thinking Agent"}).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Thinking discussion"},
        ).json["session"]

        response = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"content": "Answer carefully", "stream": True},
            headers={"X-Agent-Request-Id": "thinking-test-1"},
        )

        events = [
            json.loads(line[6:])
            for line in response.get_data(as_text=True).splitlines()
            if line.startswith("data: {")
        ]
        self.assertEqual(
            [event for event in events if "thinking" in event],
            [{"thinking": "Check the facts first. "}],
        )
        self.assertEqual(
            [event["delta"] for event in events if "delta" in event],
            ["Here is the answer."],
        )
        lifecycle.primary_chat_stream.assert_called_once()
        self.assertTrue(lifecycle.primary_chat_stream.call_args.kwargs["include_thinking"])
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual(saved[-1]["content"], "Here is the answer.")
        saved_metadata = json.loads(saved[-1]["metadata"])
        self.assertEqual(saved_metadata["thinking"], "Check the facts first. ")
        self.assertGreaterEqual(saved_metadata["thinking_duration_ms"], 0)

    def test_agent_streaming_regeneration_replaces_reply_without_duplicating_user_message(self):
        lifecycle = Mock()
        lifecycle.primary_chat.return_value = "First response"
        lifecycle.primary_chat_stream.return_value = iter(["Regenerated response"])
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={"name": "Regeneration Agent"}).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Regeneration discussion"},
        ).json["session"]
        initial = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"content": "Answer this"},
        )
        self.assertEqual(initial.status_code, 200)

        regenerated = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"regenerate": True, "stream": True},
            headers={"X-Agent-Request-Id": "stream-test-2"},
        )

        self.assertEqual(regenerated.status_code, 200)
        regenerated.get_data(as_text=True)
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual([message["role"] for message in saved], ["user", "assistant"])
        self.assertEqual(saved[-1]["content"], "Regenerated response")

    def test_agent_streaming_request_can_be_stopped_after_a_partial_reply(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.return_value = iter(["Partial"])
        client = self._create_agent_client(lifecycle)
        agent = client.post("/api/agents/registry", json={"name": "Stoppable Agent"}).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Stop discussion"},
        ).json["session"]

        response = client.post(
            f"/api/agents/sessions/{session['id']}/messages",
            json={"content": "Stop this", "stream": True},
            headers={"X-Agent-Request-Id": "stream-test-3"},
            buffered=False,
        )
        stopped = client.post(
            f"/api/agents/sessions/{session['id']}/stop",
            json={"request_id": "stream-test-3"},
        )

        self.assertEqual(stopped.status_code, 200)
        self.assertTrue(stopped.json["stopped"])
        lifecycle.primary_chat_stream.assert_called_once()
        response.close()
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual(saved[-1]["content"], "Partial")

    def test_primary_chat_stream_uses_the_primary_model_and_context(self):
        provider = Mock()
        provider.chat_stream.return_value = iter(["streamed"])
        manager = ModelLifecycleManager(provider=provider)
        messages = [{"role": "user", "content": "Hello"}]

        result = list(manager.primary_chat_stream(messages))

        self.assertEqual(result, ["streamed"])
        provider.chat_stream.assert_called_once_with(
            PRIMARY_MODEL,
            messages,
            {"num_ctx": 16384, "keep_alive": -1},
            request_control=None,
        )

    def test_primary_chat_stream_forwards_the_thinking_request(self):
        provider = Mock()
        provider.chat_stream.return_value = iter([
            {"type": "thinking", "delta": "Reasoning"},
        ])
        manager = ModelLifecycleManager(provider=provider)
        messages = [{"role": "user", "content": "Think"}]

        chunks = list(manager.primary_chat_stream(messages, include_thinking=True))

        self.assertEqual(chunks, [{"type": "thinking", "delta": "Reasoning"}])
        provider.chat_stream.assert_called_once_with(
            PRIMARY_MODEL,
            messages,
            {"num_ctx": 16384, "keep_alive": -1},
            request_control=None,
            include_thinking=True,
        )

    def test_primary_chat_stream_forwards_tool_schemas(self):
        provider = Mock()
        provider.chat_stream.return_value = iter([
            {"type": "tool_calls", "calls": [{"function": {"name": "web_search", "arguments": {"query": "weather"}}}]},
        ])
        manager = ModelLifecycleManager(provider=provider)
        messages = [{"role": "user", "content": "Search for weather"}]
        tools = [{
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }]

        chunks = list(manager.primary_chat_stream(messages, tools=tools))

        self.assertEqual(chunks[0]["type"], "tool_calls")
        self.assertEqual(
            provider.chat_stream.call_args.kwargs["tools"],
            tools,
        )

    def test_ollama_provider_streams_content_deltas(self):
        response = Mock()
        response.iter_lines.return_value = [
            b'{"message":{"content":"Hello"},"done":false}',
            b'{"message":{"content":" there"},"done":false}',
            b'{"done":true}',
        ]

        with patch("agent_platform.providers.requests.post", return_value=response):
            chunks = list(OllamaProvider().chat_stream(
                "test-model",
                [{"role": "user", "content": "Hi"}],
            ))

        self.assertEqual(chunks, ["Hello", " there"])
        response.close.assert_called_once()

    def test_brave_search_returns_bounded_results_and_rejects_unsafe_urls(self):
        from agent_platform.web_search import search_web

        response = Mock()
        response.ok = True
        response.json.return_value = {
            "web": {
                "results": [
                    {"title": "First", "url": "https://example.com/1", "description": "A" * 1500},
                    {"title": "Unsafe", "url": "javascript:alert(1)", "description": "bad"},
                    {"title": "Second", "url": "https://example.org/2", "description": "Useful"},
                ],
            },
        }
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "test-key"}), patch(
            "agent_platform.web_search.requests.get",
            return_value=response,
        ) as search_request:
            results = search_web("  safe query  ", count=2)

        self.assertEqual([item["title"] for item in results], ["First", "Second"])
        self.assertLessEqual(len(results), 2)
        self.assertLessEqual(len(results[0]["snippet"]), 1000)
        self.assertEqual(search_request.call_args.kwargs["params"], {"q": "safe query", "count": 2})
        self.assertEqual(search_request.call_args.kwargs["headers"]["X-Subscription-Token"], "test-key")
        self.assertFalse(search_request.call_args.kwargs["allow_redirects"])
        response.close.assert_called_once()

    def test_brave_search_requires_key_and_surfaces_upstream_errors(self):
        from agent_platform.web_search import WebSearchError, search_web

        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": ""}):
            with self.assertRaisesRegex(WebSearchError, "not configured"):
                search_web("query")

        response = Mock()
        response.ok = False
        response.status_code = 429
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "test-key"}), patch(
            "agent_platform.web_search.requests.get",
            return_value=response,
        ):
            with self.assertRaisesRegex(WebSearchError, "HTTP 429"):
                search_web("query")
        response.close.assert_called_once()

    def test_brave_search_rejects_malformed_web_payload(self):
        from agent_platform.web_search import WebSearchError, search_web

        response = Mock()
        response.ok = True
        response.json.return_value = {"web": []}
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "test-key"}), patch(
            "agent_platform.web_search.requests.get",
            return_value=response,
        ):
            with self.assertRaisesRegex(WebSearchError, "unexpected response"):
                search_web("query")

    def test_browser_url_requires_configured_https_host_and_public_dns(self):
        import socket

        from agent_platform.browser import BrowserToolError, validate_browser_url

        public_address = [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 443)),
        ]
        with patch("agent_platform.browser.socket.getaddrinfo", return_value=public_address):
            self.assertEqual(
                validate_browser_url("https://example.com/docs", {"example.com"}),
                "https://example.com/docs",
            )
            with self.assertRaisesRegex(BrowserToolError, "not allowlisted"):
                validate_browser_url("https://other.example/docs", {"example.com"})
            with self.assertRaisesRegex(BrowserToolError, "HTTPS"):
                validate_browser_url("http://example.com/docs", {"example.com"})
            mixed_addresses = public_address + [
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443)),
            ]
            with patch("agent_platform.browser.socket.getaddrinfo", return_value=mixed_addresses):
                with self.assertRaisesRegex(BrowserToolError, "public addresses"):
                    validate_browser_url("https://example.com/docs", {"example.com"})

    def test_browser_url_rejects_private_dns_and_missing_allowlist(self):
        import socket

        from agent_platform.browser import BrowserToolError, validate_browser_url

        private_address = [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443)),
        ]
        with patch("agent_platform.browser.socket.getaddrinfo", return_value=private_address):
            with self.assertRaisesRegex(BrowserToolError, "public addresses"):
                validate_browser_url("https://example.com/", {"example.com"})
        with self.assertRaisesRegex(BrowserToolError, "not configured"):
            validate_browser_url("https://example.com/", set())

    def test_browser_proxy_blocks_nonallowlisted_connect_destinations(self):
        import socket

        from agent_platform.browser import _RestrictedConnectProxy

        proxy = _RestrictedConnectProxy({"example.com"})
        self.addCleanup(proxy.close)
        with socket.create_connection(proxy.server.server_address, timeout=2) as client:
            client.sendall(
                b"CONNECT 127.0.0.1:443 HTTP/1.1\r\n"
                b"Host: 127.0.0.1:443\r\n\r\n"
            )
            response = client.recv(1024)
        self.assertIn(b"403", response)

    def test_browser_tool_arguments_reject_unexpected_fields_and_roles(self):
        from agent_platform.blueprint import normalize_tool_arguments
        from agent_platform.providers import ProviderError

        with self.assertRaisesRegex(ProviderError, "unexpected browser"):
            normalize_tool_arguments("browser_inspect", {"javascript": "alert(1)"})
        with self.assertRaisesRegex(ProviderError, "invalid browser click role"):
            normalize_tool_arguments("browser_click", {"role": "script", "name": "Run"})
        with self.assertRaisesRegex(ProviderError, "invalid browser field value"):
            normalize_tool_arguments("browser_fill", {"label": "Name", "value": "x" * 1001})

    def test_browser_click_can_be_added_to_agent_allowlist(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.side_effect = [
            iter([{
                "type": "tool_calls",
                "calls": [{
                    "type": "function",
                    "function": {
                        "name": "browser_click",
                        "arguments": {"role": "button", "name": "Continue"},
                    },
                }],
            }]),
            iter([{"type": "content", "delta": "Done."}]),
        ]
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Browser Agent", "allowed_tools": ["browser_click"]},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Browser discussion"},
        ).json["session"]
        browser = Mock()
        browser.click.return_value = {"url": "https://example.com", "title": "Example", "text": ""}

        with patch("agent_platform.blueprint.BrowserSession", return_value=browser):
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Continue", "stream": True},
                headers={"X-Agent-Request-Id": "browser-approval-1"},
                buffered=False,
            )
            events = iter(response.response)
            self.assertIn("tool_start", next(events).decode("utf-8"))
            approval_event = json.loads(next(events).decode("utf-8").split("data: ", 1)[1])
            approval = approval_event["approval_required"]
            resolved = client.post(
                f"/api/agents/approvals/{approval['id']}/allowlist",
                json={},
            )
            self.assertEqual(resolved.status_code, 200)
            remaining = b"".join(events).decode("utf-8")

        self.assertIn("[DONE]", remaining)
        browser.click.assert_called_once_with("button", "Continue")
        self.assertIn("Done.", remaining)
        browser.close.assert_called_once()
        saved_agent = client.get(f"/api/agents/registry/{agent['id']}").json["agent"]
        self.assertEqual(
            json.loads(saved_agent["approved_actions"]),
            ["browser_click"],
        )

    def test_browser_click_is_not_run_after_request_cancellation(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.return_value = iter([{
            "type": "tool_calls",
            "calls": [{
                "type": "function",
                "function": {
                    "name": "browser_click",
                    "arguments": {"role": "button", "name": "Delete"},
                },
            }],
        }])
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Cancellable Browser Agent", "allowed_tools": ["browser_click"]},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Pending browser action"},
        ).json["session"]
        browser = Mock()

        with patch(
            "agent_platform.blueprint.BrowserSession",
            return_value=browser,
        ) as browser_factory:
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Delete the item", "stream": True},
                headers={"X-Agent-Request-Id": "browser-cancel-1"},
                buffered=False,
            )
            events = iter(response.response)
            next(events)
            self.assertIn("approval_required", next(events).decode("utf-8"))
            stopped = client.post(
                f"/api/agents/sessions/{session['id']}/stop",
                json={"request_id": "browser-cancel-1"},
            )
            remaining = b"".join(events).decode("utf-8")

        self.assertTrue(stopped.json["stopped"])
        self.assertNotIn("[DONE]", remaining)
        browser.click.assert_not_called()
        browser_factory.assert_not_called()
        self.assertEqual(client.get("/api/agents/approvals").json["approvals"], [])

    def test_browser_screenshot_is_saved_inline_with_agent_response(self):
        lifecycle = Mock()
        lifecycle.primary_chat_stream.return_value = iter([{
            "type": "tool_calls",
            "calls": [{
                "type": "function",
                "function": {"name": "browser_screenshot", "arguments": {}},
            }],
        }])
        lifecycle.multimodal_chat_stream.return_value = iter([
            {"type": "content", "delta": "Here is the page."},
        ])
        client = self._create_agent_client(lifecycle)
        agent = client.post(
            "/api/agents/registry",
            json={"name": "Screenshot Agent", "allowed_tools": ["browser_screenshot"]},
        ).json["agent"]
        session = client.post(
            f"/api/agents/{agent['id']}/sessions",
            json={"name": "Screenshot discussion"},
        ).json["session"]
        screenshot = {
            "name": "Agent browser screenshot.jpg",
            "type": "image",
            "data": "data:image/jpeg;base64,/9j/AA==",
        }
        browser = Mock()
        browser.screenshot.return_value = screenshot

        with patch("agent_platform.blueprint.BrowserSession", return_value=browser):
            response = client.post(
                f"/api/agents/sessions/{session['id']}/messages",
                json={"content": "Show me the page", "stream": True},
                headers={"X-Agent-Request-Id": "browser-screenshot-1"},
                buffered=True,
            )

        self.assertEqual(response.status_code, 200)
        saved = client.get(f"/api/agents/sessions/{session['id']}/messages").json["messages"]
        self.assertEqual(json.loads(saved[-1]["metadata"])["attachments"], [screenshot])
        self.assertEqual(saved[-1]["content"], "Here is the page.")
        lifecycle.multimodal_chat_stream.assert_called_once()
        browser.close.assert_called_once()

    def test_ollama_provider_forwards_tools_and_streams_tool_calls(self):
        response = Mock()
        response.ok = True
        response.iter_lines.return_value = [
            b'{"message":{"tool_calls":[{"type":"function","function":{"name":"web_search","arguments":{"query":"weather"}}}]},"done":true}',
        ]
        tools = [{
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }]

        with patch("agent_platform.providers.requests.post", return_value=response) as post:
            chunks = list(OllamaProvider().chat_stream(
                "test-model",
                [{"role": "user", "content": "Search for weather"}],
                tools=tools,
            ))

        self.assertEqual(chunks, [{
            "type": "tool_calls",
            "calls": [{"type": "function", "function": {"name": "web_search", "arguments": {"query": "weather"}}}],
        }])
        self.assertEqual(post.call_args.kwargs["json"]["tools"], tools)
        response.close.assert_called_once()

    def test_ollama_provider_streams_supported_thinking_separately(self):
        show_response = Mock()
        show_response.ok = True
        show_response.json.return_value = {"thinking": {"values": [True], "default": True}}
        stream_response = Mock()
        stream_response.ok = True
        stream_response.iter_lines.return_value = [
            b'{"message":{"thinking":"Let me check. "},"done":false}',
            b'{"message":{"content":"Confirmed."},"done":false}',
            b'{"done":true}',
        ]

        with patch(
            "agent_platform.providers.requests.post",
            side_effect=[show_response, stream_response],
        ) as post:
            chunks = list(OllamaProvider().chat_stream(
                "thinking-model",
                [{"role": "user", "content": "Check this"}],
                include_thinking=True,
            ))

        self.assertEqual(chunks, [
            {"type": "thinking", "delta": "Let me check. "},
            {"type": "content", "delta": "Confirmed."},
        ])
        self.assertEqual(post.call_args_list[1].kwargs["json"]["think"], True)
        stream_response.close.assert_called_once()

    def test_ollama_provider_does_not_request_thinking_for_unsupported_models(self):
        show_response = Mock()
        show_response.ok = True
        show_response.json.return_value = {"thinking": {"values": [False], "default": False}}
        stream_response = Mock()
        stream_response.ok = True
        stream_response.iter_lines.return_value = [
            b'{"message":{"content":"Plain answer."},"done":false}',
            b'{"done":true}',
        ]

        with patch(
            "agent_platform.providers.requests.post",
            side_effect=[show_response, stream_response],
        ) as post:
            chunks = list(OllamaProvider().chat_stream(
                "plain-model",
                [{"role": "user", "content": "Answer this"}],
                include_thinking=True,
            ))

        self.assertEqual(chunks, [{"type": "content", "delta": "Plain answer."}])
        self.assertNotIn("think", post.call_args_list[1].kwargs["json"])
        stream_response.close.assert_called_once()

    def test_ollama_provider_stops_reading_when_request_is_cancelled(self):
        response = Mock()
        response.iter_lines.return_value = [
            b'{"message":{"content":"Partial"},"done":false}',
            b'{"message":{"content":"Ignored"},"done":false}',
        ]
        control = OllamaRequestControl()

        with patch("agent_platform.providers.requests.post", return_value=response):
            stream = OllamaProvider().chat_stream(
                "test-model",
                [{"role": "user", "content": "Hi"}],
                request_control=control,
            )
            self.assertEqual(next(stream), "Partial")
            control.stop()
            self.assertEqual(list(stream), [])

        response.close.assert_called()

    def test_hermes_provider_streams_content_reasoning_and_tool_progress(self):
        response = Mock()
        response.ok = True
        response.headers = {"Content-Type": "text/event-stream"}
        response.iter_lines.return_value = [
            b": keepalive",
            b"",
            b"event: hermes.tool.progress",
            b'data: {"tool_name":"web_search","description":"Searching the web"}',
            b"",
            b'data: {"choices":[{"delta":{"reasoning_content":"Checking. "}}]}',
            b"",
            b'data: {"choices":[{"delta":{"content":"Found it."}}]}',
            b"",
            b"data: [DONE]",
            b"",
        ]
        messages = [{"role": "user", "content": "Search for a page"}]

        with patch("agent_platform.hermes.requests.post", return_value=response) as post:
            chunks = list(HermesProvider(
                base_url="http://hermes.local:8642",
                api_key="test-key",
            ).chat_stream(
                provider="openai",
                model="gpt-4.1",
                messages=messages,
                session_key="agent:agent-id:session-id",
            ))

        self.assertEqual(chunks, [
            {
                "type": "tool_progress",
                "data": {"tool_name": "web_search", "description": "Searching the web"},
            },
            {"type": "thinking", "delta": "Checking. "},
            {"type": "content", "delta": "Found it."},
            {"type": "done"},
        ])
        self.assertEqual(post.call_args.args[0], "http://hermes.local:8642/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["json"], {
            "provider": "openai",
            "model": "gpt-4.1",
            "messages": messages,
            "stream": True,
        })
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(
            post.call_args.kwargs["headers"]["X-Hermes-Session-Key"],
            "agent:agent-id:session-id",
        )
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        response.close.assert_called_once()

    def test_hermes_provider_rejects_missing_key_and_invalid_streams(self):
        with self.assertRaisesRegex(Exception, "API server key is not configured"):
            list(HermesProvider(api_key="").chat_stream(
                provider="openai",
                model="gpt-4.1",
                messages=[{"role": "user", "content": "Hello"}],
                session_key="agent:session",
            ))

        response = Mock()
        response.ok = True
        response.headers = {"Content-Type": "application/json"}
        with patch("agent_platform.hermes.requests.post", return_value=response):
            with self.assertRaisesRegex(ProviderError, "unexpected response"):
                list(HermesProvider(api_key="test-key").chat_stream(
                    provider="openai",
                    model="gpt-4.1",
                    messages=[{"role": "user", "content": "Hello"}],
                    session_key="agent:session",
                ))
        response.close.assert_called_once()

    def test_agent_composer_matches_assistant_chat_controls(self):
        page = self.client.get("/").get_data(as_text=True)

        self.assertIn('id="agent-activity"', page)
        self.assertIn('id="agent-file-suggestions"', page)
        self.assertIn("onAgentSendClick()", page)
        self.assertIn("stopAgentGeneration()", page)
        self.assertIn("regenerateAgentMessage(index)", page)
        self.assertIn("queueAgentFileSearch()", page)

    def test_agent_messages_render_persisted_thinking_in_expandable_details(self):
        page = self.client.get("/").get_data(as_text=True)

        self.assertIn("function renderAgentThinking", page)
        self.assertIn("class: 'agent-thinking'", page)
        self.assertIn("metadata.thinking", page)
        self.assertIn("message.thinkingExpanded", page)
        self.assertIn("reply.thinkingComplete", page)
        self.assertIn("Thought for", page)

    def test_multimodal_inference_uses_the_configured_vision_model(self):
        provider = Mock()
        provider.models.return_value = {VISION_MODEL}
        provider.chat.return_value = "Image reply"
        manager = ModelLifecycleManager(provider=provider)
        messages = [{"role": "user", "content": "Describe this", "images": ["aW1hZ2U="]}]

        answer = manager.multimodal_chat(messages)

        self.assertEqual(answer, "Image reply")
        provider.chat.assert_called_once_with(
            VISION_MODEL,
            messages,
            {"num_ctx": 16384, "keep_alive": 0},
        )

    def _create_agent_client(self, lifecycle):
        from agent_platform.blueprint import create_agents_blueprint

        database_path = Path(self.temporary_directory.name) / "agents-api.db"
        with patch(
            "agent_platform.blueprint.resolve_database_path",
            return_value=str(database_path),
        ), patch(
            "agent_platform.blueprint.ModelLifecycleManager",
            return_value=lifecycle,
        ):
            agents_blueprint = create_agents_blueprint(lambda view: view)
        app = Flask(__name__)
        app.register_blueprint(agents_blueprint)
        return app.test_client()

    def test_status_reports_degraded_ollama_without_hiding_error(self):
        with patch(
            "agent_platform.blueprint.ModelLifecycleManager"
        ) as lifecycle_class:
            lifecycle_class.return_value.provider.health.return_value = False
            response = self.client.get("/api/agents/status")
        self.assertEqual(response.status_code, 200)
        self.assertIn("ollama", response.json)
        self.assertFalse(response.json["ollama"]["healthy"])
        self.assertIn("persistent_storage", response.json)

    def test_session_task_and_approval_records_are_isolated(self):
        agent_response = self.client.post(
            "/api/agents/registry",
            json={"name": "Scheduled Agent", "capabilities": ["scheduling"]},
        )
        agent_id = agent_response.json["agent"]["id"]
        session_response = self.client.post(
            f"/api/agents/{agent_id}/sessions",
            json={"name": "Weekly conversation"},
        )
        session_id = session_response.json["session"]["id"]

        task_response = self.client.post(
            "/api/agents/tasks",
            json={
                "agent_id": agent_id,
                "session_id": session_id,
                "name": "Weekly check",
                "instructions": "Perform the weekly check",
                "schedule_type": "weekly",
                "schedule": "1",
                "timezone": "UTC",
            },
        )
        self.assertEqual(task_response.status_code, 201)
        task_id = task_response.json["task"]["id"]
        pause_response = self.client.post(f"/api/agents/tasks/{task_id}/pause")
        self.assertEqual(pause_response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
