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

PANEL_DIR = Path(__file__).resolve().parents[1] / "panel"
sys.path.insert(0, str(PANEL_DIR))

import app as panel_app
from agent_platform.database import AgentPlatformDatabase, resolve_database_path
from agent_platform.inference import ModelLifecycleManager, PRIMARY_MODEL, VISION_MODEL
from agent_platform.providers import OllamaProvider, OllamaRequestControl


class AgentPlatformTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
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

    def test_unknown_capability_is_rejected(self):
        response = self.client.post(
            "/api/agents/registry",
            json={"name": "Invalid Agent", "capabilities": ["unknown"]},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("unknown", response.json["capabilities"])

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

    def test_agent_model_suggestions_use_installed_ollama_models(self):
        lifecycle = Mock()
        lifecycle.provider.models.return_value = {"zeta:latest", "alpha:7b"}
        client = self._create_agent_client(lifecycle)

        response = client.get("/api/agents/models")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["models"], ["alpha:7b", "zeta:latest"])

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

    def test_agent_composer_matches_assistant_chat_controls(self):
        page = self.client.get("/").get_data(as_text=True)

        self.assertIn('id="agent-activity"', page)
        self.assertIn('id="agent-file-suggestions"', page)
        self.assertIn("onAgentSendClick()", page)
        self.assertIn("stopAgentGeneration()", page)
        self.assertIn("regenerateAgentMessage(index)", page)
        self.assertIn("queueAgentFileSearch()", page)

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
