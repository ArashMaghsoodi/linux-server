import os
import sqlite3
import warnings
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    avatar TEXT NOT NULL DEFAULT 'AG',
    description TEXT NOT NULL DEFAULT '',
    system_prompt TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT 'ollama',
    model TEXT NOT NULL DEFAULT 'qwen3.5:2b',
    model_parameters TEXT NOT NULL DEFAULT '{}',
    context_configuration TEXT NOT NULL DEFAULT '{}',
    capabilities TEXT NOT NULL DEFAULT '[]',
    allowed_tools TEXT NOT NULL DEFAULT '[]',
    allowed_hosts TEXT NOT NULL DEFAULT '[]',
    approved_actions TEXT NOT NULL DEFAULT '[]',
    skills TEXT NOT NULL DEFAULT '[]',
    memory_settings TEXT NOT NULL DEFAULT '{}',
    autonomy_level TEXT NOT NULL DEFAULT 'bounded',
    approval_policy TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'offline',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    name TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(agent_id) REFERENCES agents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_memories (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    category TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    UNIQUE(agent_id, category, key)
);

CREATE TABLE IF NOT EXISTS workflows (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    objective TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    is_current INTEGER NOT NULL DEFAULT 1,
    definition TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(agent_id) REFERENCES agents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    workflow_id TEXT,
    name TEXT NOT NULL,
    instructions TEXT NOT NULL,
    schedule_type TEXT NOT NULL,
    schedule TEXT NOT NULL,
    timezone TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    next_run_at TEXT,
    last_run_at TEXT,
    last_success_at TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(agent_id) REFERENCES agents(id) ON DELETE CASCADE,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS task_executions (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    lease_owner TEXT,
    lease_until TEXT,
    checkpoint TEXT NOT NULL DEFAULT '{}',
    result TEXT,
    error TEXT,
    started_at TEXT,
    completed_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(task_id) REFERENCES scheduled_tasks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    session_id TEXT,
    task_id TEXT,
    execution_id TEXT,
    action TEXT NOT NULL,
    risk TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    expires_at TEXT,
    resolved_at TEXT,
    resolution TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(agent_id) REFERENCES agents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    resource_type TEXT,
    resource_id TEXT,
    details TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_agent ON sessions(agent_id);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_agent ON scheduled_tasks(agent_id);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status);
"""


class AgentPlatformDatabase:
    def __init__(self, path):
        self.path = str(path)
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, mode=0o700, exist_ok=True)

    def connect(self):
        if self.path != ":memory:":
            try:
                descriptor = os.open(
                    self.path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
            except FileExistsError:
                os.chmod(self.path, 0o600)
            else:
                os.close(descriptor)

        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 30000")
            connection.execute("PRAGMA journal_mode = WAL")
            if self.path != ":memory:":
                for suffix in ("", "-wal", "-shm"):
                    database_file = f"{self.path}{suffix}"
                    if os.path.exists(database_file):
                        os.chmod(database_file, 0o600)
        except (OSError, sqlite3.Error):
            connection.close()
            raise
        return connection

    def migrate(self):
        connection = self.connect()
        try:
            connection.executescript(SCHEMA)
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(agents)").fetchall()
            }
            if "skills" not in columns:
                connection.execute(
                    "ALTER TABLE agents ADD COLUMN skills TEXT NOT NULL DEFAULT '[]'"
                )
            if "approved_actions" not in columns:
                connection.execute(
                    "ALTER TABLE agents ADD COLUMN approved_actions TEXT NOT NULL DEFAULT '[]'"
                )
            if "allowed_hosts" not in columns:
                connection.execute(
                    "ALTER TABLE agents ADD COLUMN allowed_hosts TEXT NOT NULL DEFAULT '[]'"
                )
            session_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "pinned" not in session_columns:
                connection.execute(
                    "ALTER TABLE sessions ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0"
                )
        finally:
            connection.close()


def resolve_database_path():
    configured = os.environ.get("AGENT_PLATFORM_DB")
    if configured:
        return Path(configured).expanduser()

    persistent_root = os.environ.get("PERSISTENT_STORAGE_ROOT", "/persistent-storage")
    fallback = Path.home() / "bot-server" / "agent-platform.db"
    persistent = Path(persistent_root)
    if persistent.exists():
        database_directory = persistent / "linux-server"
        try:
            database_directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        except PermissionError:
            pass
        else:
            if os.access(database_directory, os.W_OK | os.X_OK):
                return database_directory / "agent-platform.db"

        warnings.warn(
            f"Persistent agent database directory {database_directory} is not "
            f"writable; using runner-local fallback {fallback}. This path may "
            "not persist across runner replacements.",
            RuntimeWarning,
            stacklevel=2,
        )

    return fallback
