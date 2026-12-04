"""Create persistent agent memory tables without touching existing data."""
import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "careermatch.db"


def migrate() -> None:
    if not DB.is_file():
        raise FileNotFoundError(DB)
    with sqlite3.connect(DB) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""CREATE TABLE IF NOT EXISTS conversation_sessions (
                id VARCHAR(36) PRIMARY KEY,
                candidate_id INTEGER NOT NULL REFERENCES candidates(id),
                state JSON NOT NULL,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL
            )""")
            connection.execute("""CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY,
                session_id VARCHAR(36) NOT NULL REFERENCES conversation_sessions(id),
                role VARCHAR(16) NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at DATETIME NOT NULL
            )""")
            connection.execute("CREATE INDEX IF NOT EXISTS ix_conversation_sessions_candidate_id ON conversation_sessions(candidate_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS ix_conversation_messages_session_id ON conversation_messages(session_id)")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    print("Conversation tables ready")


if __name__ == "__main__":
    migrate()
