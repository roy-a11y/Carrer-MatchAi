"""Add a stable, unique identifier for jobs managed by the seed file."""

import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parents[1] / "careermatch.db"
BACKUP_PATH = DB_PATH.with_name("careermatch.pre_seed_key_backup.db")


def migrate() -> None:
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    with sqlite3.connect(DB_PATH) as source, sqlite3.connect(BACKUP_PATH) as backup:
        source.backup(backup)

    connection = sqlite3.connect(DB_PATH)
    try:
        connection.execute("BEGIN IMMEDIATE")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
        if not columns:
            raise RuntimeError("Jobs table does not exist")
        if "seed_key" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN seed_key TEXT")
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_jobs_seed_key ON jobs (seed_key)"
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    print(f"Migration complete; backup: {BACKUP_PATH}")


if __name__ == "__main__":
    migrate()
