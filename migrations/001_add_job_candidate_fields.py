"""Add the original job and candidate fields without replacing existing data."""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "careermatch.db"
CHANGES = {
    "jobs": {"company": "TEXT", "is_remote": "BOOLEAN"},
    "candidates": {"preferred_role": "TEXT"},
}


def migrate(db_path: Path = DB_PATH) -> Path | None:
    """Apply missing columns once; return the backup path when changes were made."""
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with sqlite3.connect(db_path) as connection:
        missing: dict[str, dict[str, str]] = {}
        for table, columns in CHANGES.items():
            existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
            if not existing:
                raise RuntimeError(f"Expected table {table} does not exist")
            missing[table] = {name: kind for name, kind in columns.items() if name not in existing}

        if not any(missing.values()):
            return None

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup_path = db_path.with_name(f"{db_path.stem}.before_001_{stamp}.db")
        with sqlite3.connect(backup_path) as backup:
            connection.backup(backup)

        try:
            connection.execute("BEGIN IMMEDIATE")
            for table, columns in missing.items():
                for name, kind in columns.items():
                    connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    return backup_path


if __name__ == "__main__":
    backup = migrate()
    print(f"Migration complete; backup: {backup}" if backup else "Migration already applied")
