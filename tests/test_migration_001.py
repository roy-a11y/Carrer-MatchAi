"""The migration is verified only against disposable SQLite files."""
import importlib.util
from pathlib import Path
import sqlite3

import pytest


MIGRATION = Path(__file__).resolve().parents[1] / "migrations" / "001_add_job_candidate_fields.py"
spec = importlib.util.spec_from_file_location("migration_001", MIGRATION)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_additive_and_idempotent(tmp_path):
    db_path = tmp_path / "demo.db"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, title TEXT)")
        db.execute("CREATE TABLE candidates (id INTEGER PRIMARY KEY, name TEXT)")
        db.execute("INSERT INTO jobs VALUES (7, 'Python Engineer')")
        db.execute("INSERT INTO candidates VALUES (3, 'Demo')")

    backup = module.migrate(db_path)
    assert backup is not None and backup.is_file()
    with sqlite3.connect(backup) as db:
        assert {row[1] for row in db.execute("PRAGMA table_info(jobs)")} == {"id", "title"}
    with sqlite3.connect(db_path) as db:
        assert {"company", "is_remote"} <= {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
        assert "preferred_role" in {row[1] for row in db.execute("PRAGMA table_info(candidates)")}
        assert db.execute("SELECT id, title FROM jobs").fetchone() == (7, "Python Engineer")
        assert db.execute("SELECT id, name FROM candidates").fetchone() == (3, "Demo")
    assert module.migrate(db_path) is None
    assert len(list(tmp_path.glob("*.before_001_*.db"))) == 1


def test_missing_table_fails_without_backup(tmp_path):
    db_path = tmp_path / "demo.db"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY)")
    with pytest.raises(RuntimeError, match="candidates"):
        module.migrate(db_path)
    assert not list(tmp_path.glob("*.before_001_*.db"))
