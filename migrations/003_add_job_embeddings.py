"""Add persistent embeddings without changing existing job or candidate rows."""
import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "careermatch.db"


def migrate():
    if not DB.is_file():
        raise FileNotFoundError(DB)
    with sqlite3.connect(DB) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS job_embeddings (
                    job_id INTEGER NOT NULL REFERENCES jobs(id),
                    embedding_model VARCHAR(200) NOT NULL,
                    vector JSON NOT NULL,
                    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
                    content_hash VARCHAR(64) NOT NULL,
                    updated_at DATETIME NOT NULL,
                    PRIMARY KEY (job_id, embedding_model)
                )
            """)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    print("job_embeddings table ready")


if __name__ == "__main__":
    migrate()
