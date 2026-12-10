from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
import uuid


DATABASE = Path(__file__).resolve().parent / ".data" / "prompts.sqlite3"


class LibraryError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@contextmanager
def library_connection():
    try:
        DATABASE.parent.mkdir(mode=0o700, exist_ok=True)
        with closing(sqlite3.connect(DATABASE, timeout=4)) as db, db:
            db.row_factory = sqlite3.Row
            if db.execute("PRAGMA user_version").fetchone()[0] < 1:
                migrate(db)
                db.commit()
            yield db
    except (OSError, sqlite3.Error) as error:
        raise LibraryError(503, "The local prompt database is unavailable. Check the project drive.") from error


def migrate(db):
    db.execute("BEGIN IMMEDIATE")
    db.execute("""
        CREATE TABLE IF NOT EXISTS prompts (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            version INTEGER NOT NULL DEFAULT 1
        )
    """)
    columns = {row[1] for row in db.execute("PRAGMA table_info(prompts)")}
    for name, kind in (("raw_transcript", "TEXT"), ("duration_seconds", "REAL"), ("refined_at", "TEXT")):
        if name not in columns:
            db.execute(f"ALTER TABLE prompts ADD COLUMN {name} {kind}")
    db.execute("PRAGMA user_version = 1")


def recording_id(value=None):
    if value is None:
        return str(uuid.uuid4())
    try:
        return str(uuid.UUID(value))
    except (TypeError, ValueError, AttributeError) as error:
        raise LibraryError(400, "Invalid recording ID.") from error


def get_recording(record_id):
    with library_connection() as db:
        row = db.execute("""
            SELECT raw_transcript AS text, duration_seconds AS duration
            FROM prompts WHERE id = ? AND raw_transcript IS NOT NULL
        """, (record_id,)).fetchone()
    return dict(row, recordingId=record_id) if row is not None else None


def prompt_title(text):
    return " ".join(text.strip().split())[:80]


def save_transcript(record_id, text, duration):
    with library_connection() as db:
        db.execute("""
            INSERT INTO prompts (id, title, body, tags, raw_transcript, duration_seconds)
            VALUES (?, ?, ?, '[]', ?, ?) ON CONFLICT(id) DO NOTHING
        """, (record_id, prompt_title(text), text, text, duration))


def save_refinement(record_id, text):
    with library_connection() as db:
        changed = db.execute("""
            UPDATE prompts SET title = ?, body = ?, version = version + 1,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now'),
                refined_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
            WHERE id = ? AND raw_transcript IS NOT NULL
        """, (prompt_title(text), text, record_id)).rowcount
        if not changed:
            raise LibraryError(404, "The recorded transcript was not found.")
