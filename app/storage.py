import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .config import CORPUS_ID, DATA_DIR


def connect(data_dir: Path = DATA_DIR):
    data_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(data_dir / "metadata.sqlite3", timeout=15)
    db.execute("""CREATE TABLE IF NOT EXISTS corpus (
        corpus_id TEXT PRIMARY KEY, index_version TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS source_document (
        corpus_id TEXT NOT NULL, index_version TEXT NOT NULL, source_id TEXT NOT NULL, metadata TEXT NOT NULL,
        PRIMARY KEY (corpus_id, index_version, source_id))""")
    db.execute("""CREATE TABLE IF NOT EXISTS retrieval_log (
        request_id TEXT PRIMARY KEY, corpus_id TEXT NOT NULL, configuration TEXT NOT NULL,
        endpoint TEXT NOT NULL, elapsed_ms REAL NOT NULL, result_count INTEGER NOT NULL,
        status_code INTEGER NOT NULL)""")
    return db


def active_version(data_dir: Path = DATA_DIR) -> str | None:
    with closing(connect(data_dir)) as db:
        row = db.execute("SELECT index_version FROM corpus WHERE corpus_id = ?", (CORPUS_ID,)).fetchone()
        return row[0] if row else None


def publish(version: str, sources: list[dict], data_dir: Path = DATA_DIR) -> None:
    # The manifest rows and active pointer are switched in one SQL transaction.
    # The Chroma collection must already be complete before this function runs.
    with closing(connect(data_dir)) as db, db:
        db.executemany("INSERT INTO source_document VALUES (?, ?, ?, ?)",
                       [(CORPUS_ID, version, source["source_id"], json.dumps(source)) for source in sources])
        db.execute("INSERT INTO corpus VALUES (?, ?) ON CONFLICT(corpus_id) "
                   "DO UPDATE SET index_version = excluded.index_version", (CORPUS_ID, version))


def log_request(request_id: str, elapsed_ms: float, count: int, status: int, data_dir: Path = DATA_DIR) -> None:
    with closing(connect(data_dir)) as db, db:
        db.execute("INSERT INTO retrieval_log VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (request_id, CORPUS_ID, "A", "/ask", elapsed_ms, count, status))


def chroma_client(data_dir: Path = DATA_DIR):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(data_dir / "chroma"),
                                     settings=Settings(anonymized_telemetry=False))


def collection_name(version: str) -> str:
    return f"{CORPUS_ID}_v{version}"
