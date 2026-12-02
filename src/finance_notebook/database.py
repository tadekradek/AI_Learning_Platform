from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = Path(
    os.environ.get(
        "NOTEBOOK_DATABASE_PATH",
        str(PROJECT_ROOT / "data" / "notebook.sqlite3"),
    )
)
INITIAL_TOPICS = (
    "Linear Regression",
    "Black-Scholes Model",
    "Liability Driven Investment",
)
BLACK_SCHOLES_THEORY_TOPIC = "Theory"


@dataclass(frozen=True)
class Topic:
    id: int
    name: str
    parent_id: int | None


@dataclass(frozen=True)
class ChatEntry:
    id: int
    topic_id: int
    question: str
    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    created_at: str


def _connect(db_path: Path | str = DATABASE_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: Path | str = DATABASE_PATH) -> None:
    with _connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                parent_id INTEGER REFERENCES topics(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        seeded = connection.execute(
            "SELECT value FROM app_metadata WHERE key = 'initial_topics_seeded'"
        ).fetchone()
        if seeded is None:
            topic_count = connection.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
            if topic_count == 0:
                timestamp = datetime.now(timezone.utc).isoformat()
                connection.executemany(
                    "INSERT INTO topics (name, parent_id, created_at) VALUES (?, NULL, ?)",
                    ((name, timestamp) for name in INITIAL_TOPICS),
                )
            connection.execute(
                "INSERT INTO app_metadata (key, value) VALUES "
                "('initial_topics_seeded', 'true')"
            )
        theory_seeded = connection.execute(
            "SELECT value FROM app_metadata "
            "WHERE key = 'black_scholes_theory_seeded'"
        ).fetchone()
        if theory_seeded is None:
            black_scholes = connection.execute(
                "SELECT id FROM topics "
                "WHERE name = 'Black-Scholes Model' AND parent_id IS NULL "
                "ORDER BY id LIMIT 1"
            ).fetchone()
            if black_scholes is not None:
                theory_exists = connection.execute(
                    "SELECT 1 FROM topics WHERE name = ? AND parent_id = ?",
                    (BLACK_SCHOLES_THEORY_TOPIC, black_scholes["id"]),
                ).fetchone()
                if theory_exists is None:
                    timestamp = datetime.now(timezone.utc).isoformat()
                    connection.execute(
                        "INSERT INTO topics (name, parent_id, created_at) "
                        "VALUES (?, ?, ?)",
                        (
                            BLACK_SCHOLES_THEORY_TOPIC,
                            black_scholes["id"],
                            timestamp,
                        ),
                    )
            connection.execute(
                "INSERT INTO app_metadata (key, value) VALUES "
                "('black_scholes_theory_seeded', 'true')"
            )


def list_topics(db_path: Path | str = DATABASE_PATH) -> list[Topic]:
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT id, name, parent_id FROM topics ORDER BY id"
        ).fetchall()
    return [Topic(row["id"], row["name"], row["parent_id"]) for row in rows]


def get_topic(topic_id: int, db_path: Path | str = DATABASE_PATH) -> Topic | None:
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT id, name, parent_id FROM topics WHERE id = ?", (topic_id,)
        ).fetchone()
    if row is None:
        return None
    return Topic(row["id"], row["name"], row["parent_id"])


def get_topic_path(topic_id: int, db_path: Path | str = DATABASE_PATH) -> list[Topic]:
    path: list[Topic] = []
    current = get_topic(topic_id, db_path)
    while current is not None:
        path.append(current)
        if current.parent_id is None:
            break
        current = get_topic(current.parent_id, db_path)
    path.reverse()
    return path


def create_topic(
    name: str,
    parent_id: int | None,
    db_path: Path | str = DATABASE_PATH,
) -> Topic:
    normalized_name = name.strip()
    if not normalized_name:
        raise ValueError("Component name cannot be empty.")

    timestamp = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as connection:
        cursor = connection.execute(
            "INSERT INTO topics (name, parent_id, created_at) VALUES (?, ?, ?)",
            (normalized_name, parent_id, timestamp),
        )
        topic_id = cursor.lastrowid
    if topic_id is None:
        raise RuntimeError("The new topic was not assigned an ID.")
    return Topic(topic_id, normalized_name, parent_id)


def delete_topic(topic_id: int, db_path: Path | str = DATABASE_PATH) -> bool:
    with _connect(db_path) as connection:
        cursor = connection.execute("DELETE FROM topics WHERE id = ?", (topic_id,))
    return cursor.rowcount == 1


def get_history(
    topic_id: int,
    limit: int | None = None,
    db_path: Path | str = DATABASE_PATH,
) -> list[ChatEntry]:
    query = "SELECT * FROM chat_history WHERE topic_id = ? ORDER BY id DESC"
    parameters: tuple[int, ...] = (topic_id,)
    if limit is not None:
        if limit < 1:
            raise ValueError("History limit must be greater than zero.")
        query += " LIMIT ?"
        parameters = (topic_id, limit)

    with _connect(db_path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    rows.reverse()
    return [
        ChatEntry(
            id=row["id"],
            topic_id=row["topic_id"],
            question=row["question"],
            answer=row["answer"],
            model=row["model"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            created_at=row["created_at"],
        )
        for row in rows
    ]


def save_chat_entry(
    topic_id: int,
    question: str,
    answer: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    db_path: Path | str = DATABASE_PATH,
) -> ChatEntry:
    timestamp = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO chat_history
                (topic_id, question, answer, model, input_tokens, output_tokens, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (topic_id, question, answer, model, input_tokens, output_tokens, timestamp),
        )
        entry_id = cursor.lastrowid
    if entry_id is None:
        raise RuntimeError("The chat history entry was not assigned an ID.")
    return ChatEntry(
        entry_id,
        topic_id,
        question,
        answer,
        model,
        input_tokens,
        output_tokens,
        timestamp,
    )


def delete_chat_entry(
    entry_id: int,
    topic_id: int,
    db_path: Path | str = DATABASE_PATH,
) -> bool:
    with _connect(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM chat_history WHERE id = ? AND topic_id = ?",
            (entry_id, topic_id),
        )
    return cursor.rowcount == 1
