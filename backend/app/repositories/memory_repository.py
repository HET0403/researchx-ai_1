
import hashlib
import json
import os
import sqlite3

from pathlib import Path

from backend.app.schemas.research_memory import (
    MemoryCreateRequest,
    ResearchMemory,
)


class MemoryRepository:
    """
    Persistent SQLite repository for ResearchX research memories.

    Duplicate memories are identified by a deterministic fingerprint.
    """

    def __init__(self, database_path: str | Path | None = None):
        configured_path = (
            database_path
            or os.getenv(
                "RESEARCHX_MEMORY_DB",
                "data/research_memory.sqlite3",
            )
        )

        self.database_path = Path(configured_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    def _connect(self):
        connection = sqlite3.connect(
            str(self.database_path),
            timeout=30,
        )
        connection.row_factory = sqlite3.Row

        return connection

    def _initialize_database(self):
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS research_memories (
                    memory_id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL UNIQUE,
                    topic TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_memory_topic
                ON research_memories(topic)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_memory_type
                ON research_memories(memory_type)
                """
            )

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(value.casefold().split())

    def _fingerprint(self, request: MemoryCreateRequest) -> str:
        source_data = [
            source.model_dump(mode="json")
            for source in request.sources
        ]

        identity = {
            "topic": self._normalize(request.topic),
            "memory_type": request.memory_type.value,
            "content": self._normalize(request.content),
            "sources": source_data,
        }

        serialized = json.dumps(
            identity,
            sort_keys=True,
            ensure_ascii=False,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def _row_to_memory(self, row) -> ResearchMemory:
        return ResearchMemory(
            memory_id=row["memory_id"],
            fingerprint=row["fingerprint"],
            topic=row["topic"],
            memory_type=row["memory_type"],
            content=row["content"],
            sources=json.loads(row["sources"]),
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
        )

    def save(self, request: MemoryCreateRequest) -> ResearchMemory:
        fingerprint = self._fingerprint(request)

        memory_id = (
            "mem_" + fingerprint[:20]
        )

        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO research_memories (
                    memory_id,
                    fingerprint,
                    topic,
                    memory_type,
                    content,
                    sources,
                    metadata,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    fingerprint,
                    request.topic,
                    request.memory_type.value,
                    request.content,
                    json.dumps(
                        [
                            source.model_dump(mode="json")
                            for source in request.sources
                        ]
                    ),
                    json.dumps(
                        request.metadata,
                        sort_keys=True,
                    ),
                    __import__("datetime").datetime.now(
                        __import__("datetime").timezone.utc
                    ).isoformat(),
                ),
            )

            row = connection.execute(
                """
                SELECT * FROM research_memories
                WHERE fingerprint = ?
                """,
                (fingerprint,),
            ).fetchone()

        return self._row_to_memory(row)

    def get(self, memory_id: str) -> ResearchMemory | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM research_memories
                WHERE memory_id = ?
                """,
                (memory_id,),
            ).fetchone()

        return self._row_to_memory(row) if row else None

    def search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[ResearchMemory]:
        normalized_query = self._normalize(query)

        if not normalized_query:
            return []

        terms = list(dict.fromkeys(normalized_query.split()))

        conditions = []
        parameters = []

        for term in terms:
            conditions.append(
                "(LOWER(topic) LIKE ? OR LOWER(content) LIKE ?)"
            )
            pattern = f"%{term}%"
            parameters.extend([pattern, pattern])

        sql = f"""
            SELECT * FROM research_memories
            WHERE {" OR ".join(conditions)}
            ORDER BY created_at DESC
            LIMIT ?
        """

        parameters.append(limit)

        with self._connect() as connection:
            rows = connection.execute(
                sql,
                parameters,
            ).fetchall()

        return [
            self._row_to_memory(row)
            for row in rows
        ]

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM research_memories"
            ).fetchone()

        return row["total"]

    def delete(self, memory_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM research_memories
                WHERE memory_id = ?
                """,
                (memory_id,),
            )

        return cursor.rowcount > 0
