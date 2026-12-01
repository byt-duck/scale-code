"""Git-aware, citation-backed project memory for the experimental agent."""

from __future__ import annotations

import contextlib
import fcntl
import glob as globlib
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator


SCHEMA_VERSION = 1
INDEX_SCHEMA_VERSION = "1"
DEFAULT_EMBEDDING_MODEL = "/mnt/scratch/ckpt/BAAI-bge-small-en-v1.5"
DEFAULT_EMBEDDING_MODEL_ID = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DEFAULT_EMBEDDING_DIMENSION = 384
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
SUMMARY_TOKEN_BUDGET = int(os.environ.get("MEMORY_SUMMARY_TOKENS", "2000"))
SUMMARY_CHARS_PER_TOKEN = float(os.environ.get("CHARS_PER_TOKEN_ESTIMATE", "3.0"))
REPAIR_MAX_ROUNDS = int(os.environ.get("MEMORY_REPAIR_MAX_ROUNDS", "4"))
REPAIR_MAX_TOKENS = int(os.environ.get("MEMORY_REPAIR_MAX_TOKENS", "2000"))
RRF_K = 60
RETRIEVER_CANDIDATES = 20


MEMORY_TOOLS = [
    {
        "name": "store_memory",
        "description": (
            "Store a durable, code-specific project fact with citations to the "
            "repository evidence that supports it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string"},
                "claim": {"type": "string"},
                "reason": {"type": "string"},
                "citations": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "line_start": {
                                "type": "integer", "minimum": 1,
                                "description": "1-based inclusive start line",
                            },
                            "line_end": {
                                "type": "integer", "minimum": 1,
                                "description": "1-based inclusive end line",
                            },
                            "symbol": {"type": "string"},
                        },
                        "required": ["path", "line_start", "line_end"],
                    },
                },
            },
            "required": ["subject", "claim", "reason", "citations"],
        },
    },
    {
        "name": "search_memory",
        "description": (
            "Search verified project memories using exact text and semantic "
            "meaning. Use this when the injected summary suggests relevant "
            "knowledge or when prior project decisions may help."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "update_memory",
        "description": "Replace a project memory with a corrected, newly cited version.",
        "input_schema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "subject": {"type": "string"},
                "claim": {"type": "string"},
                "reason": {"type": "string"},
                "citations": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "line_start": {
                                "type": "integer", "minimum": 1,
                                "description": "1-based inclusive start line",
                            },
                            "line_end": {
                                "type": "integer", "minimum": 1,
                                "description": "1-based inclusive end line",
                            },
                            "symbol": {"type": "string"},
                        },
                        "required": ["path", "line_start", "line_end"],
                    },
                },
            },
            "required": ["memory_id", "subject", "claim", "reason", "citations"],
        },
    },
    {
        "name": "delete_memory",
        "description": (
            "Tombstone a project memory that current repository evidence no "
            "longer supports."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["memory_id", "reason"],
        },
    },
]


RESOLVE_MEMORY_TOOL = {
    "name": "resolve_memory",
    "description": "Finish revalidation of one changed project memory.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["keep", "update", "tombstone"]},
            "subject": {"type": "string"},
            "claim": {"type": "string"},
            "reason": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line_start": {
                            "type": "integer", "minimum": 1,
                            "description": "1-based inclusive start line",
                        },
                        "line_end": {
                            "type": "integer", "minimum": 1,
                            "description": "1-based inclusive end line",
                        },
                        "symbol": {"type": "string"},
                    },
                    "required": ["path", "line_start", "line_end"],
                },
            },
            "tombstone_reason": {"type": "string"},
        },
        "required": ["action"],
    },
}


MAINTENANCE_TOOLS = [
    {
        "name": "read_file",
        "description": "Read a repository file with optional zero-based line pagination.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
        },
    },
    {
        "name": "glob",
        "description": "Find repository files matching a glob pattern.",
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    },
    RESOLVE_MEMORY_TOOL,
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _semantic_text(record: dict[str, Any]) -> str:
    return (
        f"Subject: {record['subject'].strip()}\n"
        f"Claim: {record['claim'].strip()}\n"
        f"Reason: {record['reason'].strip()}"
    )


def _semantic_hash(record: dict[str, Any]) -> str:
    return _sha256_bytes(_semantic_text(record).encode("utf-8"))


def _normalized_claim(value: str) -> str:
    return " ".join(value.casefold().split())


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump())
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class SentenceTransformerEmbedder:
    """Lazy CPU-only wrapper around the pinned local BGE checkpoint."""

    def __init__(self, model_path: Path, threads: int = 8):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(max(1, threads))
        self.model = SentenceTransformer(
            str(model_path), device="cpu", local_files_only=True
        )

    def encode_documents(self, texts: list[str]):
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def encode_query(self, query: str):
        return self.encode_documents([QUERY_INSTRUCTION + query])[0]


class MemoryManager:
    """Canonical record store plus rebuildable lexical/vector retrieval index."""

    def __init__(
        self,
        workdir: Path,
        *,
        client: Any | None = None,
        model: str | None = None,
        embedder_factory: Callable[[], Any] | None = None,
    ):
        self.workdir = workdir.resolve()
        self.client = client
        self.model = model
        self.enabled = False
        self.disabled_reason = ""
        self.warning_messages: list[str] = []
        self.embedding_warning = ""
        self._embedding_load_attempted = False
        self._embedder = None

        root = self._git_output("rev-parse", "--show-toplevel")
        if not root:
            self.disabled_reason = "not a Git repository"
            return
        self.repo_root = Path(root).resolve()
        if self.repo_root != self.workdir:
            self.disabled_reason = (
                f"launch directory is not the Git root ({self.repo_root})"
            )
            return

        git_dir = self._git_output("rev-parse", "--absolute-git-dir")
        if not git_dir:
            self.disabled_reason = "could not locate Git metadata"
            return

        self.git_dir = Path(git_dir).resolve()
        self.memory_dir = self.repo_root / "mem"
        self.records_dir = self.memory_dir / "records"
        self.summary_path = self.memory_dir / "MEMORY.md"
        private_dir = self.git_dir / "scale-code"
        self.index_path = private_dir / "memory.sqlite3"
        self.lock_path = private_dir / "memory.lock"
        self.embedding_model_path = Path(
            os.environ.get("MEMORY_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        )
        self.embedding_model_id = os.environ.get(
            "MEMORY_EMBEDDING_MODEL_ID", DEFAULT_EMBEDDING_MODEL_ID
        )
        self.embedding_revision = os.environ.get(
            "MEMORY_EMBEDDING_REVISION", DEFAULT_EMBEDDING_REVISION
        )
        self.embedding_dimension = int(
            os.environ.get("MEMORY_EMBEDDING_DIMENSION", str(DEFAULT_EMBEDDING_DIMENSION))
        )
        self.embedding_threads = int(os.environ.get("MEMORY_EMBEDDING_THREADS", "8"))
        self._embedder_factory = embedder_factory or (
            lambda: SentenceTransformerEmbedder(
                self.embedding_model_path, self.embedding_threads
            )
        )
        self.enabled = True

    @property
    def tools(self) -> list[dict[str, Any]]:
        return MEMORY_TOOLS if self.enabled else []

    def handlers(self) -> dict[str, Callable[..., str]]:
        if not self.enabled:
            return {}
        return {
            "store_memory": self.store_memory,
            "search_memory": self.search_memory,
            "update_memory": self.update_memory,
            "delete_memory": self.delete_memory,
        }

    def _git_output(self, *args: str) -> str:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=self.workdir,
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.stdout.strip() if result.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def _head(self) -> str:
        return self._git_output("rev-parse", "HEAD") or "UNBORN"

    def _branch(self) -> str:
        return self._git_output("branch", "--show-current") or "DETACHED"

    @contextlib.contextmanager
    def _lock(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _atomic_json(self, path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            handle.write(payload)
            temporary = Path(handle.name)
        temporary.replace(path)

    def _atomic_text(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            handle.write(text)
            temporary = Path(handle.name)
        temporary.replace(path)

    def _safe_repo_path(self, raw_path: str) -> tuple[Path, str]:
        path = (self.repo_root / raw_path).resolve()
        if not path.is_relative_to(self.repo_root):
            raise ValueError(f"Citation escapes repository: {raw_path}")
        relative = path.relative_to(self.repo_root).as_posix()
        if relative == "mem" or relative.startswith("mem/"):
            raise ValueError("Memory records cannot cite generated memory files")
        return path, relative

    def _validated_citations(self, citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not citations:
            raise ValueError("At least one citation is required")
        validated = []
        for citation in citations:
            path, relative = self._safe_repo_path(str(citation.get("path", "")))
            if not path.is_file():
                raise ValueError(f"Citation file does not exist: {relative}")
            data = path.read_bytes()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(f"Citation is not UTF-8 text: {relative}") from error
            lines = text.splitlines()
            start = int(citation.get("line_start", 0))
            end = int(citation.get("line_end", 0))
            if start < 1 or end < start or end > len(lines):
                raise ValueError(
                    f"Invalid citation lines {start}-{end} for {relative} "
                    f"({len(lines)} lines)"
                )
            excerpt = "\n".join(lines[start - 1:end]).encode("utf-8")
            item = {
                "path": relative,
                "line_start": start,
                "line_end": end,
                "symbol": str(citation.get("symbol", "")).strip() or None,
                "excerpt_sha256": _sha256_bytes(excerpt),
                "file_sha256": _sha256_bytes(data),
            }
            validated.append(item)
        return validated

    def _record_path(self, memory_id: str) -> Path:
        if not re.fullmatch(r"mem-[A-Za-z0-9_-]+", memory_id):
            raise ValueError(f"Invalid memory id: {memory_id}")
        return self.records_dir / f"{memory_id}.json"

    def _validate_record_shape(
        self, record: Any, *, expected_id: str | None = None
    ) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise ValueError("record must be a JSON object")
        if record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported schema")
        memory_id = record.get("id")
        if not isinstance(memory_id, str) or not re.fullmatch(
            r"mem-[A-Za-z0-9_-]+", memory_id
        ):
            raise ValueError("invalid memory id")
        if expected_id and memory_id != expected_id:
            raise ValueError("record id does not match its filename")
        if record.get("status") not in {"active", "needs_review", "tombstoned"}:
            raise ValueError("invalid memory status")
        for field in ("subject", "claim", "reason"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(f"{field} must be a non-empty string")
        citations = record.get("citations")
        if not isinstance(citations, list) or not citations:
            raise ValueError("record must contain citations")
        for citation in citations:
            if not isinstance(citation, dict):
                raise ValueError("citation must be an object")
            for field in ("path", "excerpt_sha256", "file_sha256"):
                if not isinstance(citation.get(field), str) or not citation[field]:
                    raise ValueError(f"citation {field} is invalid")
            for field in ("line_start", "line_end"):
                if not isinstance(citation.get(field), int):
                    raise ValueError(f"citation {field} is invalid")
        return record

    def _load_records(self) -> list[dict[str, Any]]:
        if not self.records_dir.is_dir():
            return []
        records = []
        for path in sorted(self.records_dir.glob("mem-*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                records.append(
                    self._validate_record_shape(record, expected_id=path.stem)
                )
            except (OSError, ValueError, json.JSONDecodeError) as error:
                self.warning_messages.append(f"Could not load {path.name}: {error}")
        return records

    def _load_record(self, memory_id: str) -> dict[str, Any]:
        path = self._record_path(memory_id)
        if not path.is_file():
            raise ValueError(f"Unknown memory: {memory_id}")
        return self._validate_record_shape(
            json.loads(path.read_text(encoding="utf-8")), expected_id=memory_id
        )

    def _write_record(self, record: dict[str, Any]) -> None:
        self._atomic_json(self._record_path(record["id"]), record)

    def _git_conflicts(self) -> list[str]:
        output = self._git_output("diff", "--name-only", "--diff-filter=U")
        return [line for line in output.splitlines() if line]

    def _summary_text(self, records: list[dict[str, Any]]) -> str:
        active = sorted(
            (record for record in records if record.get("status") == "active"),
            key=lambda record: (record.get("subject", "").casefold(), record["id"]),
        )
        header = (
            "# Project Memory\n\n"
            "Generated from verified records in `mem/records/`. Do not edit this "
            "file directly. Use `search_memory` for citations and details.\n\n"
        )
        budget = max(512, int(SUMMARY_TOKEN_BUDGET * SUMMARY_CHARS_PER_TOKEN))
        chunks = [header]
        omitted = 0
        for record in active:
            chunk = f"- **{record['subject']}** (`{record['id']}`): {record['claim']}\n"
            if sum(len(item) for item in chunks) + len(chunk) > budget - 120:
                omitted += 1
            else:
                chunks.append(chunk)
        if omitted:
            chunks.append(
                f"\n_{omitted} additional verified memories omitted; use `search_memory`._\n"
            )
        if not active:
            chunks.append("_No active project memories._\n")
        return "".join(chunks)

    def _regenerate_summary(self, records: list[dict[str, Any]] | None = None) -> None:
        if not self.memory_dir.exists():
            return
        if any(path == "mem/MEMORY.md" or path.startswith("mem/") for path in self._git_conflicts()):
            self.warning_messages.append(
                "Memory summary not regenerated because mem/ has unresolved Git conflicts"
            )
            return
        self._atomic_text(self.summary_path, self._summary_text(records or self._load_records()))

    def summary(self) -> str:
        if not self.enabled or not self.summary_path.is_file():
            return ""
        try:
            return self.summary_path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def _load_embedder(self):
        if self._embedding_load_attempted:
            return self._embedder
        self._embedding_load_attempted = True
        try:
            self._embedder = self._embedder_factory()
        except Exception as error:
            self.embedding_warning = (
                f"Semantic memory unavailable ({type(error).__name__}: {error}); "
                "using lexical search only"
            )
            self._embedder = None
        return self._embedder

    def _connect(self) -> sqlite3.Connection:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            connection = sqlite3.connect(self.index_path)
            connection.row_factory = sqlite3.Row
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS metadata "
                    "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memories (
                        id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        subject TEXT NOT NULL,
                        claim TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        citations_text TEXT NOT NULL,
                        semantic_hash TEXT NOT NULL,
                        embedding BLOB,
                        embedding_dim INTEGER,
                        record_hash TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                        id UNINDEXED, subject, claim, reason, citations
                    )
                    """
                )
                return connection
            except sqlite3.DatabaseError:
                connection.close()
                if attempt:
                    raise
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup = self.index_path.with_name(
                    f"{self.index_path.name}.corrupt-{timestamp}"
                )
                if self.index_path.exists():
                    self.index_path.replace(backup)
                for suffix in ("-wal", "-shm"):
                    self.index_path.with_name(self.index_path.name + suffix).unlink(
                        missing_ok=True
                    )
                self.warning_messages.append(
                    f"Rebuilt corrupt memory index; old file saved as {backup.name}"
                )
        raise RuntimeError("Could not initialize memory index")

    def _record_hash(self, record: dict[str, Any]) -> str:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return _sha256_bytes(payload.encode("utf-8"))

    def _sync_index(self) -> None:
        if not self.enabled:
            return
        records = self._load_records()
        with self._connect() as connection:
            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
            embedding_identity = f"{self.embedding_model_id}@{self.embedding_revision}"
            reset_embeddings = (
                metadata.get("schema") != INDEX_SCHEMA_VERSION
                or metadata.get("embedding_identity") != embedding_identity
                or metadata.get("embedding_dimension") != str(self.embedding_dimension)
            )
            if reset_embeddings:
                connection.execute("UPDATE memories SET embedding = NULL, embedding_dim = NULL")

            existing = {
                row["id"]: row
                for row in connection.execute(
                    "SELECT id, semantic_hash, embedding, embedding_dim, record_hash FROM memories"
                )
            }
            current_ids = {record["id"] for record in records}
            for stale_id in set(existing) - current_ids:
                connection.execute("DELETE FROM memories WHERE id = ?", (stale_id,))

            active_needing_embeddings = []
            for record in records:
                if record.get("status") != "active":
                    continue
                old = existing.get(record["id"])
                if (
                    not old
                    or old["semantic_hash"] != _semantic_hash(record)
                    or old["embedding"] is None
                    or old["embedding_dim"] != self.embedding_dimension
                    or reset_embeddings
                ):
                    active_needing_embeddings.append(record)

            embedded: dict[str, bytes] = {}
            embedder = self._load_embedder() if active_needing_embeddings else self._embedder
            if active_needing_embeddings and embedder is not None:
                try:
                    vectors = embedder.encode_documents(
                        [_semantic_text(record) for record in active_needing_embeddings]
                    )
                    for record, vector in zip(active_needing_embeddings, vectors):
                        import numpy as np

                        array = np.asarray(vector, dtype=np.float32)
                        if array.shape != (self.embedding_dimension,):
                            raise ValueError(
                                f"Expected {self.embedding_dimension} embedding dimensions, "
                                f"got {array.shape}"
                            )
                        embedded[record["id"]] = array.tobytes()
                except Exception as error:
                    self.embedding_warning = (
                        f"Semantic indexing failed ({type(error).__name__}: {error}); "
                        "using lexical search only"
                    )

            connection.execute("DELETE FROM memory_fts")
            for record in records:
                citations_text = " ".join(
                    " ".join(
                        part for part in (citation.get("path"), citation.get("symbol")) if part
                    )
                    for citation in record.get("citations", [])
                )
                old = existing.get(record["id"])
                embedding = embedded.get(record["id"])
                embedding_dim = self.embedding_dimension if embedding is not None else None
                if embedding is None and old and old["semantic_hash"] == _semantic_hash(record):
                    embedding = old["embedding"]
                    embedding_dim = old["embedding_dim"]
                connection.execute(
                    """
                    INSERT INTO memories(
                        id, status, subject, claim, reason, citations_text,
                        semantic_hash, embedding, embedding_dim, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        status=excluded.status, subject=excluded.subject,
                        claim=excluded.claim, reason=excluded.reason,
                        citations_text=excluded.citations_text,
                        semantic_hash=excluded.semantic_hash,
                        embedding=excluded.embedding,
                        embedding_dim=excluded.embedding_dim,
                        record_hash=excluded.record_hash
                    """,
                    (
                        record["id"], record.get("status", "needs_review"),
                        record.get("subject", ""), record.get("claim", ""),
                        record.get("reason", ""), citations_text,
                        _semantic_hash(record), embedding, embedding_dim,
                        self._record_hash(record),
                    ),
                )
                if record.get("status") == "active":
                    connection.execute(
                        "INSERT INTO memory_fts(id, subject, claim, reason, citations) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            record["id"], record["subject"], record["claim"],
                            record["reason"], citations_text,
                        ),
                    )

            values = {
                "schema": INDEX_SCHEMA_VERSION,
                "branch": self._branch(),
                "head": self._head(),
                "embedding_identity": embedding_identity,
                "embedding_dimension": str(self.embedding_dimension),
            }
            connection.executemany(
                "INSERT INTO metadata(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                values.items(),
            )

    def _citation_is_current(self, citation: dict[str, Any]) -> bool:
        try:
            path, _ = self._safe_repo_path(citation["path"])
            data = path.read_bytes()
            if _sha256_bytes(data) != citation.get("file_sha256"):
                return False
            lines = data.decode("utf-8").splitlines()
            start = int(citation["line_start"])
            end = int(citation["line_end"])
            if start < 1 or end < start or end > len(lines):
                return False
            excerpt = "\n".join(lines[start - 1:end]).encode("utf-8")
            return _sha256_bytes(excerpt) == citation.get("excerpt_sha256")
        except (OSError, UnicodeDecodeError, KeyError, TypeError, ValueError):
            return False

    def _stale_active_records(self) -> list[dict[str, Any]]:
        return [
            record
            for record in self._load_records()
            if record.get("status") == "active"
            and (
                not record.get("citations")
                or not all(self._citation_is_current(item) for item in record["citations"])
            )
        ]

    def prepare(self) -> list[str]:
        """Quarantine stale records, repair them, then refresh summary and index."""
        if not self.enabled:
            return []
        self.warning_messages = []
        stale = self._stale_active_records()
        if stale:
            with self._lock():
                for record in stale:
                    current = self._load_record(record["id"])
                    if current.get("status") == "active":
                        current["status"] = "needs_review"
                        current["updated_at"] = _utc_now()
                        self._write_record(current)
            for record in stale:
                if not self._repair_record(self._load_record(record["id"])):
                    self.warning_messages.append(
                        f"Quarantined {record['id']}: automatic citation repair did not complete"
                    )
        with self._lock():
            self._regenerate_summary()
            self._sync_index()
        if self.embedding_warning:
            self.warning_messages.append(self.embedding_warning)
        return list(dict.fromkeys(self.warning_messages))

    def _maintenance_read(self, path: str, offset: int = 0, limit: int = 200) -> str:
        try:
            file_path, relative = self._safe_repo_path(path)
            lines = file_path.read_text(encoding="utf-8").splitlines()
            selected = lines[offset:offset + limit]
            prefix = f"{relative}, lines {offset + 1}-{offset + len(selected)}\n"
            suffix = ""
            if offset + limit < len(lines):
                suffix = f"\n... ({len(lines) - offset - limit} more lines)"
            return prefix + "\n".join(selected) + suffix
        except Exception as error:
            return f"Error: {error}"

    def _maintenance_glob(self, pattern: str) -> str:
        matches = sorted(
            match
            for match in globlib.glob(pattern, root_dir=self.repo_root, recursive=True)
            if (self.repo_root / match).resolve().is_relative_to(self.repo_root)
            and not (match == "mem" or match.startswith("mem/"))
        )
        return "\n".join(matches[:200]) if matches else "(no matches)"

    def _apply_resolution(self, record: dict[str, Any], arguments: dict[str, Any]) -> str:
        action = arguments.get("action")
        if action == "tombstone":
            reason = str(arguments.get("tombstone_reason", "")).strip()
            if not reason:
                raise ValueError("tombstone_reason is required")
            record["status"] = "tombstoned"
            record["tombstone_reason"] = reason
            record["updated_at"] = _utc_now()
            record["verified_at"] = _utc_now()
            record["verified_head"] = self._head()
            with self._lock():
                self._write_record(record)
            return "Memory tombstoned"
        if action not in {"keep", "update"}:
            raise ValueError(f"Unsupported resolution: {action}")
        subject = str(arguments.get("subject", record.get("subject", ""))).strip()
        claim = str(arguments.get("claim", record.get("claim", ""))).strip()
        reason = str(arguments.get("reason", record.get("reason", ""))).strip()
        citations = arguments.get("citations")
        if not subject or not claim or not reason or not citations:
            raise ValueError("subject, claim, reason, and citations are required")
        record.update(
            {
                "status": "active",
                "subject": subject,
                "claim": claim,
                "reason": reason,
                "citations": self._validated_citations(citations),
                "updated_at": _utc_now(),
                "verified_at": _utc_now(),
                "verified_head": self._head(),
                "tombstone_reason": None,
            }
        )
        with self._lock():
            self._write_record(record)
        return f"Memory {action} accepted"

    def _repair_record(self, record: dict[str, Any]) -> bool:
        if self.client is None or not self.model:
            return False
        last_issue = "maintenance model did not resolve the record"
        evidence = []
        for citation in record.get("citations", []):
            start = max(0, int(citation.get("line_start", 1)) - 6)
            span = max(
                20,
                int(citation.get("line_end", 1))
                - int(citation.get("line_start", 1))
                + 11,
            )
            evidence.append(
                self._maintenance_read(citation.get("path", ""), offset=start, limit=span)
            )
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    "A cited project memory became stale because at least one cited "
                    "file changed. Inspect the current repository using read_file and "
                    "glob. Then call resolve_memory exactly once. Choose keep only if "
                    "the claim remains supported, update if the durable fact changed, "
                    "or tombstone if it is no longer supported. All keep/update "
                    "resolutions must provide current citations.\n\nMemory:\n"
                    + json.dumps(record, ensure_ascii=False, indent=2)
                    + "\n\nCurrent evidence near the old citations:\n"
                    + "\n\n".join(evidence)
                ),
            }
        ]
        for round_index in range(REPAIR_MAX_ROUNDS):
            try:
                request = {
                    "model": self.model,
                    "system": (
                        f"You maintain cited coding-agent memory for {self.repo_root}. "
                        "Do not perform project work or modify files."
                    ),
                    "messages": messages,
                    "tools": MAINTENANCE_TOOLS if round_index == 0 else [RESOLVE_MEMORY_TOOL],
                    "max_tokens": REPAIR_MAX_TOKENS,
                }
                if round_index > 0:
                    request["tool_choice"] = {"type": "tool", "name": "resolve_memory"}
                response = self.client.messages.create(
                    **request,
                )
            except Exception as error:
                self.warning_messages.append(f"Memory repair request failed: {error}")
                return False
            messages.append({"role": "assistant", "content": response.content})
            results = []
            resolved = False
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                arguments = _plain(block.input)
                if block.name == "read_file":
                    output = self._maintenance_read(**arguments)
                    last_issue = "maintenance model only requested read_file"
                elif block.name == "glob":
                    output = self._maintenance_glob(**arguments)
                    last_issue = "maintenance model only requested glob"
                elif block.name == "resolve_memory":
                    try:
                        output = self._apply_resolution(record, arguments)
                        resolved = True
                    except Exception as error:
                        output = f"Error: {error}"
                        last_issue = output
                else:
                    output = f"Error: unknown maintenance tool {block.name}"
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": output}
                )
                if resolved:
                    break
            if resolved:
                return True
            if not results:
                text = " ".join(
                    getattr(block, "text", "")
                    for block in response.content
                    if getattr(block, "type", None) == "text"
                ).strip()
                if text:
                    last_issue = f"model returned text instead of a resolution: {text[:300]}"
                messages.append(
                    {
                        "role": "user",
                        "content": "Call resolve_memory now with the final validated decision.",
                    }
                )
            else:
                messages.append({"role": "user", "content": results})
        self.warning_messages.append(last_issue)
        return False

    def store_memory(
        self,
        subject: str,
        claim: str,
        reason: str,
        citations: list[dict[str, Any]],
    ) -> str:
        try:
            subject, claim, reason = subject.strip(), claim.strip(), reason.strip()
            if not subject or not claim or not reason:
                raise ValueError("subject, claim, and reason must be non-empty")
            validated = self._validated_citations(citations)
            with self._lock():
                for existing in self._load_records():
                    if (
                        existing.get("status") == "active"
                        and _normalized_claim(existing.get("claim", ""))
                        == _normalized_claim(claim)
                    ):
                        return f"Duplicate memory already exists: {existing['id']}"
                now = _utc_now()
                record = {
                    "schema_version": SCHEMA_VERSION,
                    "id": f"mem-{uuid.uuid4().hex[:12]}",
                    "status": "active",
                    "subject": subject,
                    "claim": claim,
                    "reason": reason,
                    "citations": validated,
                    "created_at": now,
                    "updated_at": now,
                    "verified_at": now,
                    "verified_head": self._head(),
                    "tombstone_reason": None,
                }
                self._write_record(record)
                self._regenerate_summary()
                self._sync_index()
            mode = "hybrid" if self._embedder is not None else "lexical-only"
            return f"Stored {record['id']} ({mode} index)"
        except Exception as error:
            return f"Error: {error}"

    def update_memory(
        self,
        memory_id: str,
        subject: str,
        claim: str,
        reason: str,
        citations: list[dict[str, Any]],
    ) -> str:
        try:
            record = self._load_record(memory_id)
            validated = self._validated_citations(citations)
            subject, claim, reason = subject.strip(), claim.strip(), reason.strip()
            if not subject or not claim or not reason:
                raise ValueError("subject, claim, and reason must be non-empty")
            record.update(
                {
                    "status": "active",
                    "subject": subject,
                    "claim": claim,
                    "reason": reason,
                    "citations": validated,
                    "updated_at": _utc_now(),
                    "verified_at": _utc_now(),
                    "verified_head": self._head(),
                    "tombstone_reason": None,
                }
            )
            with self._lock():
                self._write_record(record)
                self._regenerate_summary()
                self._sync_index()
            return f"Updated {memory_id}"
        except Exception as error:
            return f"Error: {error}"

    def delete_memory(self, memory_id: str, reason: str) -> str:
        try:
            if not reason.strip():
                raise ValueError("reason must be non-empty")
            record = self._load_record(memory_id)
            record.update(
                {
                    "status": "tombstoned",
                    "tombstone_reason": reason.strip(),
                    "updated_at": _utc_now(),
                    "verified_at": _utc_now(),
                    "verified_head": self._head(),
                }
            )
            with self._lock():
                self._write_record(record)
                self._regenerate_summary()
                self._sync_index()
            return f"Tombstoned {memory_id}"
        except Exception as error:
            return f"Error: {error}"

    def _fts_query(self, query: str) -> str:
        terms = re.findall(r"[\w./:-]+", query, flags=re.UNICODE)
        return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms[:20])

    def search_memory(self, query: str, limit: int = 5) -> str:
        try:
            query = query.strip()
            if not query:
                raise ValueError("query must be non-empty")
            limit = max(1, min(int(limit), 10))
            self.prepare()
            lexical: list[str] = []
            semantic: list[str] = []
            with self._connect() as connection:
                fts_query = self._fts_query(query)
                if fts_query:
                    lexical = [
                        row["id"]
                        for row in connection.execute(
                            "SELECT id FROM memory_fts WHERE memory_fts MATCH ? "
                            "ORDER BY bm25(memory_fts) LIMIT ?",
                            (fts_query, RETRIEVER_CANDIDATES),
                        )
                    ]
                embedder = self._load_embedder()
                if embedder is not None:
                    try:
                        import numpy as np

                        query_vector = np.asarray(
                            embedder.encode_query(query), dtype=np.float32
                        )
                        if query_vector.shape != (self.embedding_dimension,):
                            raise ValueError(
                                f"Expected {self.embedding_dimension} query dimensions, "
                                f"got {query_vector.shape}"
                            )
                        rows = connection.execute(
                            "SELECT id, embedding, embedding_dim FROM memories "
                            "WHERE status='active' AND embedding IS NOT NULL"
                        )
                        scores = []
                        for row in rows:
                            if row["embedding_dim"] != self.embedding_dimension:
                                continue
                            vector = np.frombuffer(row["embedding"], dtype=np.float32)
                            scores.append((float(np.dot(query_vector, vector)), row["id"]))
                        scores.sort(reverse=True)
                        semantic = [item[1] for item in scores[:RETRIEVER_CANDIDATES]]
                    except Exception as error:
                        self.embedding_warning = (
                            f"Semantic query failed ({type(error).__name__}: {error}); "
                            "using lexical search only"
                        )

            fused: dict[str, float] = {}
            sources: dict[str, set[str]] = {}
            for source, ranking in (("lexical", lexical), ("semantic", semantic)):
                for rank, memory_id in enumerate(ranking, start=1):
                    fused[memory_id] = fused.get(memory_id, 0.0) + 1.0 / (RRF_K + rank)
                    sources.setdefault(memory_id, set()).add(source)
            records = {record["id"]: record for record in self._load_records()}
            output = []
            for memory_id, _ in sorted(
                fused.items(), key=lambda item: (-item[1], item[0])
            ):
                record = records.get(memory_id)
                if not record or record.get("status") != "active":
                    continue
                if not all(self._citation_is_current(item) for item in record["citations"]):
                    continue
                output.append(
                    {
                        "id": memory_id,
                        "subject": record["subject"],
                        "claim": record["claim"],
                        "reason": record["reason"],
                        "citations": record["citations"],
                        "matched_by": sorted(sources.get(memory_id, set())),
                    }
                )
                if len(output) >= limit:
                    break
            mode = "hybrid" if semantic else "lexical-only"
            payload = {"mode": mode, "query": query, "results": output}
            if mode == "lexical-only" and self.embedding_warning:
                payload["warning"] = self.embedding_warning
            return json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
            )
        except Exception as error:
            return f"Error: {error}"
