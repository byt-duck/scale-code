"""Git-aware, citation-backed project memory for the experimental agent."""

from __future__ import annotations

import contextlib
import fcntl
import glob as globlib
import hashlib
import json
import os
import re
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator


SCHEMA_VERSION = 1
SUMMARY_TOKEN_BUDGET = int(os.environ.get("MEMORY_SUMMARY_TOKENS", "2000"))
SUMMARY_CHARS_PER_TOKEN = float(os.environ.get("CHARS_PER_TOKEN_ESTIMATE", "3.0"))
REPAIR_MAX_ROUNDS = int(os.environ.get("MEMORY_REPAIR_MAX_ROUNDS", "4"))
REPAIR_MAX_TOKENS = int(os.environ.get("MEMORY_REPAIR_MAX_TOKENS", "2000"))
MAX_SESSION_EVENTS = 20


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
        "name": "get_memory",
        "description": (
            "Fetch one complete, currently verified project-memory record by "
            "the ID shown in the injected MEMORY.md catalog or search results."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "search_memory",
        "description": (
            "Search current verified project-memory descriptors using exact "
            "words, paths, symbols, and phrases. Use this only when the "
            "injected catalog does not identify the needed memory."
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
            "Delete a project memory that current repository evidence no "
            "longer supports. Git preserves its history."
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


class MemoryManager:
    """Canonical, Git-aware record store with skill-like retrieval."""

    def __init__(
        self,
        workdir: Path,
        *,
        client: Any | None = None,
        model: str | None = None,
    ):
        self.workdir = workdir.resolve()
        self.client = client
        self.model = model
        self.enabled = False
        self.disabled_reason = ""
        self.warning_messages: list[str] = []
        self._session_records: dict[str, dict[str, Any]] | None = None
        self._pending_deletion_reasons: dict[str, str] = {}
        self._session_conflicts: tuple[str, ...] = ()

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
        self.lock_path = private_dir / "memory.lock"
        self.enabled = True

    @property
    def tools(self) -> list[dict[str, Any]]:
        return MEMORY_TOOLS if self.enabled else []

    def handlers(self) -> dict[str, Callable[..., str]]:
        if not self.enabled:
            return {}
        return {
            "store_memory": self.store_memory,
            "get_memory": self.get_memory,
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
            "file directly. Use `get_memory` for citations and full details.\n\n"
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
        if any(
            path == "mem/MEMORY.md" or path.startswith("mem/")
            for path in self._git_conflicts()
        ):
            self.warning_messages.append(
                "Memory summary not regenerated because mem/ has unresolved Git conflicts"
            )
            return
        selected = records if records is not None else self._load_records()
        self._atomic_text(self.summary_path, self._summary_text(selected))

    def summary(self) -> str:
        if not self.enabled or not self.summary_path.is_file():
            return ""
        if any(
            path == "mem/MEMORY.md" or path.startswith("mem/")
            for path in self._git_conflicts()
        ):
            return (
                "# Project Memory\n\n"
                "_Project memory has unresolved Git conflicts. Do not rely on "
                "the catalog until those conflicts are resolved._\n"
            )
        try:
            return self.summary_path.read_text(encoding="utf-8")
        except OSError:
            return ""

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
        """Quarantine stale records, repair them, then refresh the disk catalog."""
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
            with self._lock():
                self._record_path(record["id"]).unlink()
            self._pending_deletion_reasons[record["id"]] = reason
            return f"Memory deleted: {reason}"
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
            return f"Stored {record['id']}"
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
            return f"Updated {memory_id}"
        except Exception as error:
            return f"Error: {error}"

    def delete_memory(self, memory_id: str, reason: str) -> str:
        try:
            reason = reason.strip()
            if not reason:
                raise ValueError("reason must be non-empty")
            path = self._record_path(memory_id)
            with self._lock():
                if not path.is_file():
                    raise ValueError(f"Unknown memory: {memory_id}")
                self._load_record(memory_id)
                path.unlink()
                self._regenerate_summary()
            self._pending_deletion_reasons[memory_id] = reason
            return f"Deleted {memory_id}: {reason}"
        except Exception as error:
            return f"Error: {error}"

    def get_memory(self, memory_id: str) -> str:
        """Return one complete record after repeating freshness validation."""
        try:
            self.prepare()
            record = self._load_record(memory_id)
            if record.get("status") != "active":
                raise ValueError(
                    f"Memory {memory_id} is {record.get('status')} and cannot be used"
                )
            if not all(self._citation_is_current(item) for item in record["citations"]):
                raise ValueError(f"Memory {memory_id} has stale citations")
            return json.dumps(record, ensure_ascii=False, indent=2)
        except Exception as error:
            return f"Error: {error}"

    @staticmethod
    def _lexical_fields(record: dict[str, Any]) -> dict[str, str]:
        citations = " ".join(
            " ".join(
                value
                for value in (
                    str(citation.get("path", "")),
                    str(citation.get("symbol", "") or ""),
                )
                if value
            )
            for citation in record.get("citations", [])
        )
        return {
            "subject": record.get("subject", ""),
            "citations": citations,
            "claim": record.get("claim", ""),
            "reason": record.get("reason", ""),
        }

    def search_memory(self, query: str, limit: int = 5) -> str:
        """Return compact descriptors ranked by deterministic lexical overlap."""
        try:
            query = " ".join(query.strip().casefold().split())
            if not query:
                raise ValueError("query must be non-empty")
            limit = max(1, min(int(limit), 10))
            self.prepare()
            terms = set(re.findall(r"[\w./:-]+", query, flags=re.UNICODE))
            ranked = []
            for record in self._load_records():
                if record.get("status") != "active":
                    continue
                if not all(self._citation_is_current(item) for item in record["citations"]):
                    continue
                fields = {
                    name: " ".join(value.casefold().split())
                    for name, value in self._lexical_fields(record).items()
                }
                matched = {
                    name: {term for term in terms if term in text}
                    for name, text in fields.items()
                }
                covered = set().union(*matched.values()) if matched else set()
                exact = any(query in text for text in fields.values())
                if not exact and not covered:
                    continue
                matched_fields = [
                    name for name in ("subject", "citations", "claim", "reason")
                    if matched[name] or query in fields[name]
                ]
                score = (
                    int(exact),
                    len(covered),
                    len(matched["subject"]),
                    len(matched["citations"]),
                    len(matched["claim"]),
                    len(matched["reason"]),
                )
                ranked.append((score, record["id"], matched_fields, record))

            ranked.sort(key=lambda item: tuple(-part for part in item[0]) + (item[1],))
            results = [
                {
                    "id": record["id"],
                    "subject": record["subject"],
                    "claim": record["claim"],
                    "matched_fields": matched_fields,
                }
                for _, _, matched_fields, record in ranked[:limit]
            ]
            return json.dumps(
                {"mode": "lexical", "query": query, "results": results},
                ensure_ascii=False,
                indent=2,
            )
        except Exception as error:
            return f"Error: {error}"

    def _session_snapshot(self) -> dict[str, dict[str, Any]]:
        return {
            record["id"]: {
                "status": record.get("status", "needs_review"),
                "subject": record.get("subject", ""),
                "claim": record.get("claim", ""),
                "reason": record.get("reason", ""),
                "tombstone_reason": record.get("tombstone_reason"),
            }
            for record in self._load_records()
        }

    def start_session(self) -> list[str]:
        """Validate disk state and freeze the baseline used for delta events."""
        if not self.enabled:
            return []
        warnings = self.prepare()
        self._session_records = self._session_snapshot()
        self._session_conflicts = tuple(sorted(
            path for path in self._git_conflicts()
            if path == "mem/MEMORY.md" or path.startswith("mem/")
        ))
        # Startup repair is reflected in the snapshot itself; there is no older
        # in-session catalog to supersede.
        self._pending_deletion_reasons.clear()
        return warnings

    def reconcile_session(self) -> tuple[list[str], list[dict[str, str]]]:
        """Refresh disk state and describe changes relative to the last trace."""
        if not self.enabled:
            return [], []
        if self._session_records is None:
            return self.start_session(), []
        warnings = self.prepare()
        conflicts = tuple(sorted(
            path for path in self._git_conflicts()
            if path == "mem/MEMORY.md" or path.startswith("mem/")
        ))
        if conflicts:
            changed = conflicts != self._session_conflicts
            self._session_conflicts = conflicts
            if not changed:
                return warnings, []
            return warnings, [{
                "type": "conflict",
                "message": (
                    "Project memory has unresolved Git conflicts. Treat the "
                    "session-start catalog as potentially stale and use current "
                    "memory tools only after the conflicts are resolved."
                ),
            }]

        conflict_resolved = bool(self._session_conflicts)
        self._session_conflicts = ()

        previous = self._session_records
        current = self._session_snapshot()
        events: list[dict[str, str]] = []
        if conflict_resolved:
            events.append({
                "type": "conflict_resolved",
                "message": (
                    "Project-memory Git conflicts were resolved; current tools "
                    "are authoritative."
                ),
            })
        for memory_id in sorted(set(previous) | set(current)):
            old = previous.get(memory_id)
            new = current.get(memory_id)
            if old is None and new is not None and new["status"] == "active":
                events.append({
                    "type": "added",
                    "id": memory_id,
                    "claim": new["claim"],
                })
            elif old is not None and new is None:
                events.append({
                    "type": "deleted",
                    "id": memory_id,
                    "reason": self._pending_deletion_reasons.pop(
                        memory_id,
                        "The canonical record was removed from this worktree.",
                    ),
                })
            elif new is not None and new["status"] != "active":
                if old is None or old["status"] == "active":
                    events.append({
                        "type": "invalidated",
                        "id": memory_id,
                        "reason": (
                            new.get("tombstone_reason")
                            if new.get("status") == "tombstoned"
                            else "Citation validation failed; this record requires review."
                        ) or "Record requires review.",
                    })
            elif old is not None and new is not None and (
                old["status"] != new["status"]
                or old["subject"] != new["subject"]
                or old["claim"] != new["claim"]
                or old["reason"] != new["reason"]
            ):
                events.append({
                    "type": "updated",
                    "id": memory_id,
                    "claim": new["claim"],
                })

        self._session_records = current
        if len(events) > MAX_SESSION_EVENTS:
            events = [{
                "type": "catalog_stale",
                "message": (
                    f"{len(events)} project memories changed. Treat the session-start "
                    "catalog as stale and use search_memory/get_memory for current records."
                ),
            }]
        return warnings, events

    def acknowledge_traced_changes(self, memory_ids: set[str]) -> None:
        """Avoid duplicating changes already visible in primary tool-call history."""
        if not self.enabled or self._session_records is None or not memory_ids:
            return
        current = self._session_snapshot()
        for memory_id in memory_ids:
            self._pending_deletion_reasons.pop(memory_id, None)
            if memory_id in current:
                self._session_records[memory_id] = current[memory_id]
            else:
                self._session_records.pop(memory_id, None)
