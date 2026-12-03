"""Build the system context injected into each primary model request."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol, Sequence


class MemoryContext(Protocol):
    """The small part of MemoryManager needed for prompt construction."""

    enabled: bool
    disabled_reason: str
    memory_dir: Path

    def summary(self) -> str: ...


class ContextBuilder:
    """Construct stable session instructions plus current verified memory."""

    def __init__(
        self,
        *,
        workdir: Path,
        project_root: Path,
        tools: Sequence[dict[str, Any]],
        memory: MemoryContext,
        environment: str | None = None,
    ) -> None:
        self.workdir = workdir.resolve()
        self.project_root = project_root.resolve()
        self.tools = tools
        self.memory = memory
        self.environment = environment or self._detect_environment()
        # This portion is deliberately fixed for the lifetime of one session.
        self._startup_context = self._build_startup_context()
        self._session_context: str | None = None

    @staticmethod
    def _detect_environment() -> str:
        if os.name == "nt":
            return (
                "Windows; bash runs through cmd.exe, so use cmd.exe syntax and "
                "prefer dedicated file tools"
            )
        return "Unix-like; bash runs through the system shell"

    def _tool_list(self) -> str:
        lines = []
        for tool in self.tools:
            name = str(tool.get("name", "unknown"))
            description = " ".join(str(tool.get("description", "")).split())
            lines.append(f"- {name}: {description or 'No description provided.'}")
        return "\n".join(lines)

    def _build_startup_context(self) -> str:
        documentation = self.project_root / "README.md"
        return (
            "You are an expert coding assistant. Help users with coding tasks by "
            "reading files, executing commands, editing code, and writing files.\n\n"
            "Workspace:\n"
            f"- Root: {self.workdir}\n"
            f"- Environment: {self.environment}\n\n"
            "Available tools:\n"
            f"{self._tool_list()}\n\n"
            "Guidelines:\n"
            "- Use bash for shell commands and repository operations.\n"
            "- You do NOT have access to `str_replace_editor`. Whenever you "
            "need to view, create, or edit a file, you must strictly use "
            "`read_file`, `write_file`, or `edit_file`, respectively. Never "
            "invent or call `str_replace_editor`.\n"
            "- Use glob to find files and read_file to inspect them before editing.\n"
            "- Use edit_file for precise changes whose old text matches exactly.\n"
            "- Use write_file for new files or complete rewrites.\n"
            "- Use tools to perform the task; do not merely describe proposed work.\n"
            "- For a requested code change, act promptly: inspect only the relevant "
            "files, then use edit_file or write_file. Do not spend an entire response "
            "planning without taking action.\n"
            "- A code-change task is not complete until a file was successfully "
            "changed and focused validation was run after the final change. If a tool "
            "fails, correct the call and continue.\n"
            "- When summarizing, answer directly instead of using a tool to display the summary.\n"
            "- Be concise and show file paths clearly.\n"
            "- Older tool outputs may be replaced by references under "
            ".scale-code/tool-results. Retrieve only relevant lines with read_file "
            "using offset and limit, or search the referenced file with bash and rg.\n\n"
            "Documentation:\n"
            f"- Harness documentation: {documentation}\n"
            "- Read it when the user asks about harness features, configuration, or setup."
        )

    def _memory_context(self) -> str:
        if not self.memory.enabled:
            reason = self.memory.disabled_reason or "unavailable"
            return f"Project memory:\n- Disabled for this session: {reason}."

        instructions = (
            "Project memory:\n"
            f"- Canonical records are Git-tracked under {self.memory.memory_dir}.\n"
            "- MEMORY.md is generated; never edit it or mem/records directly.\n"
            "- The catalog below is a session-start snapshot. Later "
            "<project-memory-event> messages supersede it.\n"
            "- Store only durable, actionable, code-specific facts.\n"
            "- Every stored or updated fact must cite current repository evidence.\n"
            "- Use get_memory with a catalog ID before relying on its full details.\n"
            "- Use search_memory only when the bounded catalog omits or does not "
            "identify the needed entry.\n"
            "- Use update_memory when a fact changes and delete_memory when current "
            "code no longer supports it. Deleted records remain recoverable in Git."
        )
        summary = self.memory.summary().strip()
        if not summary:
            return instructions + "\n\nVerified project memory:\n_No active project memories._"
        return instructions + "\n\nVerified project memory:\n" + summary

    def build(self) -> str:
        """Return the byte-stable system context cached at session startup."""
        if self._session_context is None:
            self._session_context = self._startup_context + "\n\n" + self._memory_context()
        return self._session_context


def append_memory_events(
    messages: list[dict[str, Any]], events: list[dict[str, Any]]
) -> None:
    """Append compact memory changes to the latest user-side trace message."""
    if not events:
        return
    text = (
        "<project-memory-event>\n"
        + json.dumps(events, ensure_ascii=False, separators=(",", ":"))
        + "\n</project-memory-event>"
    )
    if messages and messages[-1].get("role") == "user":
        content = messages[-1].get("content")
        if isinstance(content, str):
            messages[-1]["content"] = content + "\n\n" + text
            return
        if isinstance(content, list):
            content.append({"type": "text", "text": text})
            return
    messages.append({"role": "user", "content": text})
