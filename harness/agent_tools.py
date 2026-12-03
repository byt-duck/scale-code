"""Tool schemas, implementations, dispatch, and permissions for the agent."""

from __future__ import annotations

import glob as globlib
import re
import subprocess
from functools import partial
from pathlib import Path


TOOLS = [
    {
        "name": "bash",
        "description": (
            "Run a shell command for execution and repository operations. "
            "Do not use this to view, create, or edit file contents; use "
            "read_file, write_file, or edit_file instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": (
            "View file contents, optionally selecting a line range with a "
            "zero-based offset and line limit. You do not have access to "
            "str_replace_editor; use read_file whenever you need to view a file."
        ),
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
        "name": "write_file",
        "description": (
            "Create a file or completely overwrite one with the supplied "
            "content. You do not have access to str_replace_editor; use "
            "write_file for new files and complete rewrites."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Surgically edit a file by replacing one exact old_text match. "
            "You do not have access to str_replace_editor; use edit_file for "
            "precise changes to existing files."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "glob",
        "description": "Find files matching a glob pattern; ** matches recursively.",
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    },
]


def safe_path(workdir: Path, path: str) -> Path:
    resolved = (workdir / path).resolve()
    if not resolved.is_relative_to(workdir):
        raise ValueError(f"Path escapes workspace: {path}")
    return resolved


def run_bash(command: str, *, workdir: Path) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(item in command for item in dangerous):
        return "Error: Dangerous command blocked"
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=workdir,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
        output = (result.stdout + result.stderr).strip()
        if result.returncode != 0:
            detail = output if output else "(no output)"
            return f"Error: command exited with status {result.returncode}\n{detail}"
        return output if output else "Command completed successfully (no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as error:
        return f"Error: {error}"


def run_read(
    path: str,
    limit: int | None = None,
    offset: int = 0,
    *,
    workdir: Path,
) -> str:
    try:
        lines = safe_path(workdir, path).read_text(encoding="utf-8").splitlines()
        if offset < 0:
            raise ValueError("offset must be non-negative")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive")
        selected = lines[offset:]
        if limit is not None and limit < len(selected):
            selected = selected[:limit] + [
                f"... ({len(lines) - offset - limit} more lines; "
                f"next offset: {offset + limit})"
            ]
        return "\n".join(selected)
    except Exception as error:
        return f"Error: {error}"


def run_write(path: str, content: str, *, workdir: Path) -> str:
    try:
        file_path = safe_path(workdir, path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as error:
        return f"Error: {error}"


def run_edit(path: str, old_text: str, new_text: str, *, workdir: Path) -> str:
    try:
        file_path = safe_path(workdir, path)
        text = file_path.read_text(encoding="utf-8")
        if old_text not in text:
            return f"Error: text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"
    except Exception as error:
        return f"Error: {error}"


def run_glob(pattern: str, *, workdir: Path) -> str:
    try:
        matches = sorted(
            {
                match
                for match in globlib.glob(pattern, root_dir=workdir, recursive=True)
                if (workdir / match).resolve().is_relative_to(workdir)
            }
        )
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(no matches)"
    except Exception as error:
        return f"Error: {error}"


def build_tool_handlers(workdir: Path) -> dict:
    """Bind every tool implementation to the agent's workspace."""
    return {
        "bash": partial(run_bash, workdir=workdir),
        "read_file": partial(run_read, workdir=workdir),
        "write_file": partial(run_write, workdir=workdir),
        "edit_file": partial(run_edit, workdir=workdir),
        "glob": partial(run_glob, workdir=workdir),
    }


DENY_LIST = [
    "rm -rf /",
    "sudo",
    "shutdown",
    "reboot",
    "mkfs",
    "dd if=",
    "> /dev/sda",
]

DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)


def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list"
    return None


def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))


def check_rules(tool_name: str, args: dict, workdir: Path) -> str | None:
    if tool_name in {"read_file", "write_file", "edit_file"}:
        path = (workdir / args.get("path", "")).resolve()
        if not path.is_relative_to(workdir):
            return "Accessing outside workspace"
        if tool_name in {"write_file", "edit_file"}:
            relative = path.relative_to(workdir)
            if relative == Path("mem") or Path("mem") in relative.parents:
                return "Directly modifying managed project memory; use memory tools"

    if tool_name == "bash":
        command = args.get("command", "")
        if contains_destructive_command(command) or any(
            keyword in command for keyword in ["rm ", "> /etc/", "chmod 777"]
        ):
            return "Potentially destructive command"
        if re.search(r"(?:^|[\s'\"])(?:\./)?mem/", command):
            return "Shell command may directly modify managed project memory"
    return None


def ask_user(tool_name: str, args: dict, reason: str) -> str:
    print(f"\n\033[33m[permission] {reason}\033[0m")
    print(f"   Tool: {tool_name}({args})")
    choice = input("   Allow? [y/N] ").strip().lower()
    return "allow" if choice in ("y", "yes") else "deny"


def check_permission(block, workdir: Path) -> bool:
    """Apply the hard deny list, contextual rules, and user approval gate."""
    if block.name == "bash":
        reason = check_deny_list(block.input.get("command", ""))
        if reason:
            print(f"\n\033[31m[blocked] {reason}\033[0m")
            return False

    reason = check_rules(block.name, block.input, workdir)
    if reason and ask_user(block.name, block.input, reason) == "deny":
        return False
    return True
