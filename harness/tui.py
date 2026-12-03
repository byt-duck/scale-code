#!/usr/bin/env python3
"""Rich terminal interface for the Scale Code agent harness."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

if __package__:
    from . import agent_loop as loop
    from . import agent_tools
else:
    import agent_loop as loop
    import agent_tools


ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
COMMANDS = {
    ":help": "Show commands and a suggested demo prompt",
    ":status": "Show model, workspace, memory, and context settings",
    ":clear": "Start a fresh conversation in the same workspace",
    ":save [path]": "Save the current conversation as JSON",
    ":quit": "Exit Scale Code",
}


def assistant_text(messages: list[dict]) -> str:
    """Return visible text from the latest assistant message."""
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content", [])
        if isinstance(content, str):
            return content
        pieces = []
        for block in content if isinstance(content, list) else []:
            if getattr(block, "type", None) == "text":
                pieces.append(str(getattr(block, "text", "")))
            elif isinstance(block, dict) and block.get("type") == "text":
                pieces.append(str(block.get("text", "")))
        return "\n".join(piece for piece in pieces if piece.strip())
    return ""


class RichTraceWriter(io.TextIOBase):
    """Turn the harness's compact diagnostic lines into a readable live trace."""

    def __init__(self, console: Console) -> None:
        self.console = console
        self.pending = ""

    def writable(self) -> bool:
        return True

    def write(self, value: str) -> int:
        self.pending += value
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self._render(line)
        return len(value)

    def flush(self) -> None:
        if self.pending:
            self._render(self.pending)
            self.pending = ""

    def _render(self, line: str) -> None:
        clean = ANSI_RE.sub("", line).strip()
        if not clean:
            return
        if clean.startswith("> "):
            label = Text("  ◆ ", style="bold yellow")
            label.append(clean[2:], style="yellow")
            self.console.print(label)
        elif clean.startswith("[memory]"):
            self.console.print(Text("  ◇ " + clean, style="magenta"))
        elif clean.startswith("[context]"):
            self.console.print(Text("  ◇ " + clean, style="blue"))
        elif clean.startswith("[permission]") or clean.startswith("[blocked]"):
            self.console.print(Text("  ! " + clean, style="bold red"))
        else:
            self.console.print(Text("    " + clean, style="dim"))


class ScaleCodeTUI:
    def __init__(self, *, console: Console | None = None) -> None:
        # Bind the default console to the terminal stream now. Rich otherwise
        # resolves sys.stdout lazily; run_task temporarily redirects stdout to
        # RichTraceWriter, so a lazy Console would print back into that writer
        # recursively until Python raises RecursionError.
        self.console = console or Console(file=sys.stdout)
        self.history: list[dict] = []
        agent_tools.ask_user = self._ask_permission

    def _ask_permission(self, tool_name: str, args: dict, reason: str) -> str:
        self.console.print(Panel(
            Group(
                Text(reason, style="bold yellow"),
                Text(f"{tool_name}({args})", style="dim"),
            ),
            title="Permission required",
            border_style="yellow",
        ))
        return "allow" if Confirm.ask("Allow this action?", default=False) else "deny"

    def status_table(self) -> Table:
        table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
        table.add_column(style="bold cyan", no_wrap=True)
        table.add_column()
        table.add_row("Model", str(loop.MODEL))
        table.add_row("Workspace", str(loop.WORKDIR))
        table.add_row(
            "Memory",
            str(loop.MEMORY.memory_dir) if loop.MEMORY.enabled
            else f"disabled ({loop.MEMORY.disabled_reason})",
        )
        table.add_row("Context", f"{loop.MODEL_CONTEXT_TOKENS:,} tokens")
        table.add_row("Server", str(loop.os.getenv("ANTHROPIC_BASE_URL", "local")))
        return table

    def show_banner(self) -> None:
        title = Text("SCALE CODE", style="bold bright_cyan")
        subtitle = Text("Nemotron coding agent", style="dim")
        self.console.print(Panel(
            Group(title, subtitle, Text(""), self.status_table()),
            border_style="cyan",
            padding=(1, 2),
        ))
        self.console.print(
            "[dim]Ask for a code change, or type [bold]:help[/bold] for demo commands.[/dim]\n"
        )

    def show_help(self) -> None:
        table = Table(title="Local commands", box=box.ROUNDED)
        table.add_column("Command", style="bold cyan", no_wrap=True)
        table.add_column("Action")
        for command, description in COMMANDS.items():
            table.add_row(command, description)
        self.console.print(table)
        self.console.print(Panel(
            "Inspect this repository, explain how the agent completion gate works, "
            "then add one focused unit test for an uncovered edge case and run it.",
            title="Suggested demonstration prompt",
            border_style="green",
        ))

    def save(self, requested_path: str = "") -> Path:
        if requested_path:
            path = Path(requested_path).expanduser()
            if not path.is_absolute():
                path = loop.WORKDIR / path
        else:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            path = loop.WORKDIR / ".scale-code" / f"transcript-{timestamp}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(loop.to_plain_data(self.history), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    def handle_command(self, query: str) -> bool:
        command, _, argument = query.partition(" ")
        if command in {":quit", ":q", ":exit"}:
            raise EOFError
        if command == ":help":
            self.show_help()
            return True
        if command == ":status":
            self.console.print(self.status_table())
            return True
        if command == ":clear":
            self.history.clear()
            self.console.clear()
            self.show_banner()
            self.console.print("[green]Started a fresh conversation.[/green]")
            return True
        if command == ":save":
            path = self.save(argument.strip())
            self.console.print(f"[green]Saved transcript:[/green] {path}")
            return True
        if query.startswith(":"):
            self.console.print(f"[red]Unknown command:[/red] {command}. Type :help.")
            return True
        return False

    def run_task(self, query: str) -> None:
        self.history.append({"role": "user", "content": query})
        trace = RichTraceWriter(self.console)
        try:
            with self.console.status(
                "[bold cyan]Nemotron is working…[/bold cyan]", spinner="dots"
            ):
                with redirect_stdout(trace):
                    outcome = loop.agent_loop(self.history)
                trace.flush()
        except Exception as error:
            # A server, SDK, tool, or rendering error should not terminate the
            # interactive session. Keep the partial transcript available so it
            # can be inspected, saved, or retried.
            trace.flush()
            self.console.print(Panel(
                f"{type(error).__name__}: {error}",
                title="Task failed",
                title_align="left",
                border_style="red",
                padding=(1, 2),
            ))
            self.console.print(
                "[dim]The session is still open. You can retry, use :status, "
                "or save the partial transcript with :save.[/dim]\n"
            )
            return

        response = assistant_text(self.history)
        if response:
            self.console.print(Panel(
                Markdown(response),
                title="Scale Code",
                title_align="left",
                border_style="green" if outcome.status == "complete" else "red",
                padding=(1, 2),
            ))
        else:
            self.console.print(Panel(
                outcome.message or "The model returned no visible final response.",
                title="Scale Code",
                border_style="yellow",
            ))

        status_style = "green" if outcome.status == "complete" else "red"
        validation = "passed" if outcome.validation_after_mutation else "not required/run"
        self.console.print(
            f"[{status_style}]● {outcome.status}[/{status_style}]  "
            f"[dim]{outcome.model_calls} model calls · "
            f"{outcome.successful_mutations} edits · validation {validation}[/dim]\n"
        )

    def run(self) -> None:
        self.show_banner()
        while True:
            try:
                query = Prompt.ask("[bold cyan]you[/bold cyan]").strip()
                if not query:
                    continue
                if self.handle_command(query):
                    continue
                self.run_task(query)
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]Session ended.[/dim]")
                return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    ScaleCodeTUI().run()


if __name__ == "__main__":
    main()
