import tempfile
import unittest
from pathlib import Path

from harness.agent_context import ContextBuilder, append_memory_events


class FakeMemory:
    def __init__(self, root: Path, *, enabled: bool = True):
        self.enabled = enabled
        self.disabled_reason = "not a Git repository" if not enabled else ""
        self.memory_dir = root / "mem"
        self.summary_text = "# Project Memory\n\n- **Policy**: Approval is required."

    def summary(self) -> str:
        return self.summary_text


TOOLS = [
    {"name": "read_file", "description": "Read file contents."},
    {"name": "store_memory", "description": "Store a cited project fact."},
]


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "README.md").write_text("# Harness\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def test_builds_minimal_startup_context_with_tools_and_environment(self):
        context = ContextBuilder(
            workdir=self.root,
            project_root=self.root,
            tools=TOOLS,
            memory=FakeMemory(self.root),
            environment="Test Unix environment",
        ).build()

        self.assertTrue(context.startswith("You are an expert coding assistant."))
        self.assertIn(f"- Root: {self.root}", context)
        self.assertIn("- Environment: Test Unix environment", context)
        self.assertIn("- read_file: Read file contents.", context)
        self.assertIn("- store_memory: Store a cited project fact.", context)
        self.assertIn(f"- Harness documentation: {self.root / 'README.md'}", context)
        self.assertIn(".scale-code/tool-results", context)
        self.assertIn("You do NOT have access to `str_replace_editor`", context)
        self.assertIn("`read_file`, `write_file`, or `edit_file`", context)

    def test_caches_session_start_memory_byte_for_byte(self):
        memory = FakeMemory(self.root)
        builder = ContextBuilder(
            workdir=self.root,
            project_root=self.root,
            tools=TOOLS,
            memory=memory,
        )
        first = builder.build()
        self.assertIn("Approval is required", first)

        memory.summary_text = "# Project Memory\n\n- **Policy**: Approval was removed."
        second = builder.build()
        self.assertIs(first, second)
        self.assertEqual(first, second)
        self.assertIn("Approval is required", second)
        self.assertNotIn("Approval was removed", second)
        self.assertIn("session-start snapshot", second)
        self.assertIn("get_memory", second)

    def test_reports_when_project_memory_is_disabled(self):
        context = ContextBuilder(
            workdir=self.root,
            project_root=self.root,
            tools=[TOOLS[0]],
            memory=FakeMemory(self.root, enabled=False),
        ).build()

        self.assertIn("Project memory:\n- Disabled for this session", context)
        self.assertIn("not a Git repository", context)
        self.assertNotIn("Canonical records are Git-tracked", context)

    def test_empty_enabled_memory_gets_explicit_placeholder(self):
        memory = FakeMemory(self.root)
        memory.summary_text = ""
        context = ContextBuilder(
            workdir=self.root,
            project_root=self.root,
            tools=TOOLS,
            memory=memory,
        ).build()

        self.assertIn("_No active project memories._", context)

    def test_memory_events_append_to_string_or_tool_result_message(self):
        event = [{"type": "deleted", "id": "mem-abc", "reason": "obsolete"}]
        string_messages = [{"role": "user", "content": "continue"}]
        append_memory_events(string_messages, event)
        self.assertIn("<project-memory-event>", string_messages[-1]["content"])
        self.assertIn('"id":"mem-abc"', string_messages[-1]["content"])

        tool_messages = [{"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "tool-1", "content": "ok"
        }]}]
        append_memory_events(tool_messages, event)
        self.assertEqual(tool_messages[-1]["content"][-1]["type"], "text")
        self.assertIn(
            "<project-memory-event>",
            tool_messages[-1]["content"][-1]["text"],
        )


if __name__ == "__main__":
    unittest.main()
