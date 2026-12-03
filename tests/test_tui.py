import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rich.console import Console

from harness import tui


class TUITests(unittest.TestCase):
    def test_assistant_text_reads_sdk_and_dictionary_blocks(self):
        messages = [{
            "role": "assistant",
            "content": [
                SimpleNamespace(type="thinking", thinking="hidden"),
                SimpleNamespace(type="text", text="visible"),
            ],
        }]
        self.assertEqual(tui.assistant_text(messages), "visible")
        self.assertEqual(tui.assistant_text([{
            "role": "assistant",
            "content": [{"type": "text", "text": "dictionary"}],
        }]), "dictionary")

    def test_save_writes_plain_json_transcript(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            console = Console(file=open(root / "console.txt", "w"))
            app = tui.ScaleCodeTUI(console=console)
            app.history = [{"role": "user", "content": "hello"}]
            with patch.object(tui.loop, "WORKDIR", root):
                path = app.save("session.json")
            self.assertEqual(path, root / "session.json")
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                app.history,
            )
            console.file.close()

    def test_clear_is_local_and_does_not_call_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "console.txt"
            with output.open("w") as stream:
                app = tui.ScaleCodeTUI(console=Console(file=stream))
                app.history = [{"role": "user", "content": "old"}]
                with patch.object(app, "show_banner"):
                    handled = app.handle_command(":clear")
            self.assertTrue(handled)
            self.assertEqual(app.history, [])

    def test_default_console_tool_trace_does_not_recurse(self):
        terminal = io.StringIO()

        def fake_agent_loop(messages):
            print("\033[33m> bash\033[0m")
            messages.append({
                "role": "assistant",
                "content": [SimpleNamespace(type="text", text="Done.")],
            })
            return tui.loop.AgentRunOutcome(
                status="complete",
                model_calls=1,
                successful_mutations=0,
                validation_after_mutation=False,
            )

        # This is the exact stream arrangement that previously made
        # Console.print feed back into RichTraceWriter until RecursionError.
        with redirect_stdout(terminal):
            app = tui.ScaleCodeTUI()
            with patch.object(tui.loop, "agent_loop", side_effect=fake_agent_loop):
                app.run_task("Explain the repository.")

        rendered = terminal.getvalue()
        self.assertIn("bash", rendered)
        self.assertIn("Done.", rendered)
        self.assertLess(len(rendered), 5000)

    def test_task_error_is_displayed_without_exiting(self):
        output = io.StringIO()
        app = tui.ScaleCodeTUI(
            console=Console(file=output, force_terminal=False)
        )

        def failing_agent_loop(_messages):
            print("> bash")
            raise RuntimeError("server disconnected")

        with patch.object(
            tui.loop, "agent_loop", side_effect=failing_agent_loop
        ):
            app.run_task("Do something.")

        rendered = output.getvalue()
        self.assertIn("Task failed", rendered)
        self.assertIn("RuntimeError: server disconnected", rendered)
        self.assertIn("session is still open", rendered)


if __name__ == "__main__":
    unittest.main()
