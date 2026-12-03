import json
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
