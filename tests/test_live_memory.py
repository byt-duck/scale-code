"""Opt-in live test for skill-like retrieval and the Nemotron repair loop."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from harness.agent_memory import MemoryManager


load_dotenv(Path(__file__).resolve().parents[1] / "vllm" / ".env.vllm")


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_MEMORY_TEST") == "1",
    "set RUN_LIVE_MEMORY_TEST=1 with the local vLLM server running",
)
class LiveMemoryTest(unittest.TestCase):
    def test_store_exact_fetch_and_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=repo, check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Test User"],
                cwd=repo, check=True,
            )
            source = repo / "policy.py"
            source.write_text(
                "def needs_approval(command):\n"
                "    return command.startswith('rm ')\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "policy.py"], cwd=repo, check=True)
            subprocess.run(
                ["git", "commit", "-qm", "initial"], cwd=repo, check=True
            )

            client = Anthropic(base_url=os.environ["ANTHROPIC_BASE_URL"])
            manager = MemoryManager(
                repo, client=client, model=os.environ.get("MODEL_ID", "model")
            )
            stored = manager.store_memory(
                "Dangerous command policy",
                "Destructive shell commands require approval.",
                "The command runner must retain its safety gate.",
                [{
                    "path": "policy.py", "line_start": 1, "line_end": 2,
                    "symbol": "needs_approval",
                }],
            )
            memory_id = stored.split()[1]
            manager.start_session()
            fetched = json.loads(manager.get_memory(memory_id))
            self.assertEqual(fetched["id"], memory_id)
            search = json.loads(manager.search_memory("needs_approval"))
            self.assertEqual(search["mode"], "lexical")
            self.assertEqual(search["results"][0]["id"], memory_id)

            source.write_text(
                "# Shell permission policy\n"
                "def needs_approval(command):\n"
                "    return command.startswith('rm ')\n",
                encoding="utf-8",
            )
            warnings, events = manager.reconcile_session()
            record_path = repo / "mem" / "records" / f"{memory_id}.json"
            if record_path.exists():
                record = json.loads(record_path.read_text())
                self.assertIn(record["status"], {"active", "needs_review"})
            else:
                self.assertTrue(any(event["type"] == "deleted" for event in events))
            self.assertIsInstance(warnings, list)


if __name__ == "__main__":
    unittest.main()
