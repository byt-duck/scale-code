import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from harness.agent_memory import MemoryManager


class FakeEmbedder:
    def __init__(self):
        self.document_calls = 0

    @staticmethod
    def _vector(text: str):
        lowered = text.casefold()
        vector = np.zeros(384, dtype=np.float32)
        concepts = (
            ({"unsafe", "destructive", "shell", "command", "approval"}, 0),
            ({"database", "storage", "sqlite"}, 1),
            ({"memory", "citation", "evidence"}, 2),
        )
        for words, index in concepts:
            if any(word in lowered for word in words):
                vector[index] = 1.0
        if not vector.any():
            vector[3] = 1.0
        return vector / np.linalg.norm(vector)

    def encode_documents(self, texts):
        self.document_calls += 1
        return np.stack([self._vector(text) for text in texts])

    def encode_query(self, query):
        return self._vector(query)


class RepairClient:
    def __init__(self, arguments):
        self.arguments = arguments
        self.messages = SimpleNamespace(create=self.create)
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="repair-1",
                    name="resolve_memory",
                    input=self.arguments,
                )
            ]
        )


def run_git(repo: Path, *args: str):
    subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    )


class MemoryManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.repo = Path(self.temporary.name)
        run_git(self.repo, "init", "-q")
        run_git(self.repo, "config", "user.email", "test@example.com")
        run_git(self.repo, "config", "user.name", "Test User")
        self.source = self.repo / "agent.py"
        self.source.write_text(
            "def requires_approval(command):\n"
            "    return command.startswith('rm ')\n",
            encoding="utf-8",
        )
        run_git(self.repo, "add", "agent.py")
        run_git(self.repo, "commit", "-qm", "initial")
        self.embedder = FakeEmbedder()
        self.manager = MemoryManager(
            self.repo,
            embedder_factory=lambda: self.embedder,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def citation(self):
        return [
            {
                "path": "agent.py",
                "line_start": 1,
                "line_end": 2,
                "symbol": "requires_approval",
            }
        ]

    def store(self):
        result = self.manager.store_memory(
            "Destructive command approval",
            "Destructive shell commands require approval.",
            "Future command execution must preserve the safety gate.",
            self.citation(),
        )
        self.assertIn("Stored mem-", result)
        return result.split()[1]

    def test_store_generates_cited_record_summary_and_private_index(self):
        memory_id = self.store()
        record = json.loads(
            (self.repo / "mem" / "records" / f"{memory_id}.json").read_text()
        )
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["citations"][0]["path"], "agent.py")
        self.assertEqual(len(record["citations"][0]["file_sha256"]), 64)
        self.assertIn(memory_id, (self.repo / "mem" / "MEMORY.md").read_text())
        self.assertTrue(self.manager.index_path.is_file())
        self.assertTrue(self.manager.index_path.is_relative_to(self.manager.git_dir))

    def test_hybrid_search_finds_semantic_paraphrase_and_exact_symbol(self):
        memory_id = self.store()
        semantic = json.loads(self.manager.search_memory("unsafe shell behavior"))
        self.assertEqual(semantic["mode"], "hybrid")
        self.assertEqual(semantic["results"][0]["id"], memory_id)
        self.assertIn("semantic", semantic["results"][0]["matched_by"])

        lexical = json.loads(self.manager.search_memory("requires_approval"))
        self.assertEqual(lexical["results"][0]["id"], memory_id)
        self.assertIn("lexical", lexical["results"][0]["matched_by"])

    def test_exact_duplicate_is_reused(self):
        memory_id = self.store()
        duplicate = self.manager.store_memory(
            "Different subject",
            "  destructive   SHELL commands require approval. ",
            "Different reason",
            self.citation(),
        )
        self.assertEqual(duplicate, f"Duplicate memory already exists: {memory_id}")

    def test_invalid_citation_is_rejected(self):
        result = self.manager.store_memory(
            "Bad", "Bad citation", "Testing",
            [{"path": "../outside.py", "line_start": 1, "line_end": 1}],
        )
        self.assertIn("Error: Citation escapes repository", result)

    def test_changed_citation_is_quarantined_without_repair_client(self):
        memory_id = self.store()
        self.source.write_text(
            "def requires_approval(command):\n"
            "    return command in {'rm', 'del'}\n",
            encoding="utf-8",
        )
        warnings = self.manager.prepare()
        record = json.loads(
            (self.repo / "mem" / "records" / f"{memory_id}.json").read_text()
        )
        self.assertEqual(record["status"], "needs_review")
        self.assertTrue(any("Quarantined" in warning for warning in warnings))
        self.assertNotIn(memory_id, (self.repo / "mem" / "MEMORY.md").read_text())
        result = json.loads(self.manager.search_memory("unsafe command"))
        self.assertEqual(result["results"], [])

    def test_changed_citation_is_repaired_before_reuse(self):
        memory_id = self.store()
        self.source.write_text(
            "# Permission policy\n"
            "def requires_approval(command):\n"
            "    return command.startswith('rm ')\n",
            encoding="utf-8",
        )
        self.manager.client = RepairClient(
            {
                "action": "keep",
                "subject": "Destructive command approval",
                "claim": "Destructive shell commands require approval.",
                "reason": "Future command execution must preserve the safety gate.",
                "citations": [{
                    "path": "agent.py",
                    "line_start": 2,
                    "line_end": 3,
                    "symbol": "requires_approval",
                }],
            }
        )
        self.manager.model = "test-model"
        warnings = self.manager.prepare()
        record = json.loads(
            (self.repo / "mem" / "records" / f"{memory_id}.json").read_text()
        )
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["citations"][0]["line_start"], 2)
        self.assertFalse(any("Quarantined" in warning for warning in warnings))
        result = json.loads(self.manager.search_memory("unsafe command"))
        self.assertEqual(result["results"][0]["id"], memory_id)

    def test_embedding_failure_falls_back_to_lexical_search(self):
        def unavailable():
            raise RuntimeError("embedding checkpoint unavailable")

        manager = MemoryManager(self.repo, embedder_factory=unavailable)
        stored = manager.store_memory(
            "Destructive command approval",
            "Destructive shell commands require approval.",
            "Future command execution must preserve the safety gate.",
            self.citation(),
        )
        self.assertIn("lexical-only", stored)
        result = json.loads(manager.search_memory("requires_approval"))
        self.assertEqual(result["mode"], "lexical-only")
        self.assertIn("warning", result)
        self.assertEqual(len(result["results"]), 1)

    def test_query_embedding_failure_falls_back_to_lexical_search(self):
        self.store()

        def fail_query(_query):
            raise RuntimeError("query encoder failed")

        self.embedder.encode_query = fail_query
        result = json.loads(self.manager.search_memory("requires_approval"))
        self.assertEqual(result["mode"], "lexical-only")
        self.assertIn("Semantic query failed", result["warning"])
        self.assertEqual(len(result["results"]), 1)

    def test_citation_only_update_reuses_embedding(self):
        memory_id = self.store()
        calls = self.embedder.document_calls
        self.source.write_text(
            "# Permission policy\n"
            "def requires_approval(command):\n"
            "    return command.startswith('rm ')\n",
            encoding="utf-8",
        )
        result = self.manager.update_memory(
            memory_id,
            "Destructive command approval",
            "Destructive shell commands require approval.",
            "Future command execution must preserve the safety gate.",
            [{
                "path": "agent.py", "line_start": 2, "line_end": 3,
                "symbol": "requires_approval",
            }],
        )
        self.assertEqual(result, f"Updated {memory_id}")
        self.assertEqual(self.embedder.document_calls, calls)

    def test_tombstone_is_excluded_from_summary_and_search(self):
        memory_id = self.store()
        self.assertEqual(
            self.manager.delete_memory(memory_id, "Policy was removed"),
            f"Tombstoned {memory_id}",
        )
        self.assertNotIn(memory_id, (self.repo / "mem" / "MEMORY.md").read_text())
        result = json.loads(self.manager.search_memory("destructive commands"))
        self.assertEqual(result["results"], [])

    def test_memory_disabled_outside_git_root(self):
        subdir = self.repo / "src"
        subdir.mkdir()
        manager = MemoryManager(subdir, embedder_factory=lambda: self.embedder)
        self.assertFalse(manager.enabled)
        self.assertIn("not the Git root", manager.disabled_reason)

    def test_branch_checkout_rebuilds_index_from_branch_memory(self):
        memory_id = self.store()
        base_branch = subprocess.run(
            ["git", "branch", "--show-current"], cwd=self.repo,
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        run_git(self.repo, "add", "mem")
        run_git(self.repo, "commit", "-qm", "store base memory")
        run_git(self.repo, "checkout", "-qb", "feature-memory")
        self.manager.update_memory(
            memory_id,
            "Feature command approval",
            "Feature branches require a stricter destructive-command review.",
            "The feature branch changes the command policy.",
            self.citation(),
        )
        run_git(self.repo, "add", "mem")
        run_git(self.repo, "commit", "-qm", "change feature memory")
        run_git(self.repo, "checkout", "-q", base_branch)

        self.manager.prepare()
        record = self.manager._load_record(memory_id)
        self.assertEqual(record["subject"], "Destructive command approval")
        with self.manager._connect() as connection:
            indexed = connection.execute(
                "SELECT subject FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()["subject"]
        self.assertEqual(indexed, "Destructive command approval")

    def test_corrupt_disposable_index_is_rebuilt(self):
        memory_id = self.store()
        self.manager.index_path.write_bytes(b"not a sqlite database")
        manager = MemoryManager(
            self.repo, embedder_factory=lambda: self.embedder
        )
        warnings = manager.prepare()
        self.assertTrue(any("Rebuilt corrupt memory index" in item for item in warnings))
        result = json.loads(manager.search_memory("requires_approval"))
        self.assertEqual(result["results"][0]["id"], memory_id)


if __name__ == "__main__":
    unittest.main()
