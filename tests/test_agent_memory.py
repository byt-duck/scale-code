import json
import inspect
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import harness.agent_memory as agent_memory
from harness.agent_memory import MemoryManager


class RepairClient:
    def __init__(self, arguments):
        self.arguments = arguments
        self.messages = SimpleNamespace(create=self.create)
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(
                type="tool_use",
                id="repair-1",
                name="resolve_memory",
                input=self.arguments,
            )]
        )


def run_git(repo: Path, *args: str, check: bool = True):
    return subprocess.run(
        ["git", *args], cwd=repo, check=check,
        capture_output=True, text=True,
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
        self.manager = MemoryManager(self.repo)

    def tearDown(self):
        self.temporary.cleanup()

    def citation(self, start=1, end=2):
        return [{
            "path": "agent.py",
            "line_start": start,
            "line_end": end,
            "symbol": "requires_approval",
        }]

    def store(self):
        result = self.manager.store_memory(
            "Destructive command approval",
            "Destructive shell commands require approval.",
            "Future command execution must preserve the safety gate.",
            self.citation(),
        )
        self.assertIn("Stored mem-", result)
        return result.split()[1]

    def record_path(self, memory_id):
        return self.repo / "mem" / "records" / f"{memory_id}.json"

    def test_store_generates_cited_record_and_bounded_catalog_without_database(self):
        memory_id = self.store()
        record = json.loads(self.record_path(memory_id).read_text())
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["citations"][0]["path"], "agent.py")
        self.assertEqual(len(record["citations"][0]["file_sha256"]), 64)
        catalog = (self.repo / "mem" / "MEMORY.md").read_text()
        self.assertIn(memory_id, catalog)
        self.assertIn(record["claim"], catalog)
        self.assertLessEqual(len(catalog), 2000 * 3 + 200)
        self.assertFalse(any(self.manager.git_dir.rglob("*.sqlite*")))

    def test_get_memory_returns_full_verified_record(self):
        memory_id = self.store()
        record = json.loads(self.manager.get_memory(memory_id))
        self.assertEqual(record["id"], memory_id)
        self.assertEqual(record["citations"][0]["symbol"], "requires_approval")
        self.assertIn("verified_at", record)

    def test_lexical_search_returns_compact_descriptors(self):
        memory_id = self.store()
        result = json.loads(self.manager.search_memory("requires_approval agent.py"))
        self.assertEqual(result["mode"], "lexical")
        self.assertEqual(result["results"][0]["id"], memory_id)
        self.assertIn("citations", result["results"][0]["matched_fields"])
        self.assertNotIn("citations", result["results"][0])
        self.assertNotIn("reason", result["results"][0])

    def test_lexical_search_does_not_claim_semantic_matching(self):
        self.store()
        result = json.loads(self.manager.search_memory("terminal catastrophe"))
        self.assertEqual(result["mode"], "lexical")
        self.assertEqual(result["results"], [])

    def test_catalog_overflow_uses_search_fallback_and_aggregates_events(self):
        self.manager.start_session()
        expected_id = None
        for index in range(24):
            marker = f"overflow-key-{index}"
            result = self.manager.store_memory(
                f"Long catalog subject {index} " + "x" * 100,
                f"The durable {marker} claim " + "y" * 180,
                "Exercise bounded catalog overflow.",
                self.citation(),
            )
            if index == 17:
                expected_id = result.split()[1]
        catalog = (self.repo / "mem" / "MEMORY.md").read_text()
        self.assertIn("additional verified memories omitted", catalog)
        result = json.loads(self.manager.search_memory("overflow-key-17"))
        self.assertEqual(result["results"][0]["id"], expected_id)
        _, events = self.manager.reconcile_session()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "catalog_stale")

    def test_duplicate_and_invalid_citation_handling(self):
        memory_id = self.store()
        duplicate = self.manager.store_memory(
            "Different subject",
            "  destructive   SHELL commands require approval. ",
            "Different reason",
            self.citation(),
        )
        self.assertEqual(duplicate, f"Duplicate memory already exists: {memory_id}")
        invalid = self.manager.store_memory(
            "Bad", "Bad citation", "Testing",
            [{"path": "../outside.py", "line_start": 1, "line_end": 1}],
        )
        self.assertIn("Error: Citation escapes repository", invalid)

    def test_changed_citation_is_quarantined_and_emits_event(self):
        memory_id = self.store()
        self.manager.start_session()
        self.source.write_text(
            "def requires_approval(command):\n"
            "    return command in {'rm', 'del'}\n",
            encoding="utf-8",
        )
        warnings, events = self.manager.reconcile_session()
        record = json.loads(self.record_path(memory_id).read_text())
        self.assertEqual(record["status"], "needs_review")
        self.assertTrue(any("Quarantined" in warning for warning in warnings))
        self.assertEqual(events[0]["type"], "invalidated")
        self.assertEqual(events[0]["id"], memory_id)
        self.assertNotIn(memory_id, (self.repo / "mem" / "MEMORY.md").read_text())
        self.assertTrue(self.manager.get_memory(memory_id).startswith("Error:"))

    def test_repair_keep_refreshes_citation_without_event(self):
        memory_id = self.store()
        self.manager.start_session()
        self.source.write_text(
            "# Permission policy\n"
            "def requires_approval(command):\n"
            "    return command.startswith('rm ')\n",
            encoding="utf-8",
        )
        self.manager.client = RepairClient({
            "action": "keep",
            "subject": "Destructive command approval",
            "claim": "Destructive shell commands require approval.",
            "reason": "Future command execution must preserve the safety gate.",
            "citations": self.citation(2, 3),
        })
        self.manager.model = "test-model"
        warnings, events = self.manager.reconcile_session()
        record = json.loads(self.record_path(memory_id).read_text())
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["citations"][0]["line_start"], 2)
        self.assertFalse(any("Quarantined" in warning for warning in warnings))
        self.assertEqual(events, [])

    def test_repair_update_emits_updated_event(self):
        memory_id = self.store()
        self.manager.start_session()
        self.source.write_text(
            "def requires_approval(command):\n"
            "    return command in {'rm', 'del'}\n",
            encoding="utf-8",
        )
        self.manager.client = RepairClient({
            "action": "update",
            "subject": "Destructive command approval",
            "claim": "rm and del commands require approval.",
            "reason": "The policy now protects both commands.",
            "citations": self.citation(),
        })
        self.manager.model = "test-model"
        _, events = self.manager.reconcile_session()
        self.assertEqual(events, [{
            "type": "updated",
            "id": memory_id,
            "claim": "rm and del commands require approval.",
        }])

    def test_repair_tombstone_physically_deletes_and_emits_reason(self):
        memory_id = self.store()
        self.manager.start_session()
        self.source.write_text("# policy removed\n", encoding="utf-8")
        self.manager.client = RepairClient({
            "action": "tombstone",
            "tombstone_reason": "The safety policy was removed.",
        })
        self.manager.model = "test-model"
        _, events = self.manager.reconcile_session()
        self.assertFalse(self.record_path(memory_id).exists())
        self.assertEqual(events, [{
            "type": "deleted",
            "id": memory_id,
            "reason": "The safety policy was removed.",
        }])
        self.assertNotIn(memory_id, (self.repo / "mem" / "MEMORY.md").read_text())

    def test_delete_physically_removes_record_and_git_retains_history(self):
        memory_id = self.store()
        record_relative = f"mem/records/{memory_id}.json"
        run_git(self.repo, "add", "mem")
        run_git(self.repo, "commit", "-qm", "store memory")
        former = run_git(self.repo, "show", f"HEAD:{record_relative}").stdout
        self.manager.start_session()
        result = self.manager.delete_memory(memory_id, "Policy was removed")
        self.assertEqual(result, f"Deleted {memory_id}: Policy was removed")
        self.assertFalse(self.record_path(memory_id).exists())
        self.assertNotIn(memory_id, (self.repo / "mem" / "MEMORY.md").read_text())
        self.assertIn(record_relative, run_git(self.repo, "status", "--short").stdout)
        self.assertEqual(run_git(self.repo, "show", f"HEAD:{record_relative}").stdout, former)
        _, events = self.manager.reconcile_session()
        self.assertEqual(events[0]["reason"], "Policy was removed")

    def test_legacy_tombstone_is_accepted_but_not_returned(self):
        memory_id = self.store()
        record = json.loads(self.record_path(memory_id).read_text())
        record["status"] = "tombstoned"
        record["tombstone_reason"] = "Legacy audit record"
        self.record_path(memory_id).write_text(json.dumps(record), encoding="utf-8")
        self.manager.prepare()
        self.assertTrue(self.record_path(memory_id).exists())
        self.assertNotIn(memory_id, (self.repo / "mem" / "MEMORY.md").read_text())
        self.assertEqual(
            json.loads(self.manager.search_memory("destructive"))["results"], []
        )
        self.assertIn("tombstoned", self.manager.get_memory(memory_id))

    def test_external_record_update_and_delete_are_reconciled(self):
        memory_id = self.store()
        self.manager.start_session()
        record = json.loads(self.record_path(memory_id).read_text())
        record["claim"] = "Updated external claim."
        self.record_path(memory_id).write_text(json.dumps(record), encoding="utf-8")
        _, events = self.manager.reconcile_session()
        self.assertEqual(events[0]["type"], "updated")
        self.record_path(memory_id).unlink()
        _, events = self.manager.reconcile_session()
        self.assertEqual(events[0]["type"], "deleted")

    def test_acknowledged_tool_mutation_does_not_emit_duplicate_event(self):
        memory_id = self.store()
        self.manager.start_session()
        self.manager.delete_memory(memory_id, "Visible in tool result")
        self.manager.acknowledge_traced_changes({memory_id})
        _, events = self.manager.reconcile_session()
        self.assertEqual(events, [])

    def test_memory_disabled_outside_git_root(self):
        subdir = self.repo / "src"
        subdir.mkdir()
        manager = MemoryManager(subdir)
        self.assertFalse(manager.enabled)
        self.assertIn("not the Git root", manager.disabled_reason)

    def test_memory_module_has_no_database_or_embedding_runtime(self):
        source = inspect.getsource(agent_memory)
        for forbidden in ("sqlite3", "sentence_transformers", "import numpy"):
            self.assertNotIn(forbidden, source)

    def test_checkout_reconciles_canonical_branch_records_without_index(self):
        memory_id = self.store()
        self.manager.start_session()
        base_branch = run_git(self.repo, "branch", "--show-current").stdout.strip()
        run_git(self.repo, "add", "mem")
        run_git(self.repo, "commit", "-qm", "store base memory")
        run_git(self.repo, "checkout", "-qb", "feature-memory")
        self.manager.update_memory(
            memory_id,
            "Feature command approval",
            "Feature branches require stricter command review.",
            "The feature branch changes the policy.",
            self.citation(),
        )
        run_git(self.repo, "add", "mem")
        run_git(self.repo, "commit", "-qm", "change feature memory")
        _, feature_events = self.manager.reconcile_session()
        self.assertEqual(feature_events[0]["type"], "updated")
        run_git(self.repo, "checkout", "-q", base_branch)
        _, base_events = self.manager.reconcile_session()
        self.assertEqual(base_events[0]["claim"], "Destructive shell commands require approval.")
        self.assertFalse(any(self.manager.git_dir.rglob("*.sqlite*")))


if __name__ == "__main__":
    unittest.main()
