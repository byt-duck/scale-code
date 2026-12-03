import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harness import agent_loop as loop
from harness.agent_tools import build_tool_handlers, run_bash


def text_response(text="done", *, stop_reason="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
    )


def tool_response(tool_id, name, arguments, *, stop_reason="tool_use"):
    return SimpleNamespace(
        content=[SimpleNamespace(
            type="tool_use", id=tool_id, name=name, input=arguments
        )],
        stop_reason=stop_reason,
    )


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected model call")
        return self.responses.pop(0)


class FakeMemory:
    enabled = False
    disabled_reason = "test"

    def start_session(self):
        return []

    def reconcile_session(self):
        return [], []

    def acknowledge_traced_changes(self, _memory_ids):
        return None


class FakeContext:
    def build(self):
        return "test system prompt"


class AgentLoopCompletionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "solution.py").write_text(
            "def answer():\n    pass\n", encoding="utf-8"
        )

    def tearDown(self):
        self.temporary.cleanup()

    def run_loop(self, responses, *, policy=None):
        client = FakeClient(responses)
        messages = [{
            "role": "user",
            "content": "Complete the function in solution.py and test it.",
        }]
        with patch.multiple(
            loop,
            client=client,
            WORKDIR=self.root,
            TOOL_HANDLERS=build_tool_handlers(self.root),
            MEMORY=FakeMemory(),
            CONTEXT=FakeContext(),
            SESSION_STARTED=True,
            check_permission=lambda _block, _workdir: True,
        ):
            outcome = loop.agent_loop(
                messages,
                policy=policy or loop.AgentRunPolicy(
                    require_workspace_change=True,
                    required_paths=("solution.py",),
                    require_validation=True,
                    max_model_calls=10,
                    max_recovery_attempts=2,
                ),
            )
        return outcome, messages, client

    def test_recovers_from_truncated_reasoning_and_requires_validation(self):
        responses = [
            text_response("long analysis", stop_reason="max_tokens"),
            tool_response("edit-1", "edit_file", {
                "path": str(self.root / "solution.py"),
                "old_text": "    pass",
                "new_text": "    return 42",
            }),
            text_response("implemented"),
            tool_response("test-1", "bash", {
                "command": "python -m py_compile solution.py",
            }),
            text_response("Implemented and validated."),
        ]

        outcome, messages, client = self.run_loop(responses)

        self.assertEqual(outcome.status, "complete")
        self.assertEqual(outcome.successful_mutations, 1)
        self.assertTrue(outcome.validation_after_mutation)
        self.assertEqual(outcome.changed_paths, ["solution.py"])
        self.assertIn("return 42", (self.root / "solution.py").read_text())
        self.assertEqual(client.calls[1]["max_tokens"], loop.RECOVERY_MAX_OUTPUT_TOKENS)
        controls = [
            message["content"] for message in messages
            if message["role"] == "user"
            and isinstance(message["content"], str)
            and message["content"].startswith("<agent-control>")
        ]
        self.assertEqual(len(controls), 2)
        self.assertIn("no file has been successfully changed", controls[0])
        self.assertIn("no successful validation", controls[1])

    def test_model_native_editor_view_is_compatibly_translated(self):
        responses = [
            tool_response("bad-1", "str_replace_editor", {
                "command": "view", "path": "solution.py"
            }),
            tool_response("edit-1", "edit_file", {
                "path": "solution.py",
                "old_text": "    pass",
                "new_text": "    return 7",
            }),
            tool_response("test-1", "bash", {
                "command": "python -m py_compile solution.py",
            }),
            text_response(),
        ]

        outcome, messages, _client = self.run_loop(responses)

        self.assertEqual(outcome.status, "complete")
        first_result = messages[2]["content"][0]["content"]
        self.assertIn("def answer", first_result)
        self.assertNotIn("Error:", first_result)

    def test_repeated_post_validation_tools_force_a_short_final_answer(self):
        responses = [
            tool_response("edit-1", "edit_file", {
                "path": "solution.py",
                "old_text": "    pass",
                "new_text": "    return 9",
            }),
            tool_response("test-1", "bash", {
                "command": "python -m py_compile solution.py",
            }),
            tool_response("test-2", "bash", {
                "command": "python -m py_compile solution.py",
            }),
            tool_response("test-3", "bash", {
                "command": "python -m py_compile solution.py",
            }),
            text_response("Changed solution.py and validation passed."),
        ]

        outcome, messages, client = self.run_loop(responses)

        self.assertEqual(outcome.status, "complete")
        self.assertNotIn("tools", client.calls[-1])
        self.assertEqual(client.calls[-1]["max_tokens"], 512)
        self.assertIn("Do not call another tool", messages[-2]["content"])

    def test_prose_only_change_request_is_not_reported_complete(self):
        responses = [text_response("plan one"), text_response("plan two"), text_response("plan three")]

        outcome, _messages, client = self.run_loop(responses)

        self.assertEqual(outcome.status, "incomplete_no_change")
        self.assertEqual(len(client.calls), 3)
        self.assertNotIn("return", (self.root / "solution.py").read_text())

    def test_required_path_cannot_be_satisfied_by_unrelated_edit(self):
        (self.root / "notes.txt").write_text("old", encoding="utf-8")
        responses = [
            tool_response("edit-1", "edit_file", {
                "path": "notes.txt", "old_text": "old", "new_text": "new"
            }),
            text_response("done"),
            text_response("still done"),
            text_response("really done"),
        ]

        outcome, messages, _client = self.run_loop(responses)

        self.assertEqual(outcome.status, "incomplete_no_change")
        controls = [
            message["content"] for message in messages
            if message["role"] == "user"
            and isinstance(message["content"], str)
            and message["content"].startswith("<agent-control>")
        ]
        self.assertIn("solution.py", controls[0])


class AgentLoopHelperTests(unittest.TestCase):
    def test_change_request_inference_avoids_explanation_questions(self):
        self.assertTrue(loop.infer_workspace_change_request([
            {"role": "user", "content": "Please fix the bug in worker.py"}
        ]))
        self.assertFalse(loop.infer_workspace_change_request([
            {"role": "user", "content": "Why would I change worker.py?"}
        ]))

    def test_shell_nonzero_exit_is_an_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = run_bash(
                "python -c 'raise SystemExit(3)'",
                workdir=Path(temporary),
            )
        self.assertTrue(output.startswith("Error: command exited with status 3"))

    def test_only_execution_or_test_commands_count_as_validation(self):
        self.assertTrue(loop._is_validation_command("python -m py_compile app.py"))
        self.assertTrue(loop._is_validation_command("cd repo && pytest -q"))
        self.assertTrue(loop._is_validation_command("cargo test parser"))
        self.assertFalse(loop._is_validation_command("git diff --check"))
        self.assertFalse(loop._is_validation_command("ls -la"))


if __name__ == "__main__":
    unittest.main()
