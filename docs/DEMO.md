# Scale Code demonstration

## Before the presentation

1. Open a terminal at the repository:

   ```bash
   cd /home/palshraya/scale-code
   ```

2. Confirm the model server is healthy:

   ```bash
   curl -f http://127.0.0.1:8000/health
   ```

3. If it is not running, start it and follow its startup log:

   ```bash
   ./vllm/start_vllm.sh
   docker logs --follow nemotron-vllm
   ```

   Wait until vLLM reports that the server is ready, then press `Ctrl-C` to
   leave the log view. This does not stop the server.

4. Run the automated harness tests:

   ```bash
   ./.venv/bin/python -m unittest discover -s tests -v
   ```

## Live walkthrough

1. Launch Scale Code from the project you want it to modify:

   ```bash
   cd /home/palshraya/scale-code
   scale-code
   ```

2. Point out the session header. It shows the model alias, workspace, memory
   state, context-window size, and local server.

3. Type `:status` to demonstrate that this information is available without a
   model request.

4. Type `:help` to show the local commands and demonstration prompt.

5. Use this prompt for a self-contained coding demonstration:

   ```text
   Inspect this repository, explain how the agent completion gate works, then add one focused unit test for an uncovered edge case and run it.
   ```

6. Narrate the trace as it runs:

   - Yellow diamonds are tool calls.
   - Dim text is a shortened tool result.
   - The spinner means Nemotron is processing the next step.
   - A green result means the harness observed both a real edit and successful
     post-edit validation.
   - Permission-sensitive operations still require explicit confirmation.

7. Save the complete conversation:

   ```text
   :save demo-transcript.json
   ```

8. Type `:clear` to begin a fresh conversation without restarting vLLM, or
   `:quit` to exit.

## What to explain

The terminal interface is only the presentation layer. The core loop still
uses the local Nemotron checkpoint through vLLM's Anthropic-compatible API.
For code-change requests, the harness now checks three concrete postconditions:

1. The model successfully used a file-mutation tool.
2. Any explicitly required file was actually changed.
3. A focused execution or test command succeeded after the final edit.

Reasoning-only responses, token-limit truncation, invalid tool arguments, and
legacy `str_replace_editor` calls are recovered inside the harness instead of
silently ending the task.

## Troubleshooting

- **The command is not found:** run `hash -r`, then verify that
  `$HOME/.local/bin/scale-code` links to this repository's `bin/scale-code`.
- **The API cannot connect:** start `./vllm/start_vllm.sh` and wait for its
  readiness message.
- **Use the old interface:** launch `scale-code --plain`.
- **Memory is disabled:** launch from the exact root of a Git repository.
