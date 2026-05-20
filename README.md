# antigravity-acp

ACP adapter for the Google Antigravity SDK.

`antigravity-acp` is a stdio Agent Client Protocol server that lets ACP clients
such as Zed run the Antigravity SDK as an external coding agent.

## Features

- newline-delimited JSON-RPC over stdio
- ACP `initialize`, `session/new`, `session/load`, `session/prompt`, cancel, and delete
- Antigravity SDK step streaming mapped to ACP `session/update`
- tool call updates with titles, kinds, inputs, and locations
- Antigravity subagents enabled in the SDK harness
- read, search, create, and edit file tools scoped to the active workspace
- `/model` and `/subagent` slash commands
- session model config option for new SDK-backed sessions
- `session/load` and `session/resume` backed by persistent Antigravity session state
- optional debug logging that keeps stdout protocol-only
- optional JSONL transcript logging of ACP-visible prompts, responses, and tool calls

## Requirements

- Python 3.12+
- `GEMINI_API_KEY` in the agent process environment

Create a Gemini API key at https://aistudio.google.com/apikey.

## Run

From a checkout:

```bash
PYTHONPATH=src python -m antigravity_acp.server --workspace /path/to/workspace
```

After package installation:

```bash
antigravity-acp --workspace /path/to/workspace
```

Useful options:

```bash
antigravity-acp \
  --workspace /path/to/workspace \
  --model gemini-3.5-flash \
  --debug-log /tmp/antigravity-acp.log \
  --transcript-log /tmp/antigravity-acp-transcript.jsonl
```

`--debug-log` is for adapter diagnostics. `--transcript-log` is disabled by
default because it records user prompts, model output, thought chunks that are
sent to the client, tool calls, and tool outputs.

The adapter stores per-session metadata and ACP-visible replay events under
`~/.gemini/antigravity-acp/sessions/`. This lets ACP clients reopen a previous
thread with `session/load` and resume the underlying Antigravity conversation
when Antigravity has assigned a conversation ID.

## Zed Local Configuration

For local development, add a custom agent server similar to:

```jsonc
{
  "agent_servers": {
    "antigravity": {
      "type": "custom",
      "command": "/path/to/python",
      "args": [
        "-u",
        "-m",
        "antigravity_acp.server",
        "--debug-log",
        "/tmp/antigravity-acp-zed.log",
        "--transcript-log",
        "/tmp/antigravity-acp-zed-transcript.jsonl"
      ],
      "env": {
        "PYTHONPATH": "/path/to/antigravity-acp/src",
        "GEMINI_API_KEY": "..."
      }
    }
  }
}
```

## Model Selection

The Antigravity SDK applies model selection when the SDK harness starts. The
adapter exposes a model config option and `/model`, but changes affect newly
created sessions rather than the already-running session.

Examples:

```text
/model
/model gemini-3.1-pro-preview
```

## Smoke Test

```bash
python scripts/smoke_client.py --workspace /path/to/workspace
```

The smoke client starts the server, initializes ACP, creates a session, sends a
prompt, prints streamed JSON-RPC messages, and waits for the final
`session/prompt` response.
