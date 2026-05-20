#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


def send(proc: subprocess.Popen[str], message: dict) -> None:
  assert proc.stdin is not None
  proc.stdin.write(json.dumps(message) + "\n")
  proc.stdin.flush()


def start_reader(proc: subprocess.Popen[str]) -> queue.Queue[dict]:
  assert proc.stdout is not None
  messages: queue.Queue[dict] = queue.Queue()

  def run() -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
      messages.put(json.loads(line))

  threading.Thread(target=run, daemon=True).start()
  return messages


def read_until(
    proc: subprocess.Popen[str],
    messages_queue: queue.Queue[dict],
    timeout: float,
    *,
    response_id: int | None = None,
    terminal_methods: set[str] | None = None,
) -> list[dict]:
  deadline = time.monotonic() + timeout
  messages = []
  while time.monotonic() < deadline:
    try:
      message = messages_queue.get(timeout=0.25)
    except queue.Empty:
      if proc.poll() is not None:
        break
      continue
    messages.append(message)
    print(json.dumps(message, indent=2, sort_keys=True), flush=True)
    if response_id is not None and message.get("id") == response_id:
      break
    if terminal_methods and message.get("method") in terminal_methods:
      break
  return messages


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--python", default=sys.executable)
  parser.add_argument("--workspace", default=os.getcwd())
  parser.add_argument("--timeout", type=float, default=90.0)
  parser.add_argument(
      "--prompt",
      default=(
          "List the files in the workspace root and summarize what this repo "
          "appears to do in two sentences. Do not modify files or run commands."
      ),
  )
  args = parser.parse_args()

  root = Path(__file__).resolve().parents[1]
  env = dict(os.environ)
  env["PYTHONPATH"] = str(root / "src")

  proc = subprocess.Popen(
      [args.python, "-m", "antigravity_acp.server", "--workspace", args.workspace],
      cwd=root,
      env=env,
      stdin=subprocess.PIPE,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
      bufsize=0,
  )
  try:
    messages_queue = start_reader(proc)
    send(
        proc,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientInfo": {"name": "smoke-client", "version": "0.1.0"},
            },
        },
    )
    messages = read_until(proc, messages_queue, 10, response_id=1)
    if not messages or messages[-1].get("id") != 1:
      raise RuntimeError("initialize did not return a response")

    session_id = "smoke-session"
    send(
        proc,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {"sessionId": session_id, "cwd": args.workspace},
        },
    )
    messages = read_until(proc, messages_queue, 30, response_id=2)
    session_response = next((m for m in messages if m.get("id") == 2), None)
    if not session_response:
      raise RuntimeError("session/new did not return a response")
    if "error" in session_response:
      raise RuntimeError(f"session/new failed: {session_response['error']}")

    send(
        proc,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {"sessionId": session_id, "prompt": args.prompt},
        },
    )
    messages = read_until(proc, messages_queue, args.timeout, response_id=3)
    prompt_response = next((m for m in messages if m.get("id") == 3), None)
    if not prompt_response:
      raise RuntimeError("session/prompt did not return a response")
    if "error" in prompt_response:
      raise RuntimeError(f"session/prompt failed: {prompt_response['error']}")
    return 0
  finally:
    proc.terminate()
    try:
      proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
      proc.kill()
      proc.wait(timeout=5)
    if proc.stderr is not None:
      stderr = proc.stderr.read()
      if stderr:
        print(stderr, file=sys.stderr)


if __name__ == "__main__":
  raise SystemExit(main())
