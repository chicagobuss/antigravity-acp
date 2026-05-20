from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from typing import Any

from google.antigravity import Agent
from google.antigravity import CapabilitiesConfig
from google.antigravity import LocalAgentConfig
from google.antigravity import types
from google.antigravity.hooks import policy


Json = dict[str, Any]

DEFAULT_MODEL = "gemini-3.5-flash"
DEBUG_LOG_PATH: str | None = None
TRANSCRIPT_LOG_PATH: str | None = None
STATE_DIR = pathlib.Path("~/.gemini/antigravity-acp").expanduser()
MODEL_OPTIONS = [
    {
        "value": "gemini-3.5-flash",
        "name": "Gemini 3.5 Flash",
        "description": "Antigravity SDK default model.",
    },
    {
        "value": "gemini-3.1-pro-preview",
        "name": "Gemini 3.1 Pro Preview",
        "description": "Higher capability preview model.",
    },
    {
        "value": "gemini-3-flash-preview",
        "name": "Gemini 3 Flash Preview",
        "description": "Fast preview model.",
    },
    {
        "value": "gemini-2.5-pro",
        "name": "Gemini 2.5 Pro",
        "description": "Stable pro model if available for the API key.",
    },
]


def _log(message: str) -> None:
  print(message, file=sys.stderr, flush=True)
  if DEBUG_LOG_PATH:
    with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as handle:
      handle.write(message.rstrip() + "\n")


def _transcript(event: Json) -> None:
  payload = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
  session_id = event.get("sessionId")
  if isinstance(session_id, str) and session_id:
    path = _session_events_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
      handle.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")
  if not TRANSCRIPT_LOG_PATH:
    return
  with open(TRANSCRIPT_LOG_PATH, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")


def _write(message: Json) -> None:
  sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
  sys.stdout.flush()


def _result(message_id: Any, result: Any) -> Json:
  return {"jsonrpc": "2.0", "id": message_id, "result": result}


def _error(message_id: Any, code: int, message: str, data: Any | None = None) -> Json:
  error: Json = {"code": code, "message": message}
  if data is not None:
    error["data"] = data
  return {"jsonrpc": "2.0", "id": message_id, "error": error}


def _notify(method: str, params: Json) -> None:
  _write({"jsonrpc": "2.0", "method": method, "params": params})


def _jsonable(value: Any) -> Any:
  if hasattr(value, "model_dump"):
    return value.model_dump(mode="json", exclude_none=True)
  if isinstance(value, (list, tuple)):
    return [_jsonable(v) for v in value]
  if isinstance(value, dict):
    return {k: _jsonable(v) for k, v in value.items()}
  return value


def _safe_session_name(session_id: str) -> str:
  safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in session_id)
  return safe[:160] or str(uuid.uuid4())


def _session_dir(session_id: str) -> pathlib.Path:
  return STATE_DIR / "sessions" / _safe_session_name(session_id)


def _session_events_path(session_id: str) -> pathlib.Path:
  return _session_dir(session_id) / "events.jsonl"


def _session_meta_path(session_id: str) -> pathlib.Path:
  return _session_dir(session_id) / "session.json"


def _read_jsonl(path: pathlib.Path) -> list[Json]:
  if not path.exists():
    return []
  events = []
  for line in path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
      continue
    try:
      event = json.loads(line)
    except json.JSONDecodeError:
      continue
    if isinstance(event, dict):
      events.append(event)
  return events


def _session_events(session_id: str) -> list[Json]:
  path = _session_events_path(session_id)
  events = _read_jsonl(path)
  if events or not TRANSCRIPT_LOG_PATH:
    return events
  transcript_events = _read_jsonl(pathlib.Path(TRANSCRIPT_LOG_PATH))
  return [event for event in transcript_events if event.get("sessionId") == session_id]


def _load_session_meta(session_id: str) -> Json:
  fallback: Json = {}
  for event in _session_events(session_id):
    conversation_id = event.get("conversationId")
    if isinstance(conversation_id, str) and conversation_id:
      fallback["conversationId"] = conversation_id
    workspace = event.get("workspace")
    if isinstance(workspace, str) and workspace:
      fallback["workspace"] = workspace
    model = event.get("model")
    if isinstance(model, str) and model:
      fallback["model"] = model

  path = _session_meta_path(session_id)
  if path.exists():
    try:
      data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
      data = {}
    if isinstance(data, dict) and data:
      # Old threads can be opened before the first resumed turn assigns an SDK
      # conversation ID; keep the ID recovered from transcript events.
      return {**fallback, **{k: v for k, v in data.items() if v is not None}}
  return fallback



def _save_session_meta(session: "Session") -> None:
  path = _session_meta_path(session.id)
  path.parent.mkdir(parents=True, exist_ok=True)
  previous = _load_session_meta(session.id)
  payload = {
      "sessionId": session.id,
      "conversationId": session.agent.conversation_id or previous.get("conversationId"),
      "workspace": session.workspace,
      "saveDir": session.save_dir,
      "model": session.model,
      "updatedAt": datetime.now(timezone.utc).isoformat(),
  }
  path.write_text(
      json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
      encoding="utf-8",
  )


def _step_payload(step: types.Step) -> Json:
  include_full_content = bool(step.is_complete_response) or not step.content_delta
  include_full_thinking = step.status == types.StepStatus.DONE or not step.thinking_delta
  payload = {
      "id": step.id,
      "index": step.step_index,
      "type": getattr(step.type, "value", step.type),
      "source": getattr(step.source, "value", step.source),
      "status": getattr(step.status, "value", step.status),
      "target": getattr(step, "target", ""),
      "trajectoryId": getattr(step, "trajectory_id", ""),
      "cascadeId": getattr(step, "cascade_id", ""),
      "content": step.content if include_full_content else "",
      "contentDelta": step.content_delta,
      "thinking": step.thinking if include_full_thinking else "",
      "thinkingDelta": step.thinking_delta,
      "toolCalls": [_jsonable(tc) for tc in step.tool_calls],
      "error": step.error,
      "completeResponse": step.is_complete_response,
      "structuredOutput": step.structured_output,
      "usage": _jsonable(step.usage_metadata) if step.usage_metadata else None,
  }
  return {k: v for k, v in payload.items() if v not in ("", None, [], False)}


def _text_content(text: str) -> Json:
  return {"type": "text", "text": text}


def _step_meta(step: types.Step) -> Json:
  meta = {
      "antigravityStepId": step.id,
      "antigravityStepIndex": step.step_index,
      "antigravityType": getattr(step.type, "value", step.type),
      "antigravitySource": getattr(step.source, "value", step.source),
      "antigravityStatus": getattr(step.status, "value", step.status),
      "trajectoryId": getattr(step, "trajectory_id", ""),
      "cascadeId": getattr(step, "cascade_id", ""),
      "target": getattr(step, "target", ""),
  }
  return {k: v for k, v in meta.items() if v not in ("", None)}


def _tool_status(status: types.StepStatus) -> str:
  if status == types.StepStatus.DONE:
    return "completed"
  if status == types.StepStatus.ERROR:
    return "failed"
  if status == types.StepStatus.WAITING_FOR_USER:
    return "pending"
  return "in_progress"


def _tool_kind(tool_name: str) -> str:
  normalized = tool_name.lower()
  if any(word in normalized for word in ("search", "find")):
    return "search"
  if any(word in normalized for word in ("list", "view", "read")):
    return "read"
  if any(word in normalized for word in ("edit", "write", "create", "replace")):
    return "edit"
  if any(word in normalized for word in ("delete", "remove")):
    return "delete"
  if any(word in normalized for word in ("move", "rename")):
    return "move"
  if "run_command" in normalized or "execute" in normalized:
    return "execute"
  if "start_subagent" in normalized or "subagent" in normalized:
    return "think"
  return "other"


def _tool_name(tool_call: Any) -> str:
  name = getattr(tool_call, "name", "") or getattr(tool_call, "tool_name", "") or "tool"
  return str(getattr(name, "value", name))


def _tool_args(tool_call: Any) -> Json:
  args = getattr(tool_call, "args", None)
  if args is None:
    args = getattr(tool_call, "arguments", {})
  return args if isinstance(args, dict) else {}


def _tool_title(tool_call: Any) -> str:
  tool_name = _tool_name(tool_call)
  args = _tool_args(tool_call)
  path = (
      getattr(tool_call, "canonical_path", None)
      or args.get("path")
      or args.get("target_path")
      or args.get("file_path")
      or args.get("dir_path")
  )
  query = args.get("query") or args.get("pattern")
  if path:
    return f"{tool_name}: {path}"
  if query:
    return f"{tool_name}: {query}"
  return tool_name


def _tool_locations(tool_call: Any) -> list[Json]:
  args = _tool_args(tool_call)
  locations = []
  canonical_path = getattr(tool_call, "canonical_path", None)
  if isinstance(canonical_path, str) and canonical_path:
    locations.append({"path": canonical_path})
  for key in ("path", "target_path", "file_path", "dir_path"):
    value = args.get(key)
    if isinstance(value, str) and value:
      locations.append({"path": value})
  deduped = []
  seen_paths = set()
  for location in locations:
    if location["path"] not in seen_paths:
      seen_paths.add(location["path"])
      deduped.append(location)
  return deduped


def _tool_output(tool_call: Any) -> Json | None:
  if getattr(tool_call, "result", None) is not None:
    return _jsonable(tool_call.result)
  if getattr(tool_call, "error", None):
    return {"error": getattr(tool_call, "error")}
  return None


def _session_id_from_params(params: Json) -> str | None:
  for key in ("sessionId", "session_id", "id"):
    value = params.get(key)
    if isinstance(value, str) and value:
      return value
  session = params.get("session")
  if isinstance(session, dict):
    value = session.get("id")
    if isinstance(value, str) and value:
      return value
  return None


def _prompt_from_params(params: Json) -> str:
  for key in ("prompt", "message", "input"):
    value = params.get(key)
    if isinstance(value, str):
      return value
    if isinstance(value, list):
      return "\n".join(_text_parts_from_content(value))
    if isinstance(value, dict):
      content = value.get("content")
      if isinstance(content, str):
        return content
      if isinstance(content, list):
        return "\n".join(_text_parts_from_content(content))
  messages = params.get("messages")
  if isinstance(messages, list):
    parts = []
    for message in messages:
      if isinstance(message, str):
        parts.append(message)
        continue
      if not isinstance(message, dict):
        continue
      content = message.get("content")
      if isinstance(content, str):
        parts.append(content)
      elif isinstance(content, list):
        parts.extend(_text_parts_from_content(content))
    return "\n".join(parts)
  content = params.get("content")
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    return "\n".join(_text_parts_from_content(content))
  return ""


def _text_parts_from_content(content: list[Any]) -> list[str]:
  parts = []
  for item in content:
    if isinstance(item, str):
      parts.append(item)
    elif isinstance(item, dict):
      if isinstance(item.get("text"), str):
        parts.append(item["text"])
      elif item.get("type") == "resource_link" and isinstance(item.get("uri"), str):
        parts.append(item["uri"])
  return parts


def _available_commands() -> list[Json]:
  return [
      {
          "name": "model",
          "description": "Show or select the Gemini model for new Antigravity sessions.",
          "input": {"hint": "model name, for example gemini-3.1-pro-preview"},
      },
      {
          "name": "subagent",
          "description": "Ask Antigravity to delegate part of the task to a subagent.",
          "input": {"hint": "task for the subagent"},
      },
  ]


def _config_options(model: str) -> list[Json]:
  options = list(MODEL_OPTIONS)
  if model and all(option["value"] != model for option in options):
    options.append(
        {
            "value": model,
            "name": model,
            "description": "Custom model selected for this adapter.",
        }
    )
  return [
      {
          "id": "model",
          "name": "Model",
          "description": (
              "Gemini model Antigravity uses when creating SDK-backed sessions. "
              "Changing this affects newly created sessions."
          ),
          "category": "model",
          "type": "select",
          "currentValue": model,
          "options": options,
      }
  ]


@dataclass
class Session:
  id: str
  agent: Agent
  workspace: str
  save_dir: str
  model: str
  seen_tool_calls: set[str]
  active_task: asyncio.Task[Any] | None = None


class AntigravityAcpServer:
  def __init__(self, *, default_workspace: str, default_model: str):
    self._default_workspace = default_workspace
    self._sessions: dict[str, Session] = {}
    self._default_model = default_model

  async def close(self) -> None:
    for session in list(self._sessions.values()):
      if session.active_task:
        session.active_task.cancel()
      await session.agent.__aexit__(None, None, None)
    self._sessions.clear()

  async def handle(self, request: Json) -> Json | None:
    method = request.get("method")
    message_id = request.get("id")
    params = request.get("params") or {}
    if not isinstance(params, dict):
      return _error(message_id, -32602, "params must be an object")

    try:
      if method == "initialize":
        return _result(message_id, self._initialize_result())
      if method == "authenticate":
        return _result(message_id, self._authenticate(params))
      if method in {"session/new", "newSession"}:
        return _result(message_id, await self._new_session(params))
      if method == "session/load":
        return _result(message_id, await self._load_session(params, replay=True))
      if method in {"session/resume", "unstable/session/resume"}:
        return _result(message_id, await self._load_session(params, replay=False))
      if method in {"session/prompt", "prompt"}:
        return _result(message_id, await self._prompt(params))
      if method == "session/set_config_option":
        return _result(message_id, await self._set_config_option(params))
      if method in {"session/cancel", "cancel"}:
        return _result(message_id, await self._cancel(params))
      if method in {"session/delete", "deleteSession"}:
        return _result(message_id, await self._delete(params))
      if method == "shutdown":
        await self.close()
        return _result(message_id, None)
      return _error(message_id, -32601, f"Unknown method: {method}")
    except Exception as exc:  # pylint: disable=broad-except
      _log(traceback.format_exc())
      return _error(message_id, -32000, str(exc), {"type": type(exc).__name__})

  def _initialize_result(self) -> Json:
    agent_capabilities = {
        "loadSession": True,
        "sessionCapabilities": {"resume": {}},
        "promptCapabilities": {
            "image": False,
            "audio": False,
            "embeddedContext": False,
        },
    }
    auth_methods: list[Json] = []
    if not os.environ.get("GEMINI_API_KEY"):
      auth_methods.append(
          {
              "id": "gemini-api-key",
              "name": "Gemini API key",
              "description": "Provide GEMINI_API_KEY to the Antigravity ACP process.",
              "type": "env_var",
              "vars": [
                  {
                      "name": "GEMINI_API_KEY",
                      "label": "Gemini API key",
                      "secret": True,
                  }
              ],
              "link": "https://aistudio.google.com/apikey",
          }
      )
    return {
        "protocolVersion": 1,
        "agentInfo": {
            "name": "Antigravity ACP",
            "title": "Antigravity",
            "version": "0.1.0",
        },
        "agentCapabilities": agent_capabilities,
        "capabilities": agent_capabilities,
        "authMethods": auth_methods,
    }

  def _authenticate(self, params: Json) -> Json:
    method_id = params.get("methodId") or params.get("id")
    if method_id == "gemini-api-key" and not os.environ.get("GEMINI_API_KEY"):
      raise RuntimeError("GEMINI_API_KEY is not set in the agent process environment")
    return {}

  async def _new_session(self, params: Json) -> Json:
    return await self._create_session(params, resume=False, replay=False)

  async def _load_session(self, params: Json, *, replay: bool) -> Json:
    return await self._create_session(params, resume=True, replay=replay)

  async def _create_session(self, params: Json, *, resume: bool, replay: bool) -> Json:
    session_id = _session_id_from_params(params) or str(uuid.uuid4())
    if session_id in self._sessions:
      return {"sessionId": session_id, "configOptions": _config_options(self._sessions[session_id].model)}

    previous = _load_session_meta(session_id) if resume else {}
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    antigravity_meta = meta.get("antigravity") if isinstance(meta.get("antigravity"), dict) else {}
    conversation_id = (
        previous.get("conversationId")
        or antigravity_meta.get("conversationId")
        or (session_id if resume else None)
    )

    workspace = (
        params.get("cwd")
        or params.get("workspace")
        or previous.get("workspace")
        or self._default_workspace
    )
    if isinstance(workspace, dict):
      workspace = workspace.get("path") or self._default_workspace
    workspace_path = pathlib.Path(str(workspace)).expanduser().resolve()
    if workspace_path.is_file():
      workspace_path = workspace_path.parent
    workspace = str(workspace_path)
    save_dir = str(previous.get("saveDir") or (_session_dir(session_id) / "state"))
    pathlib.Path(save_dir).mkdir(parents=True, exist_ok=True)
    model = str(previous.get("model") or self._default_model)

    config = LocalAgentConfig(
        model=model,
        conversation_id=conversation_id,
        system_instructions=(
            "You are Antigravity running through an ACP adapter for Zed. "
            "Keep progress visible and preserve subagent delegation when useful. "
            "Do not emit file:// URI links unless the user explicitly asks for links; "
            "plain relative paths are safer in this client. "
            "If the user invokes /model, answer from adapter context only; do not use tools."
        ),
        capabilities=CapabilitiesConfig(
            enabled_tools=[
                types.BuiltinTools.LIST_DIR,
                types.BuiltinTools.SEARCH_DIR,
                types.BuiltinTools.FIND_FILE,
                types.BuiltinTools.VIEW_FILE,
                types.BuiltinTools.CREATE_FILE,
                types.BuiltinTools.EDIT_FILE,
                types.BuiltinTools.ASK_QUESTION,
                types.BuiltinTools.START_SUBAGENT,
                types.BuiltinTools.FINISH,
            ],
            enable_subagents=True,
        ),
        policies=[policy.allow_all()],
        workspaces=[workspace],
        save_dir=save_dir,
        app_data_dir=os.path.expanduser("~/.gemini/antigravity"),
    )
    agent = Agent(config)
    await agent.__aenter__()
    self._sessions[session_id] = Session(
        id=session_id,
        agent=agent,
        workspace=workspace,
        save_dir=save_dir,
        model=model,
        seen_tool_calls=set(),
    )
    _save_session_meta(self._sessions[session_id])
    _transcript(
        {
            "event": "session_resume" if resume else "session_start",
            "sessionId": session_id,
            "conversationId": agent.conversation_id,
            "resumeConversationId": conversation_id,
            "workspace": workspace,
            "model": model,
        }
    )
    if replay:
      self._replay_session_history(session_id)
    self._session_update(
        session_id,
        {
            "sessionUpdate": "available_commands_update",
            "availableCommands": _available_commands(),
        },
    )
    return {"sessionId": session_id, "configOptions": _config_options(model)}

  def _replay_session_history(self, session_id: str) -> None:
    for event in _session_events(session_id):
      event_type = event.get("event")
      text = event.get("text")
      if not isinstance(text, str) or not text:
        continue
      if event_type == "user_message":
        self._session_update(
            session_id,
            {
                "sessionUpdate": "user_message_chunk",
                "content": _text_content(text),
                "_meta": {"replayed": True},
            },
        )
      elif event_type == "agent_message_delta":
        self._session_update(
            session_id,
            {
                "sessionUpdate": "agent_message_chunk",
                "content": _text_content(text),
                "_meta": {"replayed": True},
            },
        )

  async def _prompt(self, params: Json) -> Json:
    session_id = _session_id_from_params(params)
    if not session_id:
      raise ValueError("Missing sessionId")
    session = self._sessions[session_id]
    prompt = _prompt_from_params(params)
    if not prompt:
      raise ValueError("Missing prompt")
    if session.active_task and not session.active_task.done():
      raise RuntimeError(f"Session {session_id} already has an active prompt")
    command_result = self._handle_slash_command(session, prompt)
    if command_result is not None:
      return command_result

    current_task = asyncio.current_task()
    if current_task is not None:
      session.active_task = current_task
    try:
      return await self._run_prompt(session, prompt)
    finally:
      if session.active_task is current_task:
        session.active_task = None

  def _handle_slash_command(self, session: Session, prompt: str) -> Json | None:
    stripped = prompt.strip()
    if not stripped.startswith("/model"):
      if stripped.startswith("/subagent"):
        task = stripped.removeprefix("/subagent").strip()
        if task:
          message = (
              "Delegation requested. I will ask Antigravity to use a subagent "
              f"for: {task}"
          )
          _transcript(
              {
                  "event": "slash_command",
                  "sessionId": session.id,
                  "command": "subagent",
                  "task": task,
              }
          )
          _transcript(
              {
                  "event": "agent_message_delta",
                  "sessionId": session.id,
                  "conversationId": session.agent.conversation_id,
                  "text": message,
                  "source": "adapter",
              }
          )
          self._session_update(
              session.id,
              {
                  "sessionUpdate": "agent_message_chunk",
                  "content": _text_content(message),
              },
          )
          return None
      return None

    requested_model = stripped.removeprefix("/model").strip()
    _transcript(
        {
            "event": "slash_command",
            "sessionId": session.id,
            "command": "model",
            "value": requested_model,
        }
    )
    if not requested_model:
      known_models = ", ".join(option["value"] for option in MODEL_OPTIONS)
      message = (
          f"Current model for this Antigravity session: `{session.model}`.\n\n"
          f"Known options: {known_models}.\n\n"
          "Use `/model <name>` or the model selector to choose a model for future "
          "sessions. The Antigravity SDK currently applies model selection when "
          "the SDK-backed session is created, so this running session will keep "
          "using its existing model."
      )
    else:
      session.model = requested_model
      self._default_model = requested_model
      self._session_update(
          session.id,
          {
              "sessionUpdate": "config_option_update",
              "configOptions": _config_options(requested_model),
          },
      )
      message = (
          f"Model preference set to `{requested_model}` for future Antigravity "
          "sessions. Start a new Antigravity chat/session for the SDK harness to "
          "use it."
      )
    _transcript(
        {
            "event": "agent_message_delta",
            "sessionId": session.id,
            "conversationId": session.agent.conversation_id,
            "text": message,
            "source": "adapter",
        }
    )
    self._session_update(
        session.id,
        {
            "sessionUpdate": "agent_message_chunk",
            "content": _text_content(message),
        },
    )
    return {"stopReason": "end_turn"}

  async def _set_config_option(self, params: Json) -> Json:
    session_id = _session_id_from_params(params)
    if not session_id:
      raise ValueError("Missing sessionId")
    session = self._sessions[session_id]
    config_id = params.get("configId") or params.get("config_id")
    value = params.get("value")
    if config_id != "model":
      raise ValueError(f"Unknown config option: {config_id}")
    if not isinstance(value, str) or not value:
      raise ValueError("Model config option requires a non-empty string value")
    session.model = value
    self._default_model = value
    _transcript(
        {
            "event": "config_update",
            "sessionId": session.id,
            "configId": "model",
            "value": value,
        }
    )
    config_options = _config_options(value)
    self._session_update(
        session.id,
        {
            "sessionUpdate": "config_option_update",
            "configOptions": config_options,
        },
    )
    return {"configOptions": config_options}

  async def _run_prompt(self, session: Session, prompt: str) -> Json:
    try:
      _transcript(
          {
              "event": "user_message",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "text": prompt,
          }
      )
      await session.agent.conversation.send(prompt)
      async for step in session.agent.conversation.receive_steps():
        self._emit_step(session, step)
      usage = session.agent.conversation.last_turn_usage
      _save_session_meta(session)
      _transcript(
          {
              "event": "turn_end",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "stopReason": "end_turn",
              "usage": _jsonable(usage) if usage else None,
          }
      )
      return {
          "stopReason": "end_turn",
          "_meta": {
              "conversationId": session.agent.conversation_id,
              "usage": _jsonable(usage) if usage else None,
          },
      }
    except asyncio.CancelledError:
      await session.agent.conversation.cancel()
      _transcript(
          {
              "event": "turn_end",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "stopReason": "cancelled",
          }
      )
      return {"stopReason": "cancelled"}
    except Exception as exc:  # pylint: disable=broad-except
      _log(traceback.format_exc())
      _transcript(
          {
              "event": "turn_error",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "error": str(exc),
              "type": type(exc).__name__,
          }
      )
      self._session_update(
          session.id,
          {
              "sessionUpdate": "agent_message_chunk",
              "content": _text_content(f"Antigravity error: {exc}"),
          },
      )
      return {"stopReason": "error", "_meta": {"type": type(exc).__name__}}

  def _session_update(self, session_id: str, update: Json) -> None:
    _notify("session/update", {"sessionId": session_id, "update": update})

  def _emit_step(self, session: Session, step: types.Step) -> None:
    meta = _step_meta(step)
    if step.source == types.StepSource.USER and step.content_delta:
      _transcript(
          {
              "event": "user_message_delta",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "text": step.content_delta,
              "step": meta,
          }
      )
      self._session_update(
          session.id,
          {
              "sessionUpdate": "user_message_chunk",
              "content": _text_content(step.content_delta),
              "_meta": meta,
          },
      )

    if step.thinking_delta:
      _transcript(
          {
              "event": "agent_thought_delta",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "text": step.thinking_delta,
              "step": meta,
          }
      )
      self._session_update(
          session.id,
          {
              "sessionUpdate": "agent_thought_chunk",
              "content": _text_content(step.thinking_delta),
              "_meta": meta,
          },
      )

    if (
        step.content_delta
        and step.source != types.StepSource.USER
        and step.target == types.StepTarget.USER
    ):
      _transcript(
          {
              "event": "agent_message_delta",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "text": step.content_delta,
              "step": meta,
          }
      )
      self._session_update(
          session.id,
          {
              "sessionUpdate": "agent_message_chunk",
              "content": _text_content(step.content_delta),
              "_meta": meta,
          },
      )

    for tool_call in step.tool_calls:
      self._emit_tool_call(session, step, tool_call)

    if step.error:
      _transcript(
          {
              "event": "step_error",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "error": step.error,
              "step": meta,
          }
      )
      self._session_update(
          session.id,
          {
              "sessionUpdate": "agent_message_chunk",
              "content": _text_content(f"Antigravity step error: {step.error}"),
              "_meta": meta,
          },
      )

  def _emit_tool_call(self, session: Session, step: types.Step, tool_call: Any) -> None:
    tool_call_id = str(getattr(tool_call, "tool_call_id", "") or getattr(tool_call, "id", ""))
    if not tool_call_id:
      tool_call_id = f"{step.id}:{len(session.seen_tool_calls)}"
    tool_name = _tool_name(tool_call)
    update: Json = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": tool_call_id,
        "status": _tool_status(step.status),
        "_meta": _step_meta(step),
    }
    output = _tool_output(tool_call)
    if output is not None and step.status in {types.StepStatus.DONE, types.StepStatus.ERROR}:
      update["rawOutput"] = output

    if tool_call_id not in session.seen_tool_calls:
      session.seen_tool_calls.add(tool_call_id)
      initial: Json = {
          "sessionUpdate": "tool_call",
          "toolCallId": tool_call_id,
          "title": _tool_title(tool_call),
          "kind": _tool_kind(tool_name),
          "status": _tool_status(step.status),
          "rawInput": _jsonable(_tool_args(tool_call)),
          "_meta": _step_meta(step),
      }
      locations = _tool_locations(tool_call)
      if locations:
        initial["locations"] = locations
      _transcript(
          {
              "event": "tool_call",
              "sessionId": session.id,
              "conversationId": session.agent.conversation_id,
              "toolCallId": tool_call_id,
              "title": initial["title"],
              "kind": initial["kind"],
              "status": initial["status"],
              "input": initial["rawInput"],
              "locations": locations,
              "step": _step_meta(step),
          }
      )
      self._session_update(session.id, initial)
      return

    _transcript(
        {
            "event": "tool_call_update",
            "sessionId": session.id,
            "conversationId": session.agent.conversation_id,
            "toolCallId": tool_call_id,
            "status": update["status"],
            "output": update.get("rawOutput"),
            "step": _step_meta(step),
        }
    )
    self._session_update(session.id, update)

  async def _cancel(self, params: Json) -> Json:
    session_id = _session_id_from_params(params)
    if not session_id:
      raise ValueError("Missing sessionId")
    session = self._sessions[session_id]
    if session.active_task and not session.active_task.done():
      session.active_task.cancel()
    else:
      await session.agent.conversation.cancel()
    return {"sessionId": session_id, "cancelled": True}

  async def _delete(self, params: Json) -> Json:
    session_id = _session_id_from_params(params)
    if not session_id:
      raise ValueError("Missing sessionId")
    session = self._sessions.pop(session_id)
    if session.active_task and not session.active_task.done():
      session.active_task.cancel()
    await session.agent.__aexit__(None, None, None)
    _transcript(
        {
            "event": "session_delete",
            "sessionId": session_id,
            "conversationId": session.agent.conversation_id,
        }
    )
    return {"sessionId": session_id, "deleted": True}


async def _read_stdin(server: AntigravityAcpServer) -> None:
  loop = asyncio.get_running_loop()
  while True:
    line = await loop.run_in_executor(None, sys.stdin.readline)
    if not line:
      return
    try:
      request = json.loads(line)
    except json.JSONDecodeError as exc:
      _write(_error(None, -32700, f"Parse error: {exc}"))
      continue
    if not isinstance(request, dict):
      _write(_error(None, -32600, "Request must be an object"))
      continue
    response = await server.handle(request)
    if response is not None and request.get("id") is not None:
      _write(response)


async def async_main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--workspace", default=os.getcwd())
  parser.add_argument(
      "--model",
      default=os.environ.get("ANTIGRAVITY_MODEL", DEFAULT_MODEL),
      help="Gemini model to use for newly created Antigravity SDK sessions.",
  )
  parser.add_argument(
      "--debug-log",
      help="Optional path for adapter diagnostics. Protocol output always stays on stdout.",
  )
  parser.add_argument(
      "--transcript-log",
      help=(
          "Optional JSONL path for ACP-visible chat transcripts. "
          "Disabled by default because it records prompts and model output."
      ),
  )
  args = parser.parse_args(argv)
  global DEBUG_LOG_PATH  # pylint: disable=global-statement
  global TRANSCRIPT_LOG_PATH  # pylint: disable=global-statement
  DEBUG_LOG_PATH = args.debug_log
  TRANSCRIPT_LOG_PATH = args.transcript_log
  if DEBUG_LOG_PATH:
    _log(
        "starting antigravity-acp "
        f"cwd={os.getcwd()!r} workspace={args.workspace!r} model={args.model!r} "
        f"python={sys.executable!r} has_gemini_key={bool(os.environ.get('GEMINI_API_KEY'))}"
    )
  server = AntigravityAcpServer(default_workspace=args.workspace, default_model=args.model)
  try:
    await _read_stdin(server)
  finally:
    await server.close()
  return 0


def main() -> None:
  raise SystemExit(asyncio.run(async_main()))


if __name__ == "__main__":
  main()
