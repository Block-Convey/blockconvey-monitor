"""Google Agent Development Kit (ADK) integration.

Maps ADK execution events to PRISMtrace traces via the existing
``POST /api/traces`` endpoint.

Captures per-turn model calls (input messages, output, model id, latency,
token counts, session_id), tool calls via ADK callbacks, error traces,
and sub-agent hierarchy metadata on every trace.

Usage:

    from blockconvey import PRISMtraceADKAdapter
    from google.adk.agents import LlmAgent

    adapter = PRISMtraceADKAdapter(
        api_key="pt-sk-...",
        project_id="<uuid>",
        agent_name="my-adk-agent",
    )

    agent = LlmAgent(
        name="loan_assistant",
        model="gemini-2.0-flash",
        instruction="...",
        before_model_callback=adapter.before_model,
        after_model_callback=adapter.after_model,
        before_tool_callback=adapter.before_tool,
        after_tool_callback=adapter.after_tool,
        before_agent_callback=adapter.before_agent,
        after_agent_callback=adapter.after_agent,
    )
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Optional

import httpx

_FRAMEWORK_TAG = "google-adk"
_DEFAULT_ENDPOINT = "https://prismtrace.blockconvey.com"
_PENDING_MAX = 256
_ERROR_MESSAGE_MAX = 4000

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"pt-sk-[A-Za-z0-9_\-]{8,}"), "[REDACTED]"),
    (re.compile(r"sk-(?:proj|svcacct|admin)-[A-Za-z0-9_\-]{16,}"), "[REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9_\-]{32,}"), "[REDACTED]"),
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"), "[REDACTED]"),
    (re.compile(r"AIza[A-Za-z0-9_\-]{20,}"), "[REDACTED]"),
    (
        re.compile(
            r"(?i)\b(PRISMTRACE_API_KEY|GOOGLE_API_KEY|ANTHROPIC_API_KEY|OPENAI_API_KEY|AZURE_OPENAI_API_KEY)\s*=\s*\S+"
        ),
        r"\1=[REDACTED]",
    ),
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(x-api-key\s*[:=]\s*)\S+"), r"\1[REDACTED]"),
    (
        re.compile(r"(?i)(\bapi[_\-]?key\s*[:=]\s*[\"']?)[A-Za-z0-9_\-]{8,}"),
        r"\1[REDACTED]",
    ),
)


def _scrub_secrets(text: Any) -> str:
    if text is None:
        return ""
    out = str(text)
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    if len(out) > _ERROR_MESSAGE_MAX:
        out = out[: _ERROR_MESSAGE_MAX - 1] + "…"
    return out


def _tool_pending_key(tool: Any, tool_context: Any) -> Any:
    if tool_context is not None:
        return ("tool", id(tool_context))
    if tool is not None:
        return ("tool", id(tool))
    return ("tool", None)


class PRISMtraceADKAdapter:
    """Adapter that turns ADK callback hooks into PRISMtrace traces."""

    def __init__(
        self,
        api_key: str,
        project_id: str,
        agent_name: str = f"{_FRAMEWORK_TAG}-agent",
        endpoint: str = _DEFAULT_ENDPOINT,
        session_id: Optional[str] = None,
    ) -> None:
        self.api_key = api_key
        self.project_id = project_id
        self.agent_name = agent_name
        self.endpoint = endpoint.rstrip("/")
        self.session_id = session_id or str(uuid.uuid4())

        self._pending: "OrderedDict[Any, dict]" = OrderedDict()
        self._step_counters: dict[str, int] = {}
        self._lock = threading.Lock()

        self._http = httpx.Client(
            headers={
                "X-PRISMtrace-Key": api_key,
                "Content-Type": "application/json",
            },
            timeout=10,
        )

    # ------------------------------------------------------------------
    # ADK callback hooks
    # ------------------------------------------------------------------

    def before_agent(self, callback_context: Any = None, **kwargs: Any) -> None:
        ctx = self._extract_agent_context(callback_context)
        invocation_id = ctx.get("invocation_id") or ""
        with self._lock:
            self._step_counters.setdefault(invocation_id, 0)

    def after_agent(self, callback_context: Any = None, **kwargs: Any) -> None:
        ctx = self._extract_agent_context(callback_context)
        if len(ctx.get("agent_path") or []) > 1:
            return
        invocation_id = ctx.get("invocation_id") or ""
        with self._lock:
            self._step_counters.pop(invocation_id, None)
            for key in [k for k, v in self._pending.items() if v.get("invocation_id") == invocation_id]:
                self._pending.pop(key, None)

    def before_model(self, callback_context: Any = None, llm_request: Any = None, **kwargs: Any) -> None:
        ctx = self._extract_agent_context(callback_context)
        key = id(llm_request) if llm_request is not None else id(callback_context)
        with self._lock:
            if len(self._pending) >= _PENDING_MAX:
                self._pending.popitem(last=False)
            self._pending[key] = {
                "started_at": time.time(),
                "input_messages": self._extract_input_messages(llm_request, callback_context),
                "model": self._extract_model(llm_request),
                "agent_ctx": ctx,
                "invocation_id": ctx.get("invocation_id") or "",
            }

    def after_model(self, callback_context: Any = None, llm_response: Any = None, llm_request: Any = None, **kwargs: Any) -> None:
        key = id(llm_request) if llm_request is not None else id(callback_context)
        with self._lock:
            pending = self._pending.pop(key, None)
        if pending is None:
            pending = {
                "started_at": time.time(),
                "input_messages": [],
                "model": None,
                "agent_ctx": self._extract_agent_context(callback_context),
                "invocation_id": "",
            }

        latency_ms = int((time.time() - pending["started_at"]) * 1000)
        raw_model = pending.get("model") or self._extract_model(llm_response) or "unknown"
        tagged_model = f"{_FRAMEWORK_TAG}:{raw_model}"

        agent_ctx = pending.get("agent_ctx") or self._extract_agent_context(callback_context)
        step_order = self._next_step_order(pending.get("invocation_id") or "")

        self._post_trace(
            input_messages=pending.get("input_messages") or [],
            output_message=self._extract_output(llm_response),
            model=tagged_model,
            latency_ms=latency_ms,
            token_count_input=self._extract_int(llm_response, ("usage_metadata", "prompt_token_count")),
            token_count_output=self._extract_int(llm_response, ("usage_metadata", "candidates_token_count")),
            agent_ctx=agent_ctx,
            step_order=step_order,
            adk_event_type="model_call",
        )

    def before_tool(self, tool: Any = None, args: Any = None, tool_context: Any = None, **kwargs: Any) -> None:
        try:
            ctx = self._extract_agent_context(tool_context)
        except Exception:
            ctx = {"invocation_id": None, "agent_name": None, "agent_path": []}

        key = _tool_pending_key(tool, tool_context)
        with self._lock:
            if len(self._pending) >= _PENDING_MAX:
                self._pending.popitem(last=False)
            self._pending[key] = {
                "started_at": time.time(),
                "tool_event": True,
                "agent_ctx": ctx,
                "invocation_id": ctx.get("invocation_id") or "",
            }

    def after_tool(self, tool: Any = None, args: Any = None, tool_response: Any = None, tool_context: Any = None, **kwargs: Any) -> None:
        tool_name = getattr(tool, "name", None) or (str(tool) if tool is not None else "unknown_tool")
        key = _tool_pending_key(tool, tool_context)
        with self._lock:
            pending = self._pending.pop(key, None)

        if pending is not None:
            latency_ms = int((time.time() - pending["started_at"]) * 1000)
            agent_ctx = pending.get("agent_ctx") or self._extract_agent_context(tool_context)
            latency_available = True
        else:
            latency_ms = 0
            agent_ctx = self._extract_agent_context(tool_context)
            latency_available = False

        step_order = self._next_step_order(agent_ctx.get("invocation_id") or "")

        extra_metadata: dict = {"tool_name": tool_name}
        if not latency_available:
            extra_metadata["tool_latency_unavailable"] = True

        self._post_trace(
            input_messages=[{"role": "tool_request", "content": str(args or {})[:8000]}],
            output_message=str(tool_response)[:8000],
            model=f"{_FRAMEWORK_TAG}:tool:{tool_name}",
            latency_ms=latency_ms,
            token_count_input=0,
            token_count_output=0,
            agent_ctx=agent_ctx,
            step_order=step_order,
            adk_event_type="tool_call",
            extra_metadata=extra_metadata,
        )

    # ------------------------------------------------------------------
    # Error capture
    # ------------------------------------------------------------------

    def record_model_error(self, exc: BaseException, callback_context: Any = None, **kwargs: Any) -> None:
        self._record_error(exc, callback_context, event_type="model_error")

    def record_tool_error(
        self,
        exc: BaseException,
        callback_context: Any = None,
        tool_name: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        agent_ctx = self._safe_agent_context(callback_context)
        tool = kwargs.get("tool")
        tool_context = kwargs.get("tool_context") or callback_context
        pending_key = _tool_pending_key(tool, tool_context)
        with self._lock:
            pending = self._pending.pop(pending_key, None)
        latency_ms = 0
        if pending is not None and pending.get("tool_event"):
            latency_ms = int((time.time() - pending["started_at"]) * 1000)
            agent_ctx = pending.get("agent_ctx") or agent_ctx

        extra: dict = {}
        if tool_name:
            extra["tool_name"] = tool_name
        self._record_error(
            exc,
            callback_context,
            event_type="tool_error",
            latency_ms=latency_ms,
            agent_ctx_override=agent_ctx,
            extra_metadata=extra,
        )

    def record_runner_error(self, exc: BaseException, callback_context: Any = None, **kwargs: Any) -> None:
        self._record_error(exc, callback_context, event_type="runner_error")

    def _safe_agent_context(self, callback_context: Any) -> dict:
        try:
            return self._extract_agent_context(callback_context)
        except Exception:
            return {
                "agent_name": None,
                "parent_agent_name": None,
                "agent_path": [],
                "invocation_id": None,
                "root_agent_name": None,
            }

    def _record_error(
        self,
        exc: BaseException,
        callback_context: Any,
        event_type: str,
        latency_ms: int = 0,
        agent_ctx_override: Optional[dict] = None,
        extra_metadata: Optional[dict] = None,
    ) -> None:
        try:
            agent_ctx = agent_ctx_override or self._safe_agent_context(callback_context)
            error_type = type(exc).__name__ if exc is not None else "UnknownError"
            error_message = self._sanitize(exc)
            invocation_id = agent_ctx.get("invocation_id") or ""
            step_order = self._next_step_order(invocation_id)

            metadata: dict = {
                "status": "error",
                "error_type": error_type,
                "error_message": error_message,
            }
            if extra_metadata:
                metadata.update(extra_metadata)

            tool_name = (extra_metadata or {}).get("tool_name")
            model_tag = (
                f"{_FRAMEWORK_TAG}:{event_type}:{tool_name}"
                if tool_name
                else f"{_FRAMEWORK_TAG}:{event_type}"
            )

            self._post_trace(
                input_messages=[],
                output_message="",
                model=model_tag,
                latency_ms=latency_ms,
                token_count_input=0,
                token_count_output=0,
                agent_ctx=agent_ctx,
                step_order=step_order,
                adk_event_type=event_type,
                extra_metadata=metadata,
            )
        except Exception:
            pass

    def _sanitize(self, value: Any) -> str:
        out = _scrub_secrets(value)
        if self.api_key and self.api_key in out:
            out = out.replace(self.api_key, "[REDACTED]")
        return out

    # ------------------------------------------------------------------
    # Hierarchy extraction
    # ------------------------------------------------------------------

    def _next_step_order(self, invocation_id: str) -> int:
        with self._lock:
            cur = self._step_counters.get(invocation_id, 0)
            self._step_counters[invocation_id] = cur + 1
            return cur

    @staticmethod
    def _extract_agent_context(callback_context: Any) -> dict:
        result = {
            "agent_name": None,
            "parent_agent_name": None,
            "agent_path": [],
            "invocation_id": None,
            "root_agent_name": None,
        }
        if callback_context is None:
            return result

        invocation_id = getattr(callback_context, "invocation_id", None)
        if invocation_id is not None:
            result["invocation_id"] = str(invocation_id)

        agent_name = getattr(callback_context, "agent_name", None)
        if agent_name is not None:
            result["agent_name"] = str(agent_name)

        active_agent = None
        for attr in ("_invocation_context", "invocation_context"):
            ic = getattr(callback_context, attr, None)
            if ic is not None:
                active_agent = getattr(ic, "agent", None)
                if active_agent is not None:
                    break

        if active_agent is not None:
            if not result["agent_name"]:
                result["agent_name"] = getattr(active_agent, "name", None)

            path: list[str] = []
            cur = active_agent
            depth = 0
            seen_ids: set[int] = set()
            while cur is not None and depth < 32:
                obj_id = id(cur)
                if obj_id in seen_ids:
                    break
                seen_ids.add(obj_id)
                name = getattr(cur, "name", None)
                if name:
                    path.append(str(name))
                cur = getattr(cur, "parent_agent", None)
                depth += 1
            path.reverse()
            result["agent_path"] = path
            if path:
                result["root_agent_name"] = path[0]
                if len(path) >= 2:
                    result["parent_agent_name"] = path[-2]
        elif result["agent_name"]:
            result["agent_path"] = [result["agent_name"]]
            result["root_agent_name"] = result["agent_name"]

        return result

    @staticmethod
    def _node_id(agent_path: list[str], invocation_id: str) -> str:
        if not agent_path:
            return ""
        key = f"{invocation_id}:{'>'.join(agent_path)}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]

    # ------------------------------------------------------------------
    # Trace POST
    # ------------------------------------------------------------------

    def _post_trace(
        self,
        input_messages: list,
        output_message: str,
        model: str,
        latency_ms: int,
        token_count_input: int = 0,
        token_count_output: int = 0,
        agent_ctx: Optional[dict] = None,
        step_order: int = 0,
        adk_event_type: str = "model_call",
        extra_metadata: Optional[dict] = None,
    ) -> None:
        ctx = agent_ctx or {}
        agent_path = ctx.get("agent_path") or []
        invocation_id = ctx.get("invocation_id") or ""
        node_id = self._node_id(agent_path, invocation_id)
        parent_path = agent_path[:-1] if len(agent_path) > 1 else []
        parent_node_id = self._node_id(parent_path, invocation_id) if parent_path else None

        display_agent_name = ctx.get("agent_name") or self.agent_name

        metadata = {
            "framework": "google_adk",
            "agent_name": display_agent_name,
            "agent_id": display_agent_name,
            "source": "google-adk-sdk",
            "session_id": self.session_id,
            "step_order": step_order,
            "adk_event": adk_event_type,
            "adk_event_type": adk_event_type,
            "parent_agent_id": ctx.get("parent_agent_name"),
            "parent_agent_name": ctx.get("parent_agent_name"),
            "agent_path": agent_path,
            "root_agent_name": ctx.get("root_agent_name"),
            "invocation_id": invocation_id,
            "node_id": node_id,
            "parent_node_id": parent_node_id,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        payload = {
            "project_id": self.project_id,
            "model": model,
            "input_messages": input_messages,
            "output_message": output_message,
            "latency_ms": latency_ms,
            "token_count_input": token_count_input or 0,
            "token_count_output": token_count_output or 0,
            "session_id": self.session_id,
            "metadata": metadata,
        }
        try:
            self._http.post(f"{self.endpoint}/api/traces", json=payload)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_input_messages(llm_request: Any, callback_context: Any) -> list:
        if llm_request is None:
            return []
        for path in (("contents",), ("messages",), ("input", "contents")):
            obj = llm_request
            for attr in path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if obj is not None:
                try:
                    return [{"role": getattr(m, "role", "user"), "content": str(getattr(m, "text", m))[:8000]} for m in obj]
                except Exception:
                    pass
        return []

    @staticmethod
    def _extract_model(obj: Any) -> Optional[str]:
        if obj is None:
            return None
        for attr in ("model", "model_name", "model_id"):
            v = getattr(obj, attr, None)
            if v:
                return str(v)
        return None

    @staticmethod
    def _extract_output(llm_response: Any) -> str:
        if llm_response is None:
            return ""
        for path in (("text",), ("content", "parts", 0, "text"), ("candidates", 0, "content", "parts", 0, "text")):
            obj: Any = llm_response
            for step in path:
                try:
                    obj = obj[step] if isinstance(step, int) else getattr(obj, step, None)
                except (KeyError, IndexError, AttributeError):
                    obj = None
                if obj is None:
                    break
            if obj is not None:
                return str(obj)[:16000]
        return str(llm_response)[:16000]

    @staticmethod
    def _extract_int(obj: Any, path: tuple) -> int:
        cur: Any = obj
        for step in path:
            cur = getattr(cur, step, None)
            if cur is None:
                return 0
        try:
            return int(cur)
        except (TypeError, ValueError):
            return 0
