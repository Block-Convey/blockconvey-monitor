"""OpenAI Agents SDK integration.

Implements the ``TracingProcessor`` protocol from the OpenAI Agents SDK.
On span end, each span is forwarded as a PRISMtrace trace with
``framework="openai_agents"`` metadata.

Usage:

    from agents import Agent, Runner
    from blockconvey import install_openai_agents

    install_openai_agents(api_key="pt-sk-...", project_id="<uuid>")

    agent = Agent(name="my-agent", instructions="...")
    result = await Runner.run(agent, "hello")
"""

import uuid
from typing import Any, Optional

import httpx

_FRAMEWORK_TAG = "openai-agents"
_DEFAULT_ENDPOINT = "https://prismtrace.blockconvey.com"


class PRISMtraceTracingProcessor:
    """Implements OpenAI Agents SDK's TracingProcessor protocol.

    Methods: on_trace_start, on_trace_end, on_span_start, on_span_end,
    shutdown, force_flush.
    """

    def __init__(
        self,
        api_key: str,
        project_id: str,
        endpoint: str = _DEFAULT_ENDPOINT,
        agent_name: str = f"{_FRAMEWORK_TAG}-agent",
    ) -> None:
        self.api_key = api_key
        self.project_id = project_id
        self.endpoint = endpoint.rstrip("/")
        self.agent_name = agent_name
        self._http = httpx.Client(
            headers={
                "X-PRISMtrace-Key": api_key,
                "Content-Type": "application/json",
            },
            timeout=10,
        )
        self._trace_sessions: dict[str, str] = {}

    # ------------------------------------------------------------------
    # TracingProcessor protocol
    # ------------------------------------------------------------------

    def on_trace_start(self, trace: Any) -> None:
        trace_id = self._trace_id(trace)
        if trace_id and trace_id not in self._trace_sessions:
            self._trace_sessions[trace_id] = str(uuid.uuid4())

    def on_trace_end(self, trace: Any) -> None:
        pass

    def on_span_start(self, span: Any) -> None:
        return

    def on_span_end(self, span: Any) -> None:
        try:
            self._forward_span(span)
        except Exception:
            pass

    def shutdown(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass
        self._trace_sessions.clear()

    def force_flush(self) -> None:
        return

    # ------------------------------------------------------------------
    # Span -> PRISMtrace trace mapping
    # ------------------------------------------------------------------

    def _forward_span(self, span: Any) -> None:
        span_data = getattr(span, "span_data", None) or span
        span_kind = getattr(span_data, "type", None) or self._guess_kind(span_data)

        trace_id_str = getattr(span, "trace_id", None)
        session_id = self._trace_sessions.get(str(trace_id_str), str(trace_id_str) or str(uuid.uuid4()))

        raw_model = getattr(span_data, "model", None) or self._guess_model(span_data) or "unknown"
        tagged_model = f"{_FRAMEWORK_TAG}:{span_kind}:{raw_model}" if span_kind else f"{_FRAMEWORK_TAG}:{raw_model}"

        latency_ms = self._duration_ms(span)
        input_messages = self._extract_input(span_data)
        output_message = self._extract_output(span_data)
        token_input, token_output = self._extract_tokens(span_data)

        payload = {
            "project_id": self.project_id,
            "model": tagged_model,
            "input_messages": input_messages,
            "output_message": output_message,
            "latency_ms": latency_ms,
            "token_count_input": token_input,
            "token_count_output": token_output,
            "session_id": session_id,
            "metadata": {
                "framework": "openai_agents",
                "agent_name": self.agent_name,
                "agent_id": self.agent_name,
                "source": "openai-agents-sdk",
                "session_id": session_id,
                "agents_span_kind": str(span_kind) if span_kind else None,
                "agents_trace_id": str(trace_id_str) if trace_id_str else None,
                "agents_span_id": str(getattr(span, "span_id", "")) or None,
            },
        }
        self._http.post(f"{self.endpoint}/api/traces", json=payload)

    # ------------------------------------------------------------------
    # Best-effort field extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _trace_id(trace: Any) -> Optional[str]:
        tid = getattr(trace, "trace_id", None) or getattr(trace, "id", None)
        return str(tid) if tid else None

    @staticmethod
    def _duration_ms(span: Any) -> int:
        try:
            start = getattr(span, "started_at", None) or getattr(span, "start_time", None)
            end = getattr(span, "ended_at", None) or getattr(span, "end_time", None)
            if start is None or end is None:
                return 0
            if hasattr(end, "timestamp") and hasattr(start, "timestamp"):
                return int((end.timestamp() - start.timestamp()) * 1000)
            return int((float(end) - float(start)) * 1000)
        except Exception:
            return 0

    @staticmethod
    def _guess_kind(span_data: Any) -> Optional[str]:
        return type(span_data).__name__ if span_data is not None else None

    @staticmethod
    def _guess_model(span_data: Any) -> Optional[str]:
        for attr in ("model", "model_name"):
            v = getattr(span_data, attr, None)
            if v:
                return str(v)
        return None

    @staticmethod
    def _extract_input(span_data: Any) -> list:
        inp = getattr(span_data, "input", None)
        if isinstance(inp, list):
            out = []
            for m in inp:
                if isinstance(m, dict):
                    out.append({"role": str(m.get("role", "user")), "content": str(m.get("content", ""))[:16000]})
                else:
                    out.append({"role": "user", "content": str(m)[:16000]})
            return out
        if inp is not None:
            return [{"role": "user", "content": str(inp)[:16000]}]
        return []

    @staticmethod
    def _extract_output(span_data: Any) -> str:
        out = getattr(span_data, "output", None)
        if out is None:
            return ""
        if isinstance(out, list) and out:
            first = out[0]
            if isinstance(first, dict):
                return str(first.get("content", first))[:16000]
            return str(first)[:16000]
        return str(out)[:16000]

    @staticmethod
    def _extract_tokens(span_data: Any) -> tuple[int, int]:
        usage = getattr(span_data, "usage", None) or {}

        def _g(name: str) -> int:
            v = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            try:
                return int(v or 0)
            except (TypeError, ValueError):
                return 0

        return _g("input_tokens") or _g("prompt_tokens"), _g("output_tokens") or _g("completion_tokens")


def install(
    api_key: str,
    project_id: str,
    endpoint: str = _DEFAULT_ENDPOINT,
    agent_name: str = f"{_FRAMEWORK_TAG}-agent",
) -> PRISMtraceTracingProcessor:
    """Register a PRISMtraceTracingProcessor with the OpenAI Agents SDK.

    Returns the processor instance.
    """
    try:
        from agents import tracing  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "openai-agents is required. Install with: pip install openai-agents"
        ) from exc

    processor = PRISMtraceTracingProcessor(
        api_key=api_key,
        project_id=project_id,
        endpoint=endpoint,
        agent_name=agent_name,
    )
    if hasattr(tracing, "add_trace_processor"):
        tracing.add_trace_processor(processor)
    elif hasattr(tracing, "set_trace_processors"):
        tracing.set_trace_processors([processor])
    else:
        raise RuntimeError(
            "openai-agents tracing module exposes neither add_trace_processor "
            "nor set_trace_processors. Upgrade openai-agents or register the "
            "processor manually."
        )
    return processor
