"""LiteLLM callback integration for universal-gateway trace ingestion.

Registers on LiteLLM's ``success_callback`` / ``failure_callback`` lists
so every completion routed through LiteLLM is automatically traced to
PRISMtrace with ``framework="litellm"`` metadata.

Usage:

    import litellm
    from blockconvey import install_litellm

    install_litellm(api_key="pt-sk-...", project_id="<uuid>")

    response = litellm.completion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hello"}],
    )
"""

import uuid
from datetime import datetime
from typing import Any, Optional

import httpx

_FRAMEWORK_TAG = "litellm"
_DEFAULT_ENDPOINT = "https://prismtrace.blockconvey.com"


class _LiteLLMTraceForwarder:
    """Holds config + HTTP client; appended once to litellm's callback lists."""

    def __init__(
        self,
        api_key: str,
        project_id: str,
        endpoint: str,
        agent_name: str,
        session_id_factory: Optional[Any] = None,
    ) -> None:
        self.api_key = api_key
        self.project_id = project_id
        self.endpoint = endpoint.rstrip("/")
        self.agent_name = agent_name
        self.session_id_factory = session_id_factory or (lambda kwargs: str(uuid.uuid4()))
        self._http = httpx.Client(
            headers={
                "X-PRISMtrace-Key": api_key,
                "Content-Type": "application/json",
            },
            timeout=10,
        )

    def __call__(
        self,
        kwargs: dict,
        completion_response: Any = None,
        start_time: Any = None,
        end_time: Any = None,
    ) -> None:
        try:
            self._forward(kwargs, completion_response, start_time, end_time, error=None)
        except Exception:
            pass

    def on_failure(
        self,
        kwargs: dict,
        exception: BaseException,
        start_time: Any = None,
        end_time: Any = None,
    ) -> None:
        try:
            self._forward(kwargs, None, start_time, end_time, error=str(exception))
        except Exception:
            pass

    def _forward(
        self,
        kwargs: dict,
        completion_response: Any,
        start_time: Any,
        end_time: Any,
        error: Optional[str],
    ) -> None:
        underlying_model = (kwargs or {}).get("model") or "unknown"
        tagged_model = f"{_FRAMEWORK_TAG}:{underlying_model}"

        latency_ms = _latency_ms(start_time, end_time)
        input_messages = _normalize_messages((kwargs or {}).get("messages") or [])
        output_message = _extract_completion_text(completion_response) if not error else f"[litellm error] {error}"

        token_input = _safe_int(_dig(completion_response, ("usage", "prompt_tokens")))
        token_output = _safe_int(_dig(completion_response, ("usage", "completion_tokens")))

        per_call_meta = (kwargs or {}).get("metadata") or {}
        session_id = per_call_meta.get("session_id") or self.session_id_factory(kwargs)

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
                "framework": "litellm",
                "agent_name": self.agent_name,
                "agent_id": self.agent_name,
                "source": "litellm-gateway",
                "session_id": session_id,
                "underlying_provider_model": underlying_model,
                "error": error,
            },
        }
        self._http.post(f"{self.endpoint}/api/traces", json=payload)


def install(
    api_key: str,
    project_id: str,
    endpoint: str = _DEFAULT_ENDPOINT,
    agent_name: str = "litellm-gateway",
    session_id_factory: Optional[Any] = None,
) -> _LiteLLMTraceForwarder:
    """Register a PRISMtrace forwarder on LiteLLM's callback lists.

    Returns the forwarder instance. Idempotent: calling ``install()``
    twice replaces the previous forwarder rather than stacking duplicates.
    """
    try:
        import litellm  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "litellm is required. Install with: pip install litellm"
        ) from exc

    forwarder = _LiteLLMTraceForwarder(
        api_key=api_key,
        project_id=project_id,
        endpoint=endpoint,
        agent_name=agent_name,
        session_id_factory=session_id_factory,
    )

    def _filter(lst: list) -> list:
        return [cb for cb in lst if not isinstance(cb, _LiteLLMTraceForwarder)]

    if hasattr(litellm, "success_callback"):
        litellm.success_callback = _filter(litellm.success_callback or []) + [forwarder]
    if hasattr(litellm, "failure_callback"):
        litellm.failure_callback = _filter(litellm.failure_callback or []) + [forwarder.on_failure]

    return forwarder


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _latency_ms(start: Any, end: Any) -> int:
    if start is None or end is None:
        return 0
    try:
        if isinstance(start, datetime) and isinstance(end, datetime):
            return int((end - start).total_seconds() * 1000)
        return int((float(end) - float(start)) * 1000)
    except (TypeError, ValueError):
        return 0


def _normalize_messages(messages: Any) -> list:
    if not isinstance(messages, list):
        return []
    out = []
    for m in messages:
        if isinstance(m, dict):
            out.append({"role": str(m.get("role", "user")), "content": str(m.get("content", ""))[:16000]})
    return out


def _extract_completion_text(response: Any) -> str:
    if response is None:
        return ""
    for path in (("choices", 0, "message", "content"), ("choices", 0, "text")):
        v = _dig(response, path)
        if v:
            return str(v)[:16000]
    return str(response)[:16000]


def _dig(obj: Any, path: tuple) -> Any:
    cur = obj
    for step in path:
        try:
            cur = cur[step] if isinstance(step, int) else (getattr(cur, step, None) if not isinstance(cur, dict) else cur.get(step))
        except (KeyError, IndexError, AttributeError, TypeError):
            return None
        if cur is None:
            return None
    return cur


def _safe_int(v: Any) -> int:
    try:
        return int(v) if v is not None else 0
    except (TypeError, ValueError):
        return 0
