"""LangGraph integration helper.

Provides ``PRISMtraceLangGraphHandler`` (a LangChain-callback-compatible
handler tagged for LangGraph) and ``wrap_graph()`` which monkey-patches a
compiled graph so the handler is automatically injected into every
``invoke`` / ``ainvoke`` / ``stream`` / ``astream`` call.

Usage:

    from blockconvey import PRISMtraceLangGraphHandler, wrap_langgraph

    handler = PRISMtraceLangGraphHandler(
        api_key="pt-sk-...", project_id="<uuid>", agent_name="MyGraph",
    )

    # Option A: pass the handler manually
    result = graph.invoke(state, config={"callbacks": [handler]})

    # Option B: wrap the graph for automatic tracing
    wrap_langgraph(graph, handler)
    result = graph.invoke(state)
"""

from __future__ import annotations

import time
from typing import Any, Optional

from blockconvey.integrations.langchain import BlockConveyCallbackHandler

_FRAMEWORK_TAG = "[langgraph]"


class PRISMtraceLangGraphHandler(BlockConveyCallbackHandler):
    """LangChain-callback-compatible handler tagged for LangGraph traces.

    Subclass of ``BlockConveyCallbackHandler`` that tags every emitted
    trace's model name with ``[langgraph]`` so the server-side
    architecture extractor detects ``framework="langgraph"``.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        project_id: Optional[str] = None,
        endpoint: Optional[str] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        blocking: bool = False,
        fallback_message: str = "I'm not able to help with that request.",
    ):
        super().__init__(
            api_key=api_key,
            project_id=project_id,
            agent_name=agent_name,
            agent_id=agent_id,
            blocking=blocking,
            fallback_message=fallback_message,
        )
        if endpoint:
            from blockconvey.monitor import BlockConveyMonitor

            self.monitor = BlockConveyMonitor(
                api_key=api_key,
                project_id=project_id,
                base_url=endpoint,
            )

    def on_llm_end(self, response: Any, run_id: Any = None, **kwargs: Any) -> None:
        run_key = str(run_id)
        start = self._start_times.pop(run_key, time.time())
        latency_ms = int((time.time() - start) * 1000)
        inputs = self._inputs.pop(run_key, [])

        output = ""
        if response.generations:
            gen = response.generations[0][0]
            output = gen.text if hasattr(gen, "text") else str(gen)

        model = "unknown"
        if hasattr(response, "llm_output") and response.llm_output:
            model = response.llm_output.get("model_name", "unknown")

        if not str(model).startswith(_FRAMEWORK_TAG):
            model = f"{_FRAMEWORK_TAG} {model}"

        tokens_in = 0
        tokens_out = 0
        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage", {})
            tokens_in = usage.get("prompt_tokens", 0)
            tokens_out = usage.get("completion_tokens", 0)

        if isinstance(inputs, list) and inputs and isinstance(inputs[0], dict):
            input_messages = inputs
        else:
            input_messages = [{"role": "user", "content": str(inputs)}]

        self.monitor.trace(
            input_messages=input_messages,
            output_message=output,
            model=model,
            latency_ms=latency_ms,
            token_count_input=tokens_in,
            token_count_output=tokens_out,
            agent_name=self.agent_name,
            agent_id=self.agent_id,
        )


def wrap_graph(graph: Any, handler: PRISMtraceLangGraphHandler) -> Any:
    """Attach ``handler`` to ``graph`` so every invocation is traced.

    Wraps ``invoke``, ``ainvoke``, ``stream``, and ``astream`` to
    auto-inject the handler. Existing callbacks in the user's config are
    preserved. Re-wrapping is a no-op.

    Returns the same graph object (mutated in place).
    """
    for method_name in ("invoke", "ainvoke", "stream", "astream"):
        if not hasattr(graph, method_name):
            continue
        original = getattr(graph, method_name)
        if getattr(original, "__prismtrace_wrapped__", False):
            continue

        def _make_wrapped(method: Any) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                config = kwargs.get("config") or {}
                callbacks = list(config.get("callbacks") or [])
                if handler not in callbacks:
                    callbacks.append(handler)
                kwargs["config"] = {**config, "callbacks": callbacks}
                return method(*args, **kwargs)

            _wrapped.__prismtrace_wrapped__ = True  # type: ignore[attr-defined]
            _wrapped.__name__ = getattr(method, "__name__", method_name)
            return _wrapped

        setattr(graph, method_name, _make_wrapped(original))
    return graph
