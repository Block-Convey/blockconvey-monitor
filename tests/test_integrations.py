"""Smoke tests for the four ported integration modules.

Each test imports the public symbol and instantiates it with a fake
api_key + project_id. No network calls are made.
"""

import pytest

from blockconvey import (
    PRISMtraceADKAdapter,
    PRISMtraceLangGraphHandler,
    wrap_langgraph,
    install_litellm,
    PRISMtraceTracingProcessor,
    install_openai_agents,
)


# ---------------------------------------------------------------------------
# Google ADK adapter
# ---------------------------------------------------------------------------

class TestPRISMtraceADKAdapter:
    def test_instantiation(self):
        adapter = PRISMtraceADKAdapter(
            api_key="test-key",
            project_id="test-project",
            agent_name="test-agent",
        )
        assert adapter.api_key == "test-key"
        assert adapter.project_id == "test-project"
        assert adapter.agent_name == "test-agent"
        assert adapter.endpoint == "https://prismtrace.blockconvey.com"

    def test_custom_endpoint(self):
        adapter = PRISMtraceADKAdapter(
            api_key="k",
            project_id="p",
            endpoint="https://custom.example.com/",
        )
        assert adapter.endpoint == "https://custom.example.com"

    def test_session_id_auto_generated(self):
        adapter = PRISMtraceADKAdapter(api_key="k", project_id="p")
        assert adapter.session_id is not None
        assert len(adapter.session_id) > 0

    def test_callback_methods_exist(self):
        adapter = PRISMtraceADKAdapter(api_key="k", project_id="p")
        assert callable(adapter.before_model)
        assert callable(adapter.after_model)
        assert callable(adapter.before_tool)
        assert callable(adapter.after_tool)
        assert callable(adapter.before_agent)
        assert callable(adapter.after_agent)
        assert callable(adapter.record_model_error)
        assert callable(adapter.record_tool_error)
        assert callable(adapter.record_runner_error)

    def test_before_model_with_none_context(self):
        adapter = PRISMtraceADKAdapter(api_key="k", project_id="p")
        adapter.before_model(callback_context=None, llm_request=None)

    def test_extract_agent_context_none(self):
        ctx = PRISMtraceADKAdapter._extract_agent_context(None)
        assert ctx["agent_name"] is None
        assert ctx["agent_path"] == []


# ---------------------------------------------------------------------------
# LangGraph handler
# ---------------------------------------------------------------------------

class TestPRISMtraceLangGraphHandler:
    def test_instantiation(self):
        handler = PRISMtraceLangGraphHandler(
            api_key="test-key",
            project_id="test-project",
            agent_name="test-graph",
        )
        assert handler.agent_name == "test-graph"
        assert handler.monitor is not None

    def test_custom_endpoint(self):
        handler = PRISMtraceLangGraphHandler(
            api_key="test-key",
            project_id="test-project",
            endpoint="https://custom.example.com",
        )
        assert handler.monitor.base_url == "https://custom.example.com"

    def test_inherits_callback_handler(self):
        from blockconvey.integrations.langchain import BlockConveyCallbackHandler
        handler = PRISMtraceLangGraphHandler(api_key="k", project_id="p")
        assert isinstance(handler, BlockConveyCallbackHandler)

    def test_emit_trace_tags_model_with_langgraph(self):
        handler = PRISMtraceLangGraphHandler(api_key="k", project_id="p")
        captured = {}
        handler.monitor.trace = lambda **kw: captured.update(kw)
        handler._emit_trace(
            input_messages=[{"role": "user", "content": "hi"}],
            output_message="hello",
            model="gpt-4o",
        )
        assert captured["model"].startswith("[langgraph]")
        assert "gpt-4o" in captured["model"]

    def test_emit_trace_does_not_double_tag(self):
        handler = PRISMtraceLangGraphHandler(api_key="k", project_id="p")
        captured = {}
        handler.monitor.trace = lambda **kw: captured.update(kw)
        handler._emit_trace(model="[langgraph] gpt-4o")
        assert captured["model"] == "[langgraph] gpt-4o"

    def test_on_llm_end_tags_model(self):
        from unittest.mock import MagicMock
        handler = PRISMtraceLangGraphHandler(api_key="k", project_id="p")
        captured = {}
        handler.monitor.trace = lambda **kw: captured.update(kw)

        handler._start_times["run-1"] = 0
        handler._inputs["run-1"] = [{"role": "user", "content": "test"}]

        response = MagicMock()
        gen = MagicMock()
        gen.text = "response text"
        response.generations = [[gen]]
        response.llm_output = {"model_name": "claude-sonnet-4-6", "token_usage": {}}

        handler.on_llm_end(response, run_id="run-1")
        assert captured["model"].startswith("[langgraph]")
        assert "claude-sonnet-4-6" in captured["model"]

    def test_direct_emit_trace_tags_non_llm_event(self):
        handler = PRISMtraceLangGraphHandler(api_key="k", project_id="p")
        captured = {}
        handler.monitor.trace = lambda **kw: captured.update(kw)
        handler._emit_trace(
            input_messages=[{"role": "tool", "content": "result"}],
            output_message="tool output",
            model="tool:calculator",
        )
        assert captured["model"].startswith("[langgraph]")
        assert "tool:calculator" in captured["model"]


class TestWrapGraph:
    def test_wrap_graph_injects_callbacks(self):
        handler = PRISMtraceLangGraphHandler(api_key="k", project_id="p")

        class FakeGraph:
            def __init__(self):
                self.last_config = None

            def invoke(self, input, config=None, **kwargs):
                self.last_config = config
                return {"result": "ok"}

        graph = FakeGraph()
        wrap_langgraph(graph, handler)
        graph.invoke({"input": "hello"})
        assert handler in graph.last_config["callbacks"]

    def test_wrap_graph_preserves_existing_callbacks(self):
        handler = PRISMtraceLangGraphHandler(api_key="k", project_id="p")
        existing_cb = object()

        class FakeGraph:
            def __init__(self):
                self.last_config = None

            def invoke(self, input, config=None, **kwargs):
                self.last_config = config
                return {}

        graph = FakeGraph()
        wrap_langgraph(graph, handler)
        graph.invoke({"input": "x"}, config={"callbacks": [existing_cb]})
        assert existing_cb in graph.last_config["callbacks"]
        assert handler in graph.last_config["callbacks"]

    def test_wrap_graph_idempotent(self):
        handler = PRISMtraceLangGraphHandler(api_key="k", project_id="p")

        class FakeGraph:
            def invoke(self, input, config=None, **kwargs):
                return {}

        graph = FakeGraph()
        wrap_langgraph(graph, handler)
        first_invoke = graph.invoke
        wrap_langgraph(graph, handler)
        assert graph.invoke is first_invoke


# ---------------------------------------------------------------------------
# LiteLLM callback
# ---------------------------------------------------------------------------

class TestInstallLitellm:
    def test_install_litellm_is_callable(self):
        assert callable(install_litellm)

    def test_install_litellm_registers_callback(self):
        import litellm
        original_success = list(litellm.success_callback or [])
        original_failure = list(litellm.failure_callback or [])
        try:
            forwarder = install_litellm(api_key="k", project_id="p")
            assert forwarder in litellm.success_callback
        finally:
            litellm.success_callback = original_success
            litellm.failure_callback = original_failure


# ---------------------------------------------------------------------------
# OpenAI Agents tracing processor
# ---------------------------------------------------------------------------

class TestPRISMtraceTracingProcessor:
    def test_instantiation(self):
        processor = PRISMtraceTracingProcessor(
            api_key="test-key",
            project_id="test-project",
            agent_name="test-agent",
        )
        assert processor.api_key == "test-key"
        assert processor.project_id == "test-project"
        assert processor.agent_name == "test-agent"
        assert processor.endpoint == "https://prismtrace.blockconvey.com"

    def test_protocol_methods_exist(self):
        processor = PRISMtraceTracingProcessor(api_key="k", project_id="p")
        assert callable(processor.on_trace_start)
        assert callable(processor.on_trace_end)
        assert callable(processor.on_span_start)
        assert callable(processor.on_span_end)
        assert callable(processor.shutdown)
        assert callable(processor.force_flush)

    def test_shutdown(self):
        processor = PRISMtraceTracingProcessor(api_key="k", project_id="p")
        processor.shutdown()
        assert processor._trace_sessions == {}

    def test_force_flush_is_noop(self):
        processor = PRISMtraceTracingProcessor(api_key="k", project_id="p")
        processor.force_flush()


class TestInstallOpenaiAgents:
    def test_install_openai_agents_is_callable(self):
        assert callable(install_openai_agents)

    def test_install_openai_agents_registers_processor(self):
        processor = install_openai_agents(api_key="k", project_id="p")
        assert isinstance(processor, PRISMtraceTracingProcessor)
        assert processor.api_key == "k"
        processor.shutdown()
