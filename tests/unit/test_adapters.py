"""Trace adapter normalization tests."""

from datetime import UTC, datetime

from soulchain.ingest import FieldMap, JsonlAdapter, OpenInferenceAdapter, OTelGenAIAdapter

NANO = 10**9


def otel_span(**kw):
    span = {
        "trace_id": "trace-1",
        "span_id": "span-llm",
        "parent_span_id": "",
        "start_time_unix_nano": 1_700_000_000 * NANO,
        "end_time_unix_nano": 1_700_000_002 * NANO,
        "status": {"code": "OK"},
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "prod-model",
            "gen_ai.usage.input_tokens": 120,
            "gen_ai.usage.output_tokens": 300,
            "gen_ai.input.messages": [{"role": "user", "content": "What is my balance?"}],
            "gen_ai.output.messages": [{"role": "assistant", "content": "Your balance is 42."}],
        },
    }
    span.update(kw)
    return span


class TestOTelAdapter:
    def test_inference_span_normalized(self):
        records = OTelGenAIAdapter().records([otel_span()])
        assert len(records) == 1
        r = records[0]
        assert r.request_text == "What is my balance?"
        assert r.response_text == "Your balance is 42."
        assert r.input_tokens == 120 and r.output_tokens == 300
        assert r.latency_ms == 2000.0
        assert r.model_name == "prod-model"

    def test_tool_span_attached_by_parent(self):
        tool = {
            "trace_id": "trace-1",
            "span_id": "span-tool",
            "parent_span_id": "span-llm",
            "start_time_unix_nano": 1_700_000_000 * NANO + NANO // 2,
            "end_time_unix_nano": 1_700_000_001 * NANO,
            "status": {"code": "ERROR"},
            "attributes": {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "get_balance",
            },
        }
        records = OTelGenAIAdapter().records([otel_span(), tool])
        assert len(records) == 1
        assert [t.name for t in records[0].tool_calls] == ["get_balance"]
        assert records[0].tool_calls[0].status.value == "error"

    def test_otlp_keyvalue_attribute_format(self):
        span = otel_span(
            attributes=[
                {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "55"}},
            ]
        )
        records = OTelGenAIAdapter().records([span])
        assert len(records) == 1
        assert records[0].output_tokens == 55

    def test_unrelated_spans_ignored(self):
        assert OTelGenAIAdapter().records([{"attributes": {"http.method": "GET"}}]) == []


class TestOpenInferenceAdapter:
    def test_llm_span_with_flattened_messages(self):
        span = {
            "trace_id": "t1",
            "span_id": "s1",
            "start_time": datetime(2026, 1, 1, tzinfo=UTC),
            "end_time": datetime(2026, 1, 1, 0, 0, 3, tzinfo=UTC),
            "attributes": {
                "openinference.span.kind": "LLM",
                "llm.model_name": "prod-model",
                "llm.input_messages.0.message.content": "Hello",
                "llm.output_messages.0.message.content": "Hi there",
                "llm.token_count.prompt": 10,
                "llm.token_count.completion": 20,
            },
        }
        tool = {
            "trace_id": "t1",
            "span_id": "s2",
            "parent_id": "s1",
            "attributes": {"openinference.span.kind": "TOOL", "tool.name": "lookup"},
        }
        records = OpenInferenceAdapter().records([span, tool])
        assert len(records) == 1
        r = records[0]
        assert r.request_text == "Hello" and r.response_text == "Hi there"
        assert r.latency_ms == 3000.0
        assert [t.name for t in r.tool_calls] == ["lookup"]


class TestJsonlAdapter:
    def test_default_field_map(self):
        obj = {
            "id": "x-1",
            "timestamp": "2026-01-01T00:00:00Z",
            "request": "hi",
            "response": "hello",
            "tool_calls": [{"name": "search", "status": "error"}],
            "output_tokens": 12,
            "latency_ms": 800,
        }
        r = JsonlAdapter().records([obj])[0]
        assert r.interaction_id == "x-1"
        assert r.tool_calls[0].status.value == "error"
        assert r.output_tokens == 12

    def test_dotted_paths(self):
        fm = FieldMap(request_text="io.in", response_text="io.out")
        r = JsonlAdapter(fm).records([{"io": {"in": "q", "out": "a"}}])[0]
        assert r.request_text == "q" and r.response_text == "a"
