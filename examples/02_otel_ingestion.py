"""Ingesting real telemetry: OpenTelemetry GenAI spans.

Any pipeline that can hand you span dictionaries works: an OTLP
collector export, a Kafka topic of spans, a vendor export API, or a
JSONL dump. The adapter normalizes them; everything downstream is
identical to the quickstart.

    python examples/02_otel_ingestion.py
"""

from soulchain import Ed25519Signer, OTelGenAIAdapter, Soulchain

NANO = 10**9

# Two spans of one trace, as they come out of an OTLP JSON export:
# an inference span (gen_ai.operation.name=chat) and a child tool span.
spans = [
    {
        "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
        "span_id": "00f067aa0ba902b7",
        "start_time_unix_nano": 1_754_000_000 * NANO,
        "end_time_unix_nano": 1_754_000_002 * NANO,
        "status": {"code": "OK"},
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "production-model",
            "gen_ai.usage.input_tokens": 220,
            "gen_ai.usage.output_tokens": 180,
            "gen_ai.input.messages": [{"role": "user", "content": "Where is my refund?"}],
            "gen_ai.output.messages": [
                {"role": "assistant", "content": "Your refund was issued on Friday."}
            ],
        },
    },
    {
        "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
        "span_id": "53995c3f42cd8ad8",
        "parent_span_id": "00f067aa0ba902b7",
        "start_time_unix_nano": 1_754_000_000 * NANO + NANO // 2,
        "end_time_unix_nano": 1_754_000_001 * NANO,
        "status": {"code": "OK"},
        "attributes": {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "lookup_refund",
        },
    },
]

records = OTelGenAIAdapter().records(spans)
for r in records:
    print(f"{r.interaction_id}: tools={[t.name for t in r.tool_calls]} tokens={r.output_tokens}")

# Feed records into the lifecycle exactly as in the quickstart:
sc = Soulchain(agent_id="refund-agent", signer=Ed25519Signer.generate())
for r in records:
    sc.observe(r)
progress = sc.enrollment_progress
print(f"enrollment progress: {progress[0]}/{progress[1]} observations")
