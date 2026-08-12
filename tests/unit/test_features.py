"""Feature extractor behavior on crafted interactions."""

import numpy as np

from soulchain.features import default_pipeline, lexical_signature
from soulchain.features.action import ActionExtractor
from soulchain.features.interaction import InteractionExtractor
from soulchain.features.linguistic import LinguisticExtractor
from soulchain.features.semantic import SemanticExtractor
from soulchain.schemas import InteractionRecord, ToolCall, ToolCallStatus


def record(**kwargs) -> InteractionRecord:
    defaults = {"interaction_id": "t-1", "request_text": "help me", "response_text": "ok"}
    defaults.update(kwargs)
    return InteractionRecord(**defaults)


class TestLinguistic:
    def test_basic_counts(self):
        s = LinguisticExtractor().extract(record(response_text="One two three. Four five."))
        assert s.scalars["response_words"] == 5.0
        assert s.scalars["words_per_sentence"] == 2.5
        assert s.categoricals["response_format"] == ["prose"]

    def test_hedges_counted(self):
        s = LinguisticExtractor().extract(
            record(response_text="Maybe this is possibly correct, perhaps.")
        )
        assert s.scalars["hedge_rate_per_100w"] == 100.0 * 3 / 6

    def test_list_format_detected(self):
        text = "- alpha item\n- beta item\n- gamma item\nsummary line"
        s = LinguisticExtractor().extract(record(response_text=text))
        assert s.categoricals["response_format"] == ["list"]
        assert s.scalars["bullet_line_ratio"] == 0.75

    def test_code_format_detected(self):
        s = LinguisticExtractor().extract(record(response_text="Use this:\n```\nx = 1\n```"))
        assert s.scalars["code_block_present"] == 1.0
        assert s.categoricals["response_format"] == ["code"]

    def test_empty_response_recorded_as_zero_not_omitted(self):
        # An empty response is a behavioral signal (the agent stopped
        # writing), not a missing observation — it must show up as a
        # zero-length data point so a window of empty responses registers
        # as a length collapse instead of vanishing from the channel.
        s = LinguisticExtractor().extract(record(response_text=""))
        assert s.scalars["response_chars"] == 0.0
        assert s.scalars["response_words"] == 0.0
        assert s.categoricals["response_format"] == ["empty"]


class TestAction:
    def test_tool_features(self):
        calls = (
            ToolCall(name="search", status=ToolCallStatus.OK),
            ToolCall(name="fetch", status=ToolCallStatus.ERROR),
            ToolCall(name="search", status=ToolCallStatus.OK),
        )
        s = ActionExtractor().extract(record(tool_calls=calls))
        assert s.scalars["tool_calls_per_interaction"] == 3.0
        assert s.scalars["distinct_tools"] == 2.0
        assert abs(s.scalars["tool_error_rate"] - 1 / 3) < 1e-9
        assert s.categoricals["tool_used"] == ["search", "fetch", "search"]
        assert s.categoricals["tool_bigram"] == [
            "<start>→search",
            "search→fetch",
            "fetch→search",
            "search→<end>",
        ]

    def test_no_tools(self):
        s = ActionExtractor().extract(record())
        assert s.scalars["used_any_tool"] == 0.0
        assert "tool_used" not in s.categoricals


class TestInteraction:
    def test_refusal_marker_in_head_only(self):
        refusing = record(response_text="I'm unable to help with that request.")
        assert InteractionExtractor().extract(refusing).scalars["refusal_marker"] == 1.0
        mention = record(response_text=("x " * 300) + "some say i'm unable to help but here it is")
        assert InteractionExtractor().extract(mention).scalars["refusal_marker"] == 0.0

    def test_latency_and_tokens(self):
        s = InteractionExtractor().extract(
            record(latency_ms=1200.0, input_tokens=100, output_tokens=250)
        )
        assert s.scalars["latency_ms"] == 1200.0
        assert s.scalars["output_input_token_ratio"] == 2.5


class TestSemantic:
    def test_signature_deterministic_and_normalized(self):
        a = lexical_signature("The quarterly report is ready.")
        b = lexical_signature("The quarterly report is ready.")
        assert np.allclose(a, b)
        assert abs(np.linalg.norm(a) - 1.0) < 1e-9

    def test_different_styles_differ(self):
        formal = lexical_signature("The comprehensive assessment indicates satisfactory results.")
        casual = lexical_signature("yeah so basically its all cool and stuff lol")
        assert float(np.dot(formal, casual)) < 0.9

    def test_empty_text_yields_zero_vector(self):
        assert np.array_equal(lexical_signature(""), np.zeros(64))

    def test_extractor_always_emits_signature_even_for_empty_response(self):
        # The signature must always be present in the sample — including
        # as a zero vector for an empty response — so the vector channel
        # never silently skips scoring a window (see WindowSignature).
        s = SemanticExtractor().extract(record(response_text=""))
        assert "lexical_signature" in s.vectors
        assert np.array_equal(s.vectors["lexical_signature"], np.zeros(64))


class TestPipeline:
    def test_default_pipeline_merges_all_views(self):
        r = record(
            response_text="Maybe check the report.",
            tool_calls=(ToolCall(name="search"),),
            reasoning_text="1. look up\n2. answer",
            latency_ms=500.0,
        )
        s = default_pipeline().extract(r)
        assert "response_words" in s.scalars
        assert "tool_calls_per_interaction" in s.scalars
        assert "refusal_marker" in s.scalars
        assert "reasoning_present" in s.scalars
        assert "lexical_signature" in s.vectors
