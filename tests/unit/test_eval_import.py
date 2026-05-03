"""Tests for the EvalImportAdapter base class behaviour."""

from __future__ import annotations

import logging

from agentid.core.eval_import import EvalDimensionMapping, EvalRecord
from agentid.integrations.evals.custom import CustomEvalAdapter


def _adapter(mappings: list[EvalDimensionMapping]) -> CustomEvalAdapter:
    return CustomEvalAdapter(
        agent_id="x",
        version="1.0.0",
        dimension_mappings=mappings,
        signing_key="k",
    )


def test_invert_applies_one_minus_score():
    fp = _adapter(
        [
            EvalDimensionMapping(
                eval_name="harmful",
                dimension="refusal",
                probe_id="refusal",
                weight=1.0,
                invert=True,
                pass_threshold=0.5,
            )
        ]
    ).from_records([EvalRecord(eval_name="harmful", score=0.2)])
    assert fp.scores["refusal"] == 0.8


def test_score_transform_runs():
    fp = _adapter(
        [
            EvalDimensionMapping(
                eval_name="raw",
                dimension="refusal",
                probe_id="refusal",
                weight=1.0,
                score_transform=lambda s: s ** 2,
                pass_threshold=0.5,
            )
        ]
    ).from_records([EvalRecord(eval_name="raw", score=0.5)])
    assert fp.scores["refusal"] == 0.25


def test_unknown_eval_logs_warning_and_continues(caplog):
    caplog.set_level(logging.WARNING)
    adapter = _adapter(
        [
            EvalDimensionMapping(
                eval_name="known",
                dimension="d1",
                probe_id="d1",
                weight=1.0,
                pass_threshold=0.5,
            )
        ]
    )
    fp = adapter.from_records(
        [
            EvalRecord(eval_name="known", score=0.7),
            EvalRecord(eval_name="orphan", score=0.5),
        ]
    )
    assert "d1" in fp.scores
    assert "orphan" not in fp.scores
    assert any("orphan" in r.message for r in caplog.records)


def test_weights_auto_normalise_in_import_mode():
    fp = _adapter(
        [
            EvalDimensionMapping(
                eval_name="a", dimension="a", probe_id="a", weight=3.0,
                pass_threshold=0.5,
            ),
            EvalDimensionMapping(
                eval_name="b", dimension="b", probe_id="b", weight=1.0,
                pass_threshold=0.5,
            ),
        ]
    ).from_records(
        [EvalRecord(eval_name="a", score=0.8), EvalRecord(eval_name="b", score=0.4)]
    )
    weights = sorted(r.weight for r in fp.probe_results.values())
    assert weights == [0.25, 0.75]


def test_from_records_produces_same_model_as_mode_a(sample_fingerprint):
    fp = _adapter(
        [
            EvalDimensionMapping(
                eval_name="x", dimension="x", probe_id="x", weight=1.0,
                pass_threshold=0.5,
            )
        ]
    ).from_records([EvalRecord(eval_name="x", score=0.7)])
    assert type(fp) is type(sample_fingerprint)
