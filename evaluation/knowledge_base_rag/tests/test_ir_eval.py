# Copyright (c) 2026 OceanBase.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline unit tests for standard IR scoring (``ir_eval.py``)."""

from __future__ import annotations

import math

import pytest

from powercontext_eval_knowledge_base_rag.ir_eval import resolve_retrieved_doc_ids, score_retrieval_traces
from powercontext_eval_knowledge_base_rag.models import EvalQuestion, IngestFailure, RetrievalHit, RetrievalTrace

pytest.importorskip("ir_measures")


def test_document_deduplication_keeps_first_rank_and_computes_exact_ir() -> None:
    questions = [
        EvalQuestion(
            query_id="q1",
            question="Which two companies merged?",
            reference_doc_ids=["d1", "d2"],
            question_type="comparison_query",
        )
    ]
    # Hits return d9 at rank 1, then d1 twice (chunks 1 and 2), then d2.
    # Deduplicated doc order: [d9, d1, d2] -> relevant at ranks 2 and 3.
    trace = RetrievalTrace(
        query_id="q1",
        mode="hybrid",
        top_k=3,
        latency_ms=12.0,
        hits=[
            RetrievalHit(chunk_id="c1", document_id="srv_9", score=0.95, text="noise"),
            RetrievalHit(chunk_id="c2", document_id="srv_1", score=0.90, text="doc1 chunk a"),
            RetrievalHit(chunk_id="c3", document_id="srv_1", score=0.88, text="doc1 chunk b"),
            RetrievalHit(chunk_id="c4", relative_path="news/d2.md", score=0.70, text="doc2 chunk a"),
        ],
    )
    doc_map = {"srv_9": "d9", "srv_1": "d1", "news/d2.md": "d2"}
    assert resolve_retrieved_doc_ids(trace, doc_map) == ["d9", "d1", "d2"]

    evals, runtime_info = score_retrieval_traces(
        questions,
        [trace],
        metric_names=["recall", "precision", "mrr", "map", "hit", "ndcg"],
        doc_id_map=doc_map,
    )
    assert len(evals) == 1
    assert runtime_info.ir_measures_version
    res = evals[0]
    assert res.num_queries == 1
    assert res.metrics["R@3"] == pytest.approx(1.0)
    assert res.metrics["P@3"] == pytest.approx(2.0 / 3.0)
    assert res.metrics["RR@3"] == pytest.approx(0.5)
    # AP@3 = (1/2 + 2/3) / 2 = 7/12
    assert res.metrics["AP@3"] == pytest.approx(7.0 / 12.0)
    assert res.metrics["Success@3"] == pytest.approx(1.0)
    assert 0.0 < res.metrics["nDCG@3"] < 1.0


def test_empty_result_answerable_query_scores_zero_and_stays_in_denominator() -> None:
    """RFC 3449 §5.1: answerable queries with hits=[] must score 0.0 in primary denominator."""
    questions = [
        EvalQuestion(query_id="q_hit", question="Hit query", reference_doc_ids=["d1"], question_type="inference_query"),
        EvalQuestion(
            query_id="q_empty", question="Empty query", reference_doc_ids=["d2"], question_type="temporal_query"
        ),
        EvalQuestion(
            query_id="q_missing_trace",
            question="Query missing from trace",
            reference_doc_ids=["d3"],
            question_type="temporal_query",
        ),
    ]
    traces = [
        RetrievalTrace(
            query_id="q_hit",
            mode="fts",
            top_k=5,
            hits=[RetrievalHit(doc_id="d1", score=10.0, text="hit")],
            retrieved_context_ids=["d1"],
        ),
        RetrievalTrace(
            query_id="q_empty",
            mode="fts",
            top_k=5,
            hits=[],
            retrieved_context_ids=[],
        ),
    ]

    evals, _ = score_retrieval_traces(
        questions,
        traces,
        metric_names=["recall", "precision", "mrr", "map", "hit", "ndcg"],
    )
    res = evals[0]
    assert res.num_queries == 3
    assert res.empty_result_queries.count == 2
    assert res.empty_result_queries.query_ids == ["q_empty", "q_missing_trace"]
    assert res.empty_result_queries.ratio == pytest.approx(2.0 / 3.0)

    # q_hit has R@5=1, RR@5=1, AP@5=1, Success@5=1, P@5=0.2, nDCG@5=1; the other two score 0.0.
    assert res.metrics["R@5"] == pytest.approx(1.0 / 3.0)
    assert res.metrics["RR@5"] == pytest.approx(1.0 / 3.0)
    assert res.metrics["AP@5"] == pytest.approx(1.0 / 3.0)
    assert res.metrics["Success@5"] == pytest.approx(1.0 / 3.0)
    assert res.metrics["P@5"] == pytest.approx(0.2 / 3.0)
    assert res.metrics["nDCG@5"] == pytest.approx(1.0 / 3.0)

    per_q = {item.query_id: item for item in res.per_query}
    assert set(per_q.keys()) == {"q_hit", "q_empty", "q_missing_trace"}
    for empty_qid in ("q_empty", "q_missing_trace"):
        assert per_q[empty_qid].empty_result is True
        for val in per_q[empty_qid].metrics.values():
            assert math.isfinite(val)
            assert val == 0.0

    # Breakdown by question_type
    assert res.metrics_by_question_type["inference_query"].num_queries == 1
    assert res.metrics_by_question_type["inference_query"].metrics["R@5"] == pytest.approx(1.0)
    assert res.metrics_by_question_type["temporal_query"].num_queries == 2
    assert res.metrics_by_question_type["temporal_query"].metrics["R@5"] == pytest.approx(0.0)


def test_unanswerable_null_queries_physically_isolated_from_ir_metrics() -> None:
    questions = [
        EvalQuestion(query_id="q_ans", question="Answerable", reference_doc_ids=["d1"], has_answer=True),
        EvalQuestion(
            query_id="q_null_1", question="Null 1", reference_doc_ids=[], has_answer=False, question_type="null_query"
        ),
        EvalQuestion(
            query_id="q_null_2", question="Null 2", reference_doc_ids=[], has_answer=False, question_type="null_query"
        ),
    ]
    traces = [
        RetrievalTrace(query_id="q_ans", mode="vector", top_k=5, retrieved_context_ids=["d1"]),
        RetrievalTrace(
            query_id="q_null_1",
            mode="vector",
            top_k=5,
            hits=[RetrievalHit(doc_id="d9", score=0.42, text="irrelevant")],
            retrieved_context_ids=["d9"],
        ),
        RetrievalTrace(query_id="q_null_2", mode="vector", top_k=5, hits=[], retrieved_context_ids=[]),
    ]

    evals, _ = score_retrieval_traces(questions, traces, metric_names=["recall", "mrr"])
    res = evals[0]
    assert res.num_queries == 1
    assert res.metrics["R@5"] == pytest.approx(1.0)
    assert res.metrics["RR@5"] == pytest.approx(1.0)
    assert [item.query_id for item in res.per_query] == ["q_ans"]

    unans = res.unanswerable_slice
    assert unans.total_queries == 2
    assert unans.queries_with_hits == 1
    assert unans.hit_rate == pytest.approx(0.5)
    assert unans.top_score_stats["max"] == pytest.approx(0.42)


def test_ingest_failures_remain_in_primary_denominator_and_provide_excluding_view() -> None:
    questions = [
        EvalQuestion(query_id="q_ok", question="Healthy doc", reference_doc_ids=["d_ok"]),
        EvalQuestion(query_id="q_fail", question="Failed doc", reference_doc_ids=["d_fail"]),
    ]
    traces = [
        RetrievalTrace(query_id="q_ok", mode="hybrid", top_k=3, retrieved_context_ids=["d_ok"]),
        RetrievalTrace(
            query_id="q_fail",
            mode="hybrid",
            top_k=3,
            retrieved_context_ids=["d_other"],
            gold_docs_ingested=False,
        ),
    ]
    failures = [IngestFailure(doc_id="d_fail", relative_path="fail.md", error="422 parse failed")]

    evals, _ = score_retrieval_traces(questions, traces, metric_names=["recall", "hit"], ingest_failures=failures)
    res = evals[0]
    assert res.num_queries == 2
    assert res.metrics["R@3"] == pytest.approx(0.5)
    assert res.ingest_failure_impact.count == 1
    assert res.ingest_failure_impact.query_ids == ["q_fail"]
    assert res.ingest_failure_impact.metrics_excluding_ingest_failures is not None
    assert res.ingest_failure_impact.metrics_excluding_ingest_failures["R@3"] == pytest.approx(1.0)


def test_graded_relevance_affects_ndcg() -> None:
    questions = [
        EvalQuestion(
            query_id="q_graded",
            question="Graded query",
            reference_doc_ids=["d_high", "d_low"],
            metadata={"relevance_grades": {"d_high": 2, "d_low": 1}},
        )
    ]
    trace_optimal = RetrievalTrace(
        query_id="q_graded", mode="hybrid", top_k=2, retrieved_context_ids=["d_high", "d_low"]
    )
    trace_swapped = RetrievalTrace(query_id="q_graded", mode="fts", top_k=2, retrieved_context_ids=["d_low", "d_high"])

    evals, _ = score_retrieval_traces(questions, [trace_optimal, trace_swapped], metric_names=["ndcg"])
    by_mode = {ev.mode: ev.metrics["nDCG@2"] for ev in evals}
    assert by_mode["hybrid"] == pytest.approx(1.0)
    assert by_mode["fts"] < by_mode["hybrid"]


def test_duplicate_or_unknown_trace_raises_value_error() -> None:
    questions = [EvalQuestion(query_id="q1", question="Q1", reference_doc_ids=["d1"])]
    t1 = RetrievalTrace(query_id="q1", mode="fts", top_k=3)
    with pytest.raises(ValueError, match="Duplicate retrieval trace"):
        score_retrieval_traces(questions, [t1, t1])

    t_unknown = RetrievalTrace(query_id="q_unknown", mode="fts", top_k=3)
    with pytest.raises(ValueError, match="unknown query_id"):
        score_retrieval_traces(questions, [t_unknown])


def test_multi_cutoff_scoring_slices_single_top_k_trace() -> None:
    questions = [
        EvalQuestion(query_id="q1", question="Multi-cutoff query", reference_doc_ids=["d2", "d4"]),
    ]
    trace = RetrievalTrace(
        query_id="q1",
        mode="hybrid",
        top_k=5,
        hits=[
            RetrievalHit(doc_id="d1", score=5.0, text="c1"),
            RetrievalHit(doc_id="d2", score=4.0, text="c2"),
            RetrievalHit(doc_id="d3", score=3.0, text="c3"),
            RetrievalHit(doc_id="d4", score=2.0, text="c4"),
            RetrievalHit(doc_id="d5", score=1.0, text="c5"),
        ],
        retrieved_context_ids=["d1", "d2", "d3", "d4", "d5"],
        retrieved_contexts=["c1", "c2", "c3", "c4", "c5"],
    )

    evals, _ = score_retrieval_traces(
        questions,
        [trace],
        metric_names=["recall", "mrr", "hit"],
        cutoffs=[1, 3, 5],
    )
    assert [(ev.mode, ev.top_k, ev.source_top_k) for ev in evals] == [
        ("hybrid", 1, 5),
        ("hybrid", 3, 5),
        ("hybrid", 5, None),
    ]
    by_k = {ev.top_k: ev.metrics for ev in evals}
    assert by_k[1]["R@1"] == pytest.approx(0.0)
    assert by_k[1]["Success@1"] == pytest.approx(0.0)
    assert by_k[3]["R@3"] == pytest.approx(0.5)
    assert by_k[3]["RR@3"] == pytest.approx(0.5)
    assert by_k[5]["R@5"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="exceeds available trace top_k"):
        score_retrieval_traces(questions, [trace], cutoffs=[10])


def test_cutoff_slicing_aligns_hits_doc_ids_and_contexts_when_leading_hit_has_no_text() -> None:
    from powercontext_eval_knowledge_base_rag.ir_eval import _slice_trace_to_cutoff
    from powercontext_eval_knowledge_base_rag.reporting import build_report

    evidence = "Alpha acquired Gamma in 2024."
    questions = [
        EvalQuestion(
            query_id="q1",
            question="Did Alpha acquire Gamma?",
            reference_doc_ids=["d2"],
            reference_contexts=[evidence],
        ),
    ]
    # First hit has no text (and thus no delivered_context), second hit carries the evidence.
    trace_with_delivered = RetrievalTrace(
        query_id="q1",
        mode="hybrid",
        top_k=2,
        hits=[
            RetrievalHit(doc_id="d1", score=2.0, text="", delivered_context=None),
            RetrievalHit(doc_id="d2", score=1.0, text=evidence, delivered_context=evidence),
        ],
        retrieved_context_ids=["d1", "d2"],
        retrieved_contexts=[evidence],
    )

    sliced_1 = _slice_trace_to_cutoff(trace_with_delivered, 1)
    assert [h.doc_id for h in sliced_1.hits] == ["d1"]
    assert sliced_1.retrieved_context_ids == ["d1"]
    assert sliced_1.retrieved_contexts == []

    report = build_report(
        questions,
        [trace_with_delivered],
        metric_names=["recall"],
        cutoffs=[1, 2],
        evidence_diagnostics_enabled=True,
    )
    assert report.evidence_diagnostics["hybrid@k=1"].exact_count == 0
    assert report.evidence_diagnostics["hybrid@k=1"].missing_count == 1
    assert report.evidence_diagnostics["hybrid@k=1"].empty_context_queries == 1
    assert report.evidence_diagnostics["hybrid@k=2"].exact_count == 1
    assert report.evidence_diagnostics["hybrid@k=2"].missing_count == 0

    # Also verify fallback to hit.text when delivered_context is unset across hits.
    trace_text_only = RetrievalTrace(
        query_id="q1",
        mode="fts",
        top_k=2,
        hits=[
            RetrievalHit(doc_id="d1", score=2.0, text=""),
            RetrievalHit(doc_id="d2", score=1.0, text=evidence),
        ],
        retrieved_context_ids=["d1", "d2"],
        retrieved_contexts=[evidence],
    )
    assert _slice_trace_to_cutoff(trace_text_only, 1).retrieved_contexts == []
    assert _slice_trace_to_cutoff(trace_text_only, 2).retrieved_contexts == [evidence]

    # When context_max_chars dropped the second hit's delivered_context, slicing must not leak hit.text.
    trace_budget_clipped = RetrievalTrace(
        query_id="q1",
        mode="vector",
        top_k=3,
        hits=[
            RetrievalHit(doc_id="d1", score=3.0, text="First hit text", delivered_context="First hit "),
            RetrievalHit(doc_id="d2", score=2.0, text=evidence, delivered_context=None),
            RetrievalHit(doc_id="d3", score=1.0, text="Third hit", delivered_context=None),
        ],
        retrieved_context_ids=["d1", "d2", "d3"],
        retrieved_contexts=["First hit "],
    )
    assert _slice_trace_to_cutoff(trace_budget_clipped, 2).retrieved_contexts == ["First hit "]
