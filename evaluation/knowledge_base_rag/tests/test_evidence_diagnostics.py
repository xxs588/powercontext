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

"""Offline unit tests for internal evidence-sentence diagnostics and paper protocol."""

from __future__ import annotations

import pytest

from powercontext_eval_knowledge_base_rag.evidence_diagnostics import (
    evaluate_evidence_diagnostics,
    evaluate_paper_protocol,
)
from powercontext_eval_knowledge_base_rag.models import EvalQuestion, RetrievalHit, RetrievalTrace

pytest.importorskip("rapidfuzz")


def test_three_class_evidence_counting_on_delivered_contexts() -> None:
    exact_fact = "Acme Corp acquired Beta Labs in March 2024 for $500 million."
    fuzzy_fact = "Beta Labs operates three research centers across Europe and Asia."
    missing_fact = "Regulatory approval was granted in October 2024."

    questions = [
        EvalQuestion(
            query_id="q1",
            question="Tell me about the acquisition.",
            reference_doc_ids=["d1"],
            reference_contexts=[exact_fact, fuzzy_fact, missing_fact],
        ),
        EvalQuestion(
            query_id="q_null",
            question="Unanswerable",
            reference_doc_ids=[],
            reference_contexts=[],
            has_answer=False,
        ),
    ]
    traces = {
        "q1": RetrievalTrace(
            query_id="q1",
            mode="hybrid",
            top_k=5,
            retrieved_context_ids=["d1"],
            retrieved_contexts=[
                # Whitespace / newline variation still counts as exact
                "Intro text. Acme Corp acquired Beta Labs\n  in   March 2024 for $500 million. Trailing text.",
                # Minor punctuation/word wrapper difference -> fuzzy (>= 0.85)
                "Background: Beta Labs operates three research center across Europe & Asia today.",
            ],
        )
    }

    summary = evaluate_evidence_diagnostics(questions, traces, threshold=0.85)
    assert summary.answerable_queries == 1
    assert summary.queries_with_evidence == 1
    assert summary.evidence_coverage == pytest.approx(1.0)
    assert summary.total_evidence_sentences == 3
    assert summary.exact_count == 1
    assert summary.fuzzy_count == 1
    assert summary.missing_count == 1
    assert summary.exact_rate == pytest.approx(1.0 / 3.0)
    assert summary.fuzzy_rate == pytest.approx(1.0 / 3.0)
    assert summary.missing_rate == pytest.approx(1.0 / 3.0)
    # Gold doc d1 was recalled, yet one fact is missing -> flagged for chunking/truncation triage.
    assert summary.doc_recalled_missing_query_ids == ["q1"]
    assert summary.per_query[0].doc_recalled_but_evidence_missing is True


def test_does_not_concatenate_separate_contexts_and_keeps_empty_in_denominator() -> None:
    split_fact = "The first half of the sentence connects seamlessly to the second half of the evidence."
    questions = [
        EvalQuestion(
            query_id="q_split",
            question="Split evidence query",
            reference_doc_ids=["d1"],
            reference_contexts=[split_fact],
        ),
        EvalQuestion(
            query_id="q_empty",
            question="Empty delivered context query",
            reference_doc_ids=["d2"],
            reference_contexts=["Some other exact fact."],
        ),
    ]
    traces = {
        "q_split": RetrievalTrace(
            query_id="q_split",
            mode="hybrid",
            top_k=5,
            retrieved_context_ids=["d1"],
            # Split across two separate delivered contexts; evaluator must NOT join them.
            retrieved_contexts=[
                "The first half of the sentence connects",
                "seamlessly to the second half of the evidence.",
            ],
        ),
        "q_empty": RetrievalTrace(
            query_id="q_empty",
            mode="hybrid",
            top_k=5,
            retrieved_context_ids=[],
            retrieved_contexts=[],
        ),
    }

    summary = evaluate_evidence_diagnostics(questions, traces, threshold=0.85)
    assert summary.exact_count == 0
    assert summary.queries_with_evidence == 2
    assert summary.empty_context_queries == 1
    assert summary.macro_exact_rate == pytest.approx(0.0)
    assert summary.per_query[1].empty_contexts is True
    assert summary.per_query[1].missing_count == 1


def test_skips_cleanly_when_dataset_lacks_reference_contexts() -> None:
    questions = [
        EvalQuestion(query_id="q1", question="中文查询", reference_doc_ids=["p1"], reference_contexts=[]),
    ]
    traces = {
        "q1": RetrievalTrace(query_id="q1", mode="hybrid", top_k=5, retrieved_contexts=["中文段落"]),
    }

    summary = evaluate_evidence_diagnostics(questions, traces)
    assert summary.evidence_coverage == 0.0
    assert summary.queries_with_evidence == 0
    assert summary.total_evidence_sentences == 0
    assert summary.per_query == []


def test_paper_protocol_single_chunk_stripped_matching() -> None:
    questions = [
        EvalQuestion(
            query_id="q1",
            question="Two-hop question",
            reference_doc_ids=["d1", "d2"],
            reference_contexts=["Fact Alpha.", "Fact Beta."],
        ),
        EvalQuestion(
            query_id="q2",
            question="Late hit question",
            reference_doc_ids=["d3"],
            reference_contexts=["Fact Gamma."],
        ),
    ]
    traces = {
        "q1": RetrievalTrace(
            query_id="q1",
            mode="hybrid",
            top_k=10,
            hits=[
                RetrievalHit(chunk_id="c1", text="unrelated"),
                # Rank 2 hits Fact Alpha (ignoring newline/space)
                RetrievalHit(chunk_id="c2", text="prefix Fact\nAlpha. suffix"),
                # Rank 3 repeats Fact Alpha (already matched -> does not add AP)
                RetrievalHit(chunk_id="c3", text="Fact Alpha."),
                # Rank 4 hits Fact Beta -> relevant_ranks=2, AP += 2/4
                RetrievalHit(chunk_id="c4", text="Fact Beta."),
            ],
        ),
        "q2": RetrievalTrace(
            query_id="q2",
            mode="hybrid",
            top_k=10,
            hits=[
                RetrievalHit(chunk_id="c1", text="noise"),
                RetrievalHit(chunk_id="c2", text="noise"),
                RetrievalHit(chunk_id="c3", text="noise"),
                RetrievalHit(chunk_id="c4", text="noise"),
                # Rank 5 hits Fact Gamma -> misses Hits@4, hits Hits@10, MRR=1/5, AP=1/5
                RetrievalHit(chunk_id="c5", text="FactGamma."),
            ],
        ),
    }

    pp = evaluate_paper_protocol(questions, traces)
    assert pp.num_queries == 2
    assert pp.hits_at_4 == pytest.approx(0.5)
    assert pp.hits_at_10 == pytest.approx(1.0)
    assert pp.mrr_at_10 == pytest.approx((0.5 + 0.2) / 2.0)
    # q1 AP@10 = (1/2 + 2/4) / 2 = 0.5; q2 AP@10 = (1/5) / 1 = 0.2
    assert pp.map_at_10 == pytest.approx((0.5 + 0.2) / 2.0)
