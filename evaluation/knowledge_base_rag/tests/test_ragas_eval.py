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

"""Offline unit and Ragas 0.4.x contract tests for Phase 2 Ragas scoring (``ragas_eval.py``)."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from powercontext_eval_knowledge_base_rag.config import EmbeddingClientConfig, EvalConfig, LLMClientConfig
from powercontext_eval_knowledge_base_rag.models import (
    EvalQuestion,
    GenerationTrace,
    IngestFailure,
    RetrievalHit,
    RetrievalTrace,
    RunManifest,
    load_ragas_traces_jsonl,
    write_generation_traces_jsonl,
    write_manifest_json,
    write_questions_jsonl,
    write_traces_jsonl,
)
from powercontext_eval_knowledge_base_rag.ragas_eval import (
    RAGAS_METRIC_LABELS,
    aggregate_ragas_samples,
    build_ragas_scorers,
    run_ragas_evaluation,
    score_ragas_traces,
)


@dataclass
class _FakeMetricResult:
    value: float
    reason: str | None = None


class _RecordingScorer:
    """Fake Ragas 0.4.x ``collections`` metric recording kwargs passed to ``.ascore``."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[dict[str, Any]] = []

    async def ascore(self, **kwargs: Any) -> _FakeMetricResult:
        self.calls.append(dict(kwargs))
        res = self._fn(**kwargs)
        if isinstance(res, _FakeMetricResult):
            return res
        return _FakeMetricResult(value=float(res), reason="ok")


def _sample_fixture() -> tuple[list[EvalQuestion], list[RetrievalTrace], list[GenerationTrace], list[IngestFailure]]:
    questions = [
        EvalQuestion(
            query_id="q1",
            question="Which company acquired Beta Labs?",
            reference_doc_ids=["d1"],
            reference_contexts=["Acme acquired Beta Labs in 2024."],
            reference_answer="Acme",
            question_type="inference_query",
        ),
        EvalQuestion(
            query_id="q2_empty",
            question="Query with failed gold doc and empty hits",
            reference_doc_ids=["d_fail"],
            reference_contexts=["Missing evidence sentence."],
            reference_answer="Yes",
            question_type="comparison_query",
        ),
        EvalQuestion(
            query_id="q_null_noisy",
            question="Unanswerable question with noisy hits",
            reference_doc_ids=[],
            reference_answer="Insufficient information.",
            has_answer=False,
            question_type="null_query",
        ),
        EvalQuestion(
            query_id="q_null_empty",
            question="Unanswerable question with empty hits",
            reference_doc_ids=[],
            reference_answer="Insufficient information.",
            has_answer=False,
            question_type="null_query",
        ),
    ]
    traces = [
        RetrievalTrace(
            query_id="q1",
            mode="hybrid",
            top_k=10,
            hits=[
                RetrievalHit(doc_id="d1", score=0.95, text="Acme acquired Beta Labs in 2024."),
                RetrievalHit(doc_id="d9", score=0.30, text="Distractor."),
            ],
            retrieved_context_ids=["d1", "d9"],
            retrieved_contexts=["Acme acquired Beta Labs in 2024.", "Distractor."],
        ),
        RetrievalTrace(
            query_id="q2_empty",
            mode="hybrid",
            top_k=10,
            hits=[],
            retrieved_context_ids=[],
            retrieved_contexts=[],
            gold_docs_ingested=False,
        ),
        RetrievalTrace(
            query_id="q_null_noisy",
            mode="hybrid",
            top_k=10,
            hits=[RetrievalHit(doc_id="d9", score=0.25, text="Unrelated noise.")],
            retrieved_context_ids=["d9"],
            retrieved_contexts=["Unrelated noise."],
        ),
        RetrievalTrace(
            query_id="q_null_empty",
            mode="hybrid",
            top_k=10,
            hits=[],
            retrieved_context_ids=[],
            retrieved_contexts=[],
        ),
    ]
    gen_traces = [
        GenerationTrace(
            query_id="q1",
            mode="hybrid",
            top_k=5,
            source_top_k=10,
            response="Context 1 states Acme acquired Beta Labs in 2024. Answer: Acme.",
            prompt_version="kb-rag-gen-v1",
            model="gpt-4o-mini",
        ),
        GenerationTrace(
            query_id="q2_empty",
            mode="hybrid",
            top_k=5,
            source_top_k=10,
            response="Insufficient information.",
            prompt_version="kb-rag-gen-v1",
            model="gpt-4o-mini",
            empty_context_short_circuit=True,
        ),
        GenerationTrace(
            query_id="q_null_noisy",
            mode="hybrid",
            top_k=5,
            source_top_k=10,
            response="The contexts do not provide this information. Insufficient information.",
            prompt_version="kb-rag-gen-v1",
            model="gpt-4o-mini",
        ),
        GenerationTrace(
            query_id="q_null_empty",
            mode="hybrid",
            top_k=5,
            source_top_k=10,
            response="Insufficient information.",
            prompt_version="kb-rag-gen-v1",
            model="gpt-4o-mini",
            empty_context_short_circuit=True,
        ),
    ]
    failures = [IngestFailure(doc_id="d_fail", relative_path="fail.md", error="422 parse error")]
    return questions, traces, gen_traces, failures


def test_ragas_all_metrics_routing_zero_nan_and_unanswerable_isolation() -> None:
    questions, traces, gen_traces, failures = _sample_fixture()

    scorers = {
        "answer_accuracy": _RecordingScorer(
            lambda **kw: 1.0 if ("Acme" in kw["response"] or "Insufficient" in kw["response"]) else 0.0
        ),
        "faithfulness": _RecordingScorer(lambda **kw: 0.9),
        "answer_relevancy": _RecordingScorer(lambda **kw: 0.85),
        "noise_sensitivity": _RecordingScorer(lambda **kw: 0.1),
        "context_relevance": _RecordingScorer(lambda **kw: 0.75),
        "context_precision": _RecordingScorer(lambda **kw: 0.8),
        "context_recall": _RecordingScorer(lambda **kw: 1.0),
    }

    samples, evals, runtime = score_ragas_traces(
        questions,
        traces,
        generation_traces=gen_traces,
        metric_names=list(scorers.keys()),
        cutoffs=[5],
        ingest_failures=failures,
        context_recall_reference_source="reference_contexts",
        scorers=scorers,
    )

    assert len(evals) == 1
    assert runtime.metrics == [RAGAS_METRIC_LABELS[m] for m in scorers]
    res = evals[0]
    assert res.mode == "hybrid"
    assert res.top_k == 5
    assert res.source_top_k == 10
    assert res.num_queries == 2
    assert res.empty_context_queries == 1

    # q1 scores 1.0 / 0.9 / ...; q2_empty short-circuits to 0.0 without calling judge.
    assert res.metrics["AnswerAccuracy"] == pytest.approx(0.5)
    assert res.metrics["Faithfulness"] == pytest.approx(0.45)
    assert res.metrics["ContextRelevance"] == pytest.approx(0.375)
    assert res.metrics["ContextRecall"] == pytest.approx(0.5)

    # Excluding ingest failures drops q2_empty, leaving q1's full score.
    assert res.ingest_failure_impact.query_ids == ["q2_empty"]
    assert res.ingest_failure_impact.metrics_excluding_ingest_failures is not None
    assert res.ingest_failure_impact.metrics_excluding_ingest_failures["AnswerAccuracy"] == pytest.approx(1.0)
    assert res.ingest_failure_impact.metrics_excluding_ingest_failures["Faithfulness"] == pytest.approx(0.9)

    # Unanswerable slice is isolated and tracks refusal accuracy (q_null_noisy via judge + q_null_empty short-circuit).
    assert res.unanswerable_slice.total_queries == 2
    assert res.unanswerable_slice.scored_queries == 2
    assert res.unanswerable_slice.refusal_accuracy == pytest.approx(1.0)

    # Verify exact kwargs routed to each Ragas 0.4.x collections metric.
    assert len(scorers["answer_accuracy"].calls) == 2  # q1 + q_null_noisy (q2_empty & q_null_empty short-circuited)
    assert set(scorers["faithfulness"].calls[0].keys()) == {"user_input", "response", "retrieved_contexts"}
    assert set(scorers["answer_relevancy"].calls[0].keys()) == {"user_input", "response"}
    assert set(scorers["noise_sensitivity"].calls[0].keys()) == {
        "user_input",
        "response",
        "reference",
        "retrieved_contexts",
    }
    assert set(scorers["context_relevance"].calls[0].keys()) == {"user_input", "retrieved_contexts"}
    assert set(scorers["context_precision"].calls[0].keys()) == {"user_input", "reference", "retrieved_contexts"}
    assert set(scorers["context_recall"].calls[0].keys()) == {"user_input", "retrieved_contexts", "reference"}
    assert scorers["context_recall"].calls[0]["reference"] == "Acme acquired Beta Labs in 2024."

    # Pure offline re-aggregation reproduces identical scores without calling any scorer.
    reaggregated = aggregate_ragas_samples(questions, traces, samples, ingest_failures=failures, cutoffs=[5])
    assert reaggregated[0].metrics == res.metrics
    assert reaggregated[0].unanswerable_slice == res.unanswerable_slice


def test_ragas_retrieval_only_runs_without_generation_and_handles_repeats_and_nan() -> None:
    questions = [
        EvalQuestion(
            query_id="q1",
            question="Who acquired Beta Labs?",
            reference_doc_ids=["d1"],
            reference_contexts=["Acme acquired Beta Labs in 2024."],
            question_type="inference_query",
        ),
        EvalQuestion(
            query_id="q2",
            question="Question that triggers NaN judge error",
            reference_doc_ids=["d2"],
            reference_contexts=["Some fact."],
            question_type="inference_query",
        ),
    ]
    traces = [
        RetrievalTrace(
            query_id="q1",
            mode="vector",
            top_k=5,
            retrieved_context_ids=["d1"],
            retrieved_contexts=["Acme acquired Beta Labs in 2024."],
        ),
        RetrievalTrace(
            query_id="q2",
            mode="vector",
            top_k=5,
            retrieved_context_ids=["d2"],
            retrieved_contexts=["Some fact."],
        ),
    ]

    # Generation-required metric without generation_traces must fail fast.
    with pytest.raises(ValueError, match="require generated responses"):
        score_ragas_traces(
            questions,
            traces,
            metric_names=["answer_accuracy"],
            scorers={"answer_accuracy": _RecordingScorer(lambda **kw: 1.0)},
        )

    counter = {"q1": 0}

    def flaky_rel(**kw: Any) -> float:
        if "NaN" in kw["user_input"]:
            return float("nan")
        counter["q1"] += 1
        return 0.6 if counter["q1"] == 1 else 0.8

    _, evals, _ = score_ragas_traces(
        questions,
        traces,
        metric_names=["context_relevance"],
        repeats=2,
        scorers={"context_relevance": _RecordingScorer(flaky_rel)},
    )
    res = evals[0]
    assert res.repeats == 2
    assert res.metrics["ContextRelevance"] == pytest.approx(0.7)
    assert res.metric_stats["ContextRelevance"].std == pytest.approx(0.1)
    assert res.metric_stats["ContextRelevance"].num_scored == 1
    assert res.metric_stats["ContextRelevance"].num_failed == 2
    assert len(res.failed_samples) == 2
    assert all("Non-finite" in f.error for f in res.failed_samples)


def test_run_ragas_evaluation_resume_retries_errors_and_rejects_mismatch(tmp_path: Path) -> None:
    questions, traces, gen_traces, _failures = _sample_fixture()
    write_questions_jsonl(questions, tmp_path / "questions.jsonl")
    write_traces_jsonl(traces, tmp_path / "retrieval_trace.jsonl")
    write_generation_traces_jsonl(gen_traces, tmp_path / "generation_trace.jsonl")
    write_manifest_json(RunManifest(dataset_name="MultiHop-RAG", total_documents=2), tmp_path / "manifest.json")

    cfg = EvalConfig.model_validate(
        {
            "dataset": {"adapter": "multihop_rag"},
            "server": {"base_url": "http://127.0.0.1:8123"},
            "ragas": {
                "enabled": True,
                "metrics": ["answer_accuracy"],
                "cutoffs": [5],
                "llm": {"model": "gpt-4o-mini", "api_key_env": "TEST_RAGAS_KEY"},
            },
        }
    )

    state = {"calls": 0}

    def flaky_acc(**kw: Any) -> float:
        state["calls"] += 1
        if "Unanswerable" in kw["user_input"] and state["calls"] <= 2:
            raise RuntimeError("judge timeout")
        return 1.0

    _, first_evals, _, _ = run_ragas_evaluation(
        cfg,
        tmp_path,
        scorers={"answer_accuracy": _RecordingScorer(flaky_acc)},
    )
    assert first_evals[0].unanswerable_slice.failed_queries == 1
    assert (tmp_path / "ragas_trace.jsonl").is_file()

    # Resume skips completed q1 & short-circuited queries and retries failed q_null_noisy.
    retry_scorer = _RecordingScorer(lambda **kw: 1.0)
    _, second_evals, _, _ = run_ragas_evaluation(
        cfg,
        tmp_path,
        resume=True,
        scorers={"answer_accuracy": retry_scorer},
    )
    assert len(retry_scorer.calls) == 1
    assert "Unanswerable" in retry_scorer.calls[0]["user_input"]
    assert second_evals[0].unanswerable_slice.refusal_accuracy == pytest.approx(1.0)
    assert len(load_ragas_traces_jsonl(tmp_path / "ragas_trace.jsonl")) >= 4

    # Mismatched evaluator model rejects --resume.
    other_cfg = EvalConfig.model_validate(
        {
            "dataset": {"adapter": "multihop_rag"},
            "server": {"base_url": "http://127.0.0.1:8123"},
            "ragas": {
                "enabled": True,
                "metrics": ["answer_accuracy"],
                "cutoffs": [5],
                "llm": {"model": "gpt-4.1-mini", "api_key_env": "TEST_RAGAS_KEY"},
            },
        }
    )
    with pytest.raises(ValueError, match="Cannot --resume Ragas scoring"):
        run_ragas_evaluation(other_cfg, tmp_path, resume=True, scorers={"answer_accuracy": retry_scorer})


def test_ragas_04_collections_factory_contract() -> None:
    """Verify real Ragas 0.4.x collections instantiation & ascore parameter contract without network calls."""
    pytest.importorskip("ragas")
    openai_mod = pytest.importorskip("openai")

    dummy_client = openai_mod.AsyncOpenAI(api_key="test-key", base_url="http://127.0.0.1:9999/v1")
    llm_cfg = LLMClientConfig(model="gpt-4o-mini", temperature=0.0, max_tokens=256)
    emb_cfg = EmbeddingClientConfig(model="text-embedding-3-small")

    all_metrics = [
        "answer_accuracy",
        "faithfulness",
        "answer_relevancy",
        "noise_sensitivity",
        "context_relevance",
        "context_precision",
        "context_recall",
    ]
    scorers, owned = build_ragas_scorers(
        all_metrics,  # type: ignore[arg-type]
        llm_config=llm_cfg,
        embedding_config=emb_cfg,
        llm_client=dummy_client,
        embedding_client=dummy_client,
    )
    assert owned == []
    assert set(scorers.keys()) == set(all_metrics)

    expected_params = {
        "answer_accuracy": {"user_input", "response", "reference"},
        "faithfulness": {"user_input", "response", "retrieved_contexts"},
        "answer_relevancy": {"user_input", "response"},
        "noise_sensitivity": {"user_input", "response", "reference", "retrieved_contexts"},
        "context_relevance": {"user_input", "retrieved_contexts"},
        "context_precision": {"user_input", "reference", "retrieved_contexts"},
        "context_recall": {"user_input", "retrieved_contexts", "reference"},
    }
    for name, expected in expected_params.items():
        sig = inspect.signature(scorers[name].ascore)  # type: ignore[index]
        assert expected.issubset(set(sig.parameters.keys())), f"{name}.ascore missing params: {sig}"
