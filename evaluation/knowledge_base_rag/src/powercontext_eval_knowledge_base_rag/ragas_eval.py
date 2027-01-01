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

"""Phase 2 Ragas 0.4.x ``ragas.metrics.collections`` evaluation engine (RFC 3449 §5.3–5.5)."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from powercontext_eval_knowledge_base_rag.config import (
    DEFAULT_RAGAS_METRICS,
    DEFAULT_UNANSWERABLE_RESPONSE,
    EMBEDDING_REQUIRED_RAGAS_METRICS,
    GENERATION_REQUIRED_RAGAS_METRICS,
    ContextRecallReferenceSource,
    EmbeddingClientConfig,
    EvalConfig,
    LLMClientConfig,
    RagasMetricName,
)
from powercontext_eval_knowledge_base_rag.generator import create_async_openai_client, resolve_endpoint_base_url
from powercontext_eval_knowledge_base_rag.ir_eval import _MODE_SORT_ORDER, _slice_trace_to_cutoff, plan_trace_cutoffs
from powercontext_eval_knowledge_base_rag.models import (
    EvalQuestion,
    GenerationTrace,
    IngestFailure,
    RagasSampleTrace,
    RagasSliceName,
    RetrievalMode,
    RetrievalTrace,
    RunManifest,
    load_generation_traces_jsonl,
    load_ingest_failures_json,
    load_manifest_json,
    load_questions_jsonl,
    load_traces_jsonl,
    recover_ragas_traces_jsonl,
    write_manifest_json,
)

RAGAS_METRIC_LABELS: dict[RagasMetricName, str] = {
    "answer_accuracy": "AnswerAccuracy",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "AnswerRelevancy",
    "noise_sensitivity": "NoiseSensitivity",
    "context_relevance": "ContextRelevance",
    "context_precision": "ContextPrecisionWithReference",
    "context_recall": "ContextRecall",
}

_LABEL_TO_METRIC_NAME: dict[str, RagasMetricName] = {label: name for name, label in RAGAS_METRIC_LABELS.items()}


class RagasMetricStats(BaseModel):
    """Aggregate statistics for one Ragas metric within a ``(mode, top_k)`` config."""

    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float | None = None
    min: float
    max: float
    num_scored: int
    num_failed: int = 0
    num_skipped: int = 0
    num_empty_context: int = 0


class RagasQuestionTypeSlice(BaseModel):
    """Aggregated Ragas scores for a single ``question_type`` slice."""

    model_config = ConfigDict(extra="forbid")

    num_queries: int
    metrics: dict[str, float]


class RagasIngestFailureImpact(BaseModel):
    """Impact of failed document ingestion on Phase 2 Ragas evaluation."""

    model_config = ConfigDict(extra="forbid")

    count: int = 0
    query_ids: list[str] = Field(default_factory=list)
    metrics_excluding_ingest_failures: dict[str, float] | None = None


class UnanswerableRagasSlice(BaseModel):
    """Isolated refusal-accuracy evaluation for ``has_answer == False`` queries."""

    model_config = ConfigDict(extra="forbid")

    total_queries: int = 0
    scored_queries: int = 0
    failed_queries: int = 0
    skipped_queries: int = 0
    refusal_accuracy: float | None = None
    refusal_accuracy_std: float | None = None


class RagasFailedSample(BaseModel):
    """Explicit failure record when a Ragas judge call errors or returns a non-finite value."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    metric: str
    repeat_index: int = 0
    slice_name: RagasSliceName = "answerable"
    error: str


class PerQueryRagasResult(BaseModel):
    """Per-query aggregated Ragas metrics across repeats."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    question_type: str | None = None
    slice_name: RagasSliceName = "answerable"
    metrics: dict[str, float] = Field(default_factory=dict)
    metric_stds: dict[str, float] = Field(default_factory=dict)
    reasons: dict[str, str] = Field(default_factory=dict)
    empty_context: bool = False
    gold_docs_ingested: bool = True
    failed_metrics: list[str] = Field(default_factory=list)


class RagasConfigEvaluation(BaseModel):
    """Ragas evaluation output for one ``(mode, top_k)`` retrieval configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode
    top_k: int
    source_top_k: int | None = None
    num_queries: int
    repeats: int = 1
    metrics: dict[str, float] = Field(default_factory=dict)
    metric_stats: dict[str, RagasMetricStats] = Field(default_factory=dict)
    metrics_by_question_type: dict[str, RagasQuestionTypeSlice] = Field(default_factory=dict)
    ingest_failure_impact: RagasIngestFailureImpact = Field(default_factory=RagasIngestFailureImpact)
    unanswerable_slice: UnanswerableRagasSlice = Field(default_factory=UnanswerableRagasSlice)
    empty_context_queries: int = 0
    failed_samples: list[RagasFailedSample] = Field(default_factory=list)
    per_query: list[PerQueryRagasResult] = Field(default_factory=list)


class RagasRuntimeInfo(BaseModel):
    """Runtime provenance for Ragas 0.4.x evaluator and configuration."""

    model_config = ConfigDict(extra="forbid")

    ragas_version: str
    metrics: list[str] = Field(default_factory=list)
    evaluator_provider: str | None = None
    evaluator_model: str | None = None
    evaluator_temperature: float | None = None
    embedding_model: str | None = None
    repeats: int = 1
    context_recall_reference_source: str | None = None


def _require_ragas() -> tuple[Any, Any]:
    try:
        import ragas
        import ragas.metrics.collections as collections_mod
    except ImportError as exc:
        raise RuntimeError(
            "ragas>=0.4,<0.5 is required for Phase 2 Ragas evaluation. Install the extra with: "
            "uv sync --project evaluation --extra knowledge-base-rag-llm"
        ) from exc
    return ragas, collections_mod


def get_ragas_runtime_info(
    metric_names: Sequence[RagasMetricName] = (),
    *,
    llm_config: LLMClientConfig | None = None,
    embedding_config: EmbeddingClientConfig | None = None,
    repeats: int = 1,
    context_recall_reference_source: ContextRecallReferenceSource | None = None,
    allow_missing_package: bool = False,
) -> RagasRuntimeInfo:
    """Return installed Ragas version and evaluator metadata for manifest recording."""
    version: str | None = None
    try:
        import ragas

        version = getattr(ragas, "__version__", None) or importlib.metadata.version("ragas")
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        if not allow_missing_package:
            raise RuntimeError(
                "ragas>=0.4,<0.5 is required for Phase 2 Ragas evaluation. Install the extra with: "
                "uv sync --project evaluation --extra knowledge-base-rag-llm"
            ) from exc
        version = "unavailable"

    labels = [RAGAS_METRIC_LABELS[name] for name in metric_names]
    return RagasRuntimeInfo(
        ragas_version=str(version),
        metrics=labels,
        evaluator_provider=llm_config.provider if llm_config is not None else None,
        evaluator_model=llm_config.model if llm_config is not None else None,
        evaluator_temperature=llm_config.temperature if llm_config is not None else None,
        embedding_model=embedding_config.model if embedding_config is not None else None,
        repeats=repeats,
        context_recall_reference_source=context_recall_reference_source,
    )


def build_ragas_scorers(
    metric_names: Sequence[RagasMetricName],
    *,
    llm_config: LLMClientConfig,
    embedding_config: EmbeddingClientConfig | None = None,
    llm_client: Any | None = None,
    embedding_client: Any | None = None,
) -> tuple[dict[RagasMetricName, Any], list[Any]]:
    """Instantiate Ragas 0.4.x ``ragas.metrics.collections`` scorers via ``llm_factory``."""
    _, collections_mod = _require_ragas()
    from ragas.llms import llm_factory

    owned_clients: list[Any] = []
    active_llm_client = llm_client
    if active_llm_client is None:
        active_llm_client = create_async_openai_client(llm_config)
        owned_clients.append(active_llm_client)

    llm_kwargs: dict[str, Any] = {"temperature": llm_config.temperature}
    if llm_config.max_tokens is not None:
        llm_kwargs["max_tokens"] = llm_config.max_tokens
    if llm_config.extra_body:
        llm_kwargs["extra_body"] = dict(llm_config.extra_body)
    ragas_llm = llm_factory(
        llm_config.model,
        provider="openai",
        client=active_llm_client,
        **llm_kwargs,
    )

    ragas_embeddings: Any | None = None
    needs_embeddings = any(name in EMBEDDING_REQUIRED_RAGAS_METRICS for name in metric_names)
    if needs_embeddings:
        if embedding_config is None:
            raise ValueError("ragas.embeddings must be configured when 'answer_relevancy' is enabled.")
        from ragas.embeddings.base import embedding_factory

        active_emb_client = embedding_client
        if active_emb_client is None:
            active_emb_client = create_async_openai_client(embedding_config)
            owned_clients.append(active_emb_client)
        ragas_embeddings = embedding_factory(
            "openai",
            model=embedding_config.model,
            client=active_emb_client,
        )

    scorers: dict[RagasMetricName, Any] = {}
    for name in metric_names:
        if name == "answer_accuracy":
            scorers[name] = collections_mod.AnswerAccuracy(llm=ragas_llm)
        elif name == "faithfulness":
            scorers[name] = collections_mod.Faithfulness(llm=ragas_llm)
        elif name == "answer_relevancy":
            assert ragas_embeddings is not None
            scorers[name] = collections_mod.AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings)
        elif name == "noise_sensitivity":
            scorers[name] = collections_mod.NoiseSensitivity(llm=ragas_llm)
        elif name == "context_relevance":
            scorers[name] = collections_mod.ContextRelevance(llm=ragas_llm)
        elif name == "context_precision":
            scorers[name] = collections_mod.ContextPrecisionWithReference(llm=ragas_llm)
        elif name == "context_recall":
            scorers[name] = collections_mod.ContextRecall(llm=ragas_llm)
        else:
            raise ValueError(f"Unsupported Ragas metric name: {name!r}")

    return scorers, owned_clients


def _resolve_reference_for_metric(
    question: EvalQuestion,
    metric_name: RagasMetricName,
    *,
    slice_name: RagasSliceName,
    context_recall_reference_source: ContextRecallReferenceSource,
    unanswerable_reference_answer: str,
) -> str | None:
    if slice_name == "unanswerable":
        ref = (question.reference_answer or unanswerable_reference_answer).strip()
        return ref or None

    if metric_name == "context_recall":
        if context_recall_reference_source == "reference_contexts":
            joined = "\n".join(ctx.strip() for ctx in question.reference_contexts if ctx.strip())
            return joined or None
        ref = (question.reference_answer or "").strip()
        return ref or None

    if metric_name in {"answer_accuracy", "noise_sensitivity", "context_precision"}:
        ref = (question.reference_answer or "").strip()
        return ref or None

    return None


async def _invoke_metric_ascore(
    metric_name: RagasMetricName,
    scorer: Any,
    *,
    user_input: str,
    retrieved_contexts: list[str],
    response: str | None,
    reference: str | None,
) -> tuple[float, str | None]:
    if metric_name == "answer_accuracy":
        assert response is not None and reference is not None
        result = await scorer.ascore(user_input=user_input, response=response, reference=reference)
    elif metric_name == "faithfulness":
        assert response is not None
        result = await scorer.ascore(
            user_input=user_input,
            response=response,
            retrieved_contexts=retrieved_contexts,
        )
    elif metric_name == "answer_relevancy":
        assert response is not None
        result = await scorer.ascore(user_input=user_input, response=response)
    elif metric_name == "noise_sensitivity":
        assert response is not None and reference is not None
        result = await scorer.ascore(
            user_input=user_input,
            response=response,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )
    elif metric_name == "context_relevance":
        result = await scorer.ascore(user_input=user_input, retrieved_contexts=retrieved_contexts)
    elif metric_name == "context_precision":
        assert reference is not None
        result = await scorer.ascore(
            user_input=user_input,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )
    elif metric_name == "context_recall":
        assert reference is not None
        result = await scorer.ascore(
            user_input=user_input,
            retrieved_contexts=retrieved_contexts,
            reference=reference,
        )
    else:
        raise ValueError(f"Unsupported Ragas metric name: {metric_name!r}")

    raw_value = getattr(result, "value", result)
    value = float(raw_value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite Ragas metric value {raw_value!r} for metric={metric_name!r}")
    raw_reason = getattr(result, "reason", None)
    reason = str(raw_reason).strip() if raw_reason is not None and str(raw_reason).strip() else None
    return value, reason


def _index_generation_traces(
    generation_traces: Sequence[GenerationTrace],
) -> dict[tuple[RetrievalMode, int, str], GenerationTrace]:
    """Index generation traces by ``(mode, top_k, query_id)``, letting retries replace prior errors."""
    indexed: dict[tuple[RetrievalMode, int, str], GenerationTrace] = {}
    for item in generation_traces:
        key = (item.mode, item.top_k, item.query_id)
        prev = indexed.get(key)
        if prev is not None and prev.error is None and item.error is None:
            raise ValueError(
                f"Duplicate generation trace for query_id={item.query_id!r}, mode={item.mode!r}, top_k={item.top_k}"
            )
        indexed[key] = item
    return indexed


def _deduplicate_samples(samples: Sequence[RagasSampleTrace]) -> list[RagasSampleTrace]:
    """Deduplicate samples by composite key, allowing later resume retries to replace prior errors."""
    by_key: dict[tuple[RetrievalMode, int, int, str, str, RagasSliceName], RagasSampleTrace] = {}
    order: list[tuple[RetrievalMode, int, int, str, str, RagasSliceName]] = []
    for sample in samples:
        key = (sample.mode, sample.top_k, sample.repeat_index, sample.query_id, sample.metric, sample.slice_name)
        if key not in by_key:
            order.append(key)
        by_key[key] = sample
    return [by_key[key] for key in order]


def aggregate_ragas_samples(
    questions: Sequence[EvalQuestion],
    traces: Sequence[RetrievalTrace],
    samples: Sequence[RagasSampleTrace],
    *,
    ingest_failures: Sequence[IngestFailure] = (),
    cutoffs: Sequence[int] | None = None,
) -> list[RagasConfigEvaluation]:
    """Pure offline, zero-LLM aggregation of saved ``RagasSampleTrace`` records."""
    if not samples:
        return []

    question_by_id: dict[str, EvalQuestion] = {}
    for question in questions:
        if question.query_id in question_by_id:
            raise ValueError(f"Duplicate question query_id: {question.query_id!r}")
        question_by_id[question.query_id] = question

    failed_doc_ids = {failure.doc_id for failure in ingest_failures}

    grouped_traces: dict[tuple[RetrievalMode, int], dict[str, RetrievalTrace]] = {}
    for trace in traces:
        grouped_traces.setdefault((trace.mode, trace.top_k), {})[trace.query_id] = trace

    deduped = _deduplicate_samples(samples)
    samples_by_config: dict[tuple[RetrievalMode, int], list[RagasSampleTrace]] = {}
    for sample in deduped:
        if cutoffs is not None and sample.top_k not in cutoffs:
            continue
        samples_by_config.setdefault((sample.mode, sample.top_k), []).append(sample)

    sorted_keys = sorted(
        samples_by_config.keys(),
        key=lambda item: (_MODE_SORT_ORDER.get(item[0], 99), item[0], item[1]),
    )

    answerable_questions = [q for q in questions if q.has_answer]
    unanswerable_questions = [q for q in questions if not q.has_answer]
    evaluations: list[RagasConfigEvaluation] = []

    for mode, top_k in sorted_keys:
        cfg_samples = samples_by_config[(mode, top_k)]
        source_top_k_candidates = {s.source_top_k for s in cfg_samples if s.source_top_k is not None}
        source_top_k = next(iter(source_top_k_candidates)) if len(source_top_k_candidates) == 1 else None
        raw_traces_by_query = grouped_traces.get((mode, source_top_k or top_k), {})
        traces_by_query = (
            {qid: _slice_trace_to_cutoff(tr, top_k) for qid, tr in raw_traces_by_query.items()}
            if source_top_k is not None and source_top_k != top_k
            else raw_traces_by_query
        )

        repeats = max((s.repeat_index for s in cfg_samples), default=0) + 1
        answerable_samples = [s for s in cfg_samples if s.slice_name == "answerable"]
        unanswerable_samples = [s for s in cfg_samples if s.slice_name == "unanswerable"]

        metric_labels: list[str] = []
        for s in answerable_samples:
            if s.metric not in metric_labels:
                metric_labels.append(s.metric)

        # Compute gold_docs_ingested and empty_context per answerable question.
        gold_ingested_by_query: dict[str, bool] = {}
        empty_context_by_query: dict[str, bool] = {}
        ingest_failed_query_ids: list[str] = []
        for question in answerable_questions:
            trace = traces_by_query.get(question.query_id)
            contexts = trace.retrieved_contexts if trace is not None else []
            empty_context_by_query[question.query_id] = len(contexts) == 0

            trace_gold_ingested = trace.gold_docs_ingested if trace is not None else True
            has_failed_gold = any(doc_id in failed_doc_ids for doc_id in question.relevance_grades())
            gold_ingested = trace_gold_ingested and not has_failed_gold
            gold_ingested_by_query[question.query_id] = gold_ingested
            if not gold_ingested:
                ingest_failed_query_ids.append(question.query_id)

        # Organize answerable sample values: metric -> query_id -> list[float] across repeats,
        # and metric -> repeat_index -> list[float] across queries.
        values_by_metric_query: dict[str, dict[str, list[float]]] = {label: {} for label in metric_labels}
        values_by_metric_repeat: dict[str, dict[int, list[float]]] = {label: {} for label in metric_labels}
        reasons_by_query_metric: dict[str, dict[str, str]] = {}
        failed_metrics_by_query: dict[str, list[str]] = {}
        failed_samples: list[RagasFailedSample] = []

        failed_count_by_metric: dict[str, int] = dict.fromkeys(metric_labels, 0)
        skipped_count_by_metric: dict[str, int] = dict.fromkeys(metric_labels, 0)
        empty_count_by_metric: dict[str, set[str]] = {label: set() for label in metric_labels}

        for sample in answerable_samples:
            if sample.error is not None:
                failed_count_by_metric[sample.metric] = failed_count_by_metric.get(sample.metric, 0) + 1
                failed_metrics_by_query.setdefault(sample.query_id, [])
                if sample.metric not in failed_metrics_by_query[sample.query_id]:
                    failed_metrics_by_query[sample.query_id].append(sample.metric)
                failed_samples.append(
                    RagasFailedSample(
                        query_id=sample.query_id,
                        metric=sample.metric,
                        repeat_index=sample.repeat_index,
                        slice_name=sample.slice_name,
                        error=sample.error,
                    )
                )
                continue
            if sample.skipped_reason is not None or sample.value is None:
                skipped_count_by_metric[sample.metric] = skipped_count_by_metric.get(sample.metric, 0) + 1
                continue
            if not math.isfinite(sample.value):
                failed_count_by_metric[sample.metric] = failed_count_by_metric.get(sample.metric, 0) + 1
                failed_samples.append(
                    RagasFailedSample(
                        query_id=sample.query_id,
                        metric=sample.metric,
                        repeat_index=sample.repeat_index,
                        slice_name=sample.slice_name,
                        error=f"Non-finite value recorded: {sample.value!r}",
                    )
                )
                continue

            values_by_metric_query.setdefault(sample.metric, {}).setdefault(sample.query_id, []).append(sample.value)
            values_by_metric_repeat.setdefault(sample.metric, {}).setdefault(sample.repeat_index, []).append(
                sample.value
            )
            if sample.metadata.get("empty_context") or empty_context_by_query.get(sample.query_id, False):
                empty_count_by_metric.setdefault(sample.metric, set()).add(sample.query_id)
            if (
                sample.reason
                and sample.query_id not in reasons_by_query_metric
                or sample.reason
                and sample.metric not in reasons_by_query_metric.get(sample.query_id, {})
            ):
                reasons_by_query_metric.setdefault(sample.query_id, {})[sample.metric] = sample.reason

        headline_metrics: dict[str, float] = {}
        metric_stats: dict[str, RagasMetricStats] = {}
        per_query_metric_means: dict[str, dict[str, float]] = {}
        per_query_metric_stds: dict[str, dict[str, float]] = {}

        for label in metric_labels:
            query_map = values_by_metric_query.get(label, {})
            query_means: list[float] = []
            for qid, vals in query_map.items():
                q_mean = sum(vals) / len(vals)
                per_query_metric_means.setdefault(qid, {})[label] = q_mean
                if len(vals) >= 2:
                    per_query_metric_stds.setdefault(qid, {})[label] = statistics.pstdev(vals)
                query_means.append(q_mean)

            if query_means:
                overall_mean = sum(query_means) / len(query_means)
                repeat_means = [
                    sum(vals) / len(vals) for _, vals in sorted(values_by_metric_repeat.get(label, {}).items()) if vals
                ]
                repeat_std = statistics.pstdev(repeat_means) if repeats > 1 and len(repeat_means) >= 2 else None
                headline_metrics[label] = overall_mean
                metric_stats[label] = RagasMetricStats(
                    mean=overall_mean,
                    std=repeat_std,
                    min=min(query_means),
                    max=max(query_means),
                    num_scored=len(query_means),
                    num_failed=failed_count_by_metric.get(label, 0),
                    num_skipped=skipped_count_by_metric.get(label, 0),
                    num_empty_context=len(empty_count_by_metric.get(label, set())),
                )

        # Diagnostic metrics excluding queries with failed gold-document ingestion.
        metrics_excluding_failures: dict[str, float] | None = None
        if ingest_failed_query_ids and metric_labels:
            failed_set = set(ingest_failed_query_ids)
            excluded_metrics: dict[str, float] = {}
            for label in metric_labels:
                healthy_vals = [
                    per_query_metric_means[qid][label]
                    for qid in values_by_metric_query.get(label, {})
                    if qid not in failed_set and label in per_query_metric_means.get(qid, {})
                ]
                if healthy_vals:
                    excluded_metrics[label] = sum(healthy_vals) / len(healthy_vals)
            metrics_excluding_failures = excluded_metrics or None

        # Per-question_type breakdown (answerable queries).
        type_buckets: dict[str, list[str]] = {}
        for question in answerable_questions:
            if question.question_type and question.query_id in per_query_metric_means:
                type_buckets.setdefault(question.question_type, []).append(question.query_id)
        metrics_by_question_type: dict[str, RagasQuestionTypeSlice] = {}
        for qtype in sorted(type_buckets):
            qids = type_buckets[qtype]
            slice_metrics: dict[str, float] = {}
            for label in metric_labels:
                vals = [per_query_metric_means[qid][label] for qid in qids if label in per_query_metric_means[qid]]
                if vals:
                    slice_metrics[label] = sum(vals) / len(vals)
            metrics_by_question_type[qtype] = RagasQuestionTypeSlice(num_queries=len(qids), metrics=slice_metrics)

        # Unanswerable slice refusal accuracy.
        unans_values_by_query: dict[str, list[float]] = {}
        unans_values_by_repeat: dict[int, list[float]] = {}
        unans_failed = 0
        unans_skipped = 0
        unans_reasons: dict[str, dict[str, str]] = {}
        unans_failed_metrics: dict[str, list[str]] = {}
        for sample in unanswerable_samples:
            if sample.error is not None:
                unans_failed += 1
                unans_failed_metrics.setdefault(sample.query_id, [])
                if sample.metric not in unans_failed_metrics[sample.query_id]:
                    unans_failed_metrics[sample.query_id].append(sample.metric)
                failed_samples.append(
                    RagasFailedSample(
                        query_id=sample.query_id,
                        metric=sample.metric,
                        repeat_index=sample.repeat_index,
                        slice_name=sample.slice_name,
                        error=sample.error,
                    )
                )
                continue
            if sample.skipped_reason is not None or sample.value is None:
                unans_skipped += 1
                continue
            if not math.isfinite(sample.value):
                unans_failed += 1
                failed_samples.append(
                    RagasFailedSample(
                        query_id=sample.query_id,
                        metric=sample.metric,
                        repeat_index=sample.repeat_index,
                        slice_name=sample.slice_name,
                        error=f"Non-finite value recorded: {sample.value!r}",
                    )
                )
                continue
            unans_values_by_query.setdefault(sample.query_id, []).append(sample.value)
            unans_values_by_repeat.setdefault(sample.repeat_index, []).append(sample.value)
            if sample.reason and sample.metric not in unans_reasons.get(sample.query_id, {}):
                unans_reasons.setdefault(sample.query_id, {})[sample.metric] = sample.reason

        unans_query_means = [sum(vals) / len(vals) for vals in unans_values_by_query.values() if vals]
        refusal_acc = (sum(unans_query_means) / len(unans_query_means)) if unans_query_means else None
        unans_repeat_means = [sum(vals) / len(vals) for _, vals in sorted(unans_values_by_repeat.items()) if vals]
        refusal_std = statistics.pstdev(unans_repeat_means) if repeats > 1 and len(unans_repeat_means) >= 2 else None
        unanswerable_slice = UnanswerableRagasSlice(
            total_queries=len(unanswerable_questions),
            scored_queries=len(unans_query_means),
            failed_queries=unans_failed,
            skipped_queries=unans_skipped,
            refusal_accuracy=refusal_acc,
            refusal_accuracy_std=refusal_std,
        )

        # Build per-query records (answerable first, then unanswerable if scored/failed).
        per_query: list[PerQueryRagasResult] = []
        for question in answerable_questions:
            qid = question.query_id
            if qid not in per_query_metric_means and qid not in failed_metrics_by_query:
                continue
            per_query.append(
                PerQueryRagasResult(
                    query_id=qid,
                    question_type=question.question_type,
                    slice_name="answerable",
                    metrics=per_query_metric_means.get(qid, {}),
                    metric_stds=per_query_metric_stds.get(qid, {}),
                    reasons=reasons_by_query_metric.get(qid, {}),
                    empty_context=empty_context_by_query.get(qid, False),
                    gold_docs_ingested=gold_ingested_by_query.get(qid, True),
                    failed_metrics=failed_metrics_by_query.get(qid, []),
                )
            )
        for question in unanswerable_questions:
            qid = question.query_id
            vals = unans_values_by_query.get(qid)
            if not vals and qid not in unans_failed_metrics:
                continue
            q_metrics = {"RefusalAccuracy": sum(vals) / len(vals)} if vals else {}
            q_stds = {"RefusalAccuracy": statistics.pstdev(vals)} if vals and len(vals) >= 2 else {}
            trace = traces_by_query.get(qid)
            per_query.append(
                PerQueryRagasResult(
                    query_id=qid,
                    question_type=question.question_type,
                    slice_name="unanswerable",
                    metrics=q_metrics,
                    metric_stds=q_stds,
                    reasons=unans_reasons.get(qid, {}),
                    empty_context=len(trace.retrieved_contexts) == 0 if trace is not None else True,
                    gold_docs_ingested=True,
                    failed_metrics=unans_failed_metrics.get(qid, []),
                )
            )

        evaluations.append(
            RagasConfigEvaluation(
                mode=mode,
                top_k=top_k,
                source_top_k=source_top_k,
                num_queries=len(answerable_questions),
                repeats=repeats,
                metrics=headline_metrics,
                metric_stats=metric_stats,
                metrics_by_question_type=metrics_by_question_type,
                ingest_failure_impact=RagasIngestFailureImpact(
                    count=len(ingest_failed_query_ids),
                    query_ids=ingest_failed_query_ids,
                    metrics_excluding_ingest_failures=metrics_excluding_failures,
                ),
                unanswerable_slice=unanswerable_slice,
                empty_context_queries=sum(1 for is_empty in empty_context_by_query.values() if is_empty),
                failed_samples=failed_samples,
                per_query=per_query,
            )
        )

    return evaluations


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_ragas_resume_identity(
    *,
    questions_sha256: str,
    retrieval_traces_sha256: str,
    generation_traces_sha256: str | None,
    metric_names: Sequence[RagasMetricName],
    llm_config: LLMClientConfig | None,
    embedding_config: EmbeddingClientConfig | None,
    resolved_base_url: str | None,
    repeats: int,
    context_recall_reference_source: ContextRecallReferenceSource,
    include_unanswerable_refusal: bool,
    unanswerable_reference_answer: str,
    eval_plan: Sequence[tuple[RetrievalMode, int, int]],
) -> dict[str, Any]:
    return {
        "questions_sha256": questions_sha256,
        "retrieval_traces_sha256": retrieval_traces_sha256,
        "generation_traces_sha256": generation_traces_sha256,
        "metrics": list(metric_names),
        "evaluator_provider": llm_config.provider if llm_config is not None else None,
        "evaluator_model": llm_config.model if llm_config is not None else None,
        "evaluator_base_url": resolved_base_url,
        "evaluator_temperature": llm_config.temperature if llm_config is not None else None,
        "evaluator_max_tokens": llm_config.max_tokens if llm_config is not None else None,
        "evaluator_extra_body": dict(llm_config.extra_body) if llm_config is not None else {},
        "embedding_model": embedding_config.model if embedding_config is not None else None,
        "repeats": repeats,
        "context_recall_reference_source": context_recall_reference_source,
        "include_unanswerable_refusal": include_unanswerable_refusal,
        "unanswerable_reference_answer": unanswerable_reference_answer,
        "eval_plan": [[mode, top_k, source_top_k] for mode, top_k, source_top_k in eval_plan],
    }


def _validate_ragas_resume(manifest: RunManifest | None, expected_identity: Mapping[str, Any]) -> None:
    if manifest is None:
        raise ValueError(
            "Cannot --resume Ragas scoring because manifest.json is missing; existing ragas_trace.jsonl "
            "cannot be verified against the current Ragas configuration."
        )
    recorded = manifest.extra.get("ragas_resume_identity")
    if recorded is None:
        raise ValueError(
            "Cannot --resume Ragas scoring because manifest.json lacks ragas_resume_identity. "
            "Re-run without --resume or use a fresh --work-dir."
        )
    if not isinstance(recorded, Mapping):
        raise TypeError("manifest.extra['ragas_resume_identity'] must be a mapping")
    mismatches: list[str] = []
    for key in sorted(set(recorded.keys()) | set(expected_identity.keys()), key=str):
        if recorded.get(key) != expected_identity.get(key):
            mismatches.append(f"{key} (previous={recorded.get(key)!r}, current={expected_identity.get(key)!r})")
    if mismatches:
        raise ValueError(
            "Cannot --resume Ragas scoring because existing ragas_trace.jsonl does not match the current "
            f"configuration ({'; '.join(mismatches)}). Re-run without --resume or use a fresh --work-dir."
        )


async def score_ragas_traces_async(
    questions: Sequence[EvalQuestion],
    traces: Sequence[RetrievalTrace],
    *,
    generation_traces: Sequence[GenerationTrace] = (),
    metric_names: Sequence[RagasMetricName] = DEFAULT_RAGAS_METRICS,
    cutoffs: Sequence[int] | None = None,
    ingest_failures: Sequence[IngestFailure] = (),
    llm_config: LLMClientConfig | None = None,
    embedding_config: EmbeddingClientConfig | None = None,
    repeats: int = 1,
    concurrency: int = 4,
    context_recall_reference_source: ContextRecallReferenceSource = "reference_contexts",
    include_unanswerable_refusal: bool = True,
    unanswerable_reference_answer: str = DEFAULT_UNANSWERABLE_RESPONSE,
    scorers: Mapping[RagasMetricName, Any] | None = None,
    llm_client: Any | None = None,
    embedding_client: Any | None = None,
    ragas_trace_path: Path | None = None,
    existing_samples: Sequence[RagasSampleTrace] = (),
    append_mode: bool = False,
) -> tuple[list[RagasSampleTrace], list[RagasConfigEvaluation], RagasRuntimeInfo]:
    """Score retrieval (and optional generation) traces using Ragas 0.4.x ``collections``."""
    if not metric_names:
        raise ValueError("metric_names must contain at least one Ragas metric")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    unique_metrics: list[RagasMetricName] = list(dict.fromkeys(metric_names))
    needs_generation = any(name in GENERATION_REQUIRED_RAGAS_METRICS for name in unique_metrics)
    if needs_generation and not generation_traces:
        needed = ", ".join(m for m in unique_metrics if m in GENERATION_REQUIRED_RAGAS_METRICS)
        raise ValueError(
            f"Ragas metrics [{needed}] require generated responses, but no generation traces were provided. "
            "Run `kb-rag-eval generate` first, or select retrieval-only metrics "
            "(context_relevance, context_precision, context_recall)."
        )

    question_by_id: dict[str, EvalQuestion] = {}
    for question in questions:
        if question.query_id in question_by_id:
            raise ValueError(f"Duplicate question query_id: {question.query_id!r}")
        question_by_id[question.query_id] = question

    grouped_traces: dict[tuple[RetrievalMode, int], dict[str, RetrievalTrace]] = {}
    for trace in traces:
        if trace.query_id not in question_by_id:
            raise ValueError(f"Retrieval trace references unknown query_id: {trace.query_id!r}")
        group = grouped_traces.setdefault((trace.mode, trace.top_k), {})
        if trace.query_id in group:
            raise ValueError(
                f"Duplicate retrieval trace for query_id={trace.query_id!r}, mode={trace.mode!r}, top_k={trace.top_k}"
            )
        group[trace.query_id] = trace

    gen_index = _index_generation_traces(generation_traces)
    eval_plan = plan_trace_cutoffs(grouped_traces, cutoffs=cutoffs)

    completed_keys: dict[tuple[RetrievalMode, int, int, str, str, RagasSliceName], RagasSampleTrace] = {}
    for item in _deduplicate_samples(existing_samples):
        if item.error is None:
            key = (item.mode, item.top_k, item.repeat_index, item.query_id, item.metric, item.slice_name)
            completed_keys[key] = item

    # Build full task list across (mode, top_k, repeat_index, query, metric, slice_name).
    answerable_questions = [q for q in questions if q.has_answer]
    unanswerable_questions = [q for q in questions if not q.has_answer]
    eval_unanswerable = (
        include_unanswerable_refusal
        and bool(unanswerable_questions)
        and "answer_accuracy" in unique_metrics
        and bool(generation_traces)
    )

    TaskSpec = tuple[RetrievalMode, int, int, int, EvalQuestion, RagasMetricName, RagasSliceName, list[str]]
    tasks: list[TaskSpec] = []

    for mode, top_k, source_top_k in eval_plan:
        raw_group = grouped_traces[(mode, source_top_k)]
        for repeat_index in range(repeats):
            for question in answerable_questions:
                raw_trace = raw_group.get(question.query_id)
                sliced = (
                    _slice_trace_to_cutoff(raw_trace, top_k)
                    if raw_trace is not None and source_top_k != top_k
                    else raw_trace
                )
                contexts = list(sliced.retrieved_contexts) if sliced is not None else []
                for metric_name in unique_metrics:
                    tasks.append(
                        (mode, top_k, source_top_k, repeat_index, question, metric_name, "answerable", contexts)
                    )
            if eval_unanswerable:
                for question in unanswerable_questions:
                    raw_trace = raw_group.get(question.query_id)
                    sliced = (
                        _slice_trace_to_cutoff(raw_trace, top_k)
                        if raw_trace is not None and source_top_k != top_k
                        else raw_trace
                    )
                    contexts = list(sliced.retrieved_contexts) if sliced is not None else []
                    tasks.append(
                        (mode, top_k, source_top_k, repeat_index, question, "answer_accuracy", "unanswerable", contexts)
                    )

    pending_tasks = [
        task
        for task in tasks
        if (task[0], task[1], task[3], task[4].query_id, RAGAS_METRIC_LABELS[task[5]], task[6]) not in completed_keys
    ]

    active_scorers: dict[RagasMetricName, Any] = dict(scorers) if scorers is not None else {}
    owned_clients: list[Any] = []
    if scorers is None and pending_tasks:
        if llm_config is None:
            raise ValueError("ragas.llm must be configured when scoring with Ragas.")
        active_scorers, owned_clients = build_ragas_scorers(
            unique_metrics,
            llm_config=llm_config,
            embedding_config=embedding_config,
            llm_client=llm_client,
            embedding_client=embedding_client,
        )

    semaphore = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    new_samples: list[RagasSampleTrace] = []

    if ragas_trace_path is not None:
        ragas_trace_path.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if (append_mode and completed_keys) else "w"
    handle = ragas_trace_path.open(file_mode, encoding="utf-8") if ragas_trace_path is not None else None

    try:

        async def _eval_one(task: TaskSpec) -> RagasSampleTrace:
            mode, top_k, source_top_k, repeat_index, question, metric_name, slice_name, contexts = task
            label = RAGAS_METRIC_LABELS[metric_name]
            src_k = source_top_k if source_top_k != top_k else None
            gen_trace = gen_index.get((mode, top_k, question.query_id))

            sample: RagasSampleTrace | None = None

            if slice_name == "answerable":
                # RFC 3449 §5.3–5.4: empty retrieved contexts score 0.0 without calling the judge LLM.
                if not contexts:
                    sample = RagasSampleTrace(
                        query_id=question.query_id,
                        mode=mode,
                        top_k=top_k,
                        source_top_k=src_k,
                        repeat_index=repeat_index,
                        metric=label,
                        slice_name=slice_name,
                        value=0.0,
                        reason="empty_retrieved_contexts",
                        latency_ms=0.0,
                        metadata={"empty_context": True},
                    )
                else:
                    response: str | None = None
                    if metric_name in GENERATION_REQUIRED_RAGAS_METRICS:
                        if gen_trace is None:
                            sample = RagasSampleTrace(
                                query_id=question.query_id,
                                mode=mode,
                                top_k=top_k,
                                source_top_k=src_k,
                                repeat_index=repeat_index,
                                metric=label,
                                slice_name=slice_name,
                                error="missing_generation_trace",
                            )
                        elif gen_trace.error is not None:
                            sample = RagasSampleTrace(
                                query_id=question.query_id,
                                mode=mode,
                                top_k=top_k,
                                source_top_k=src_k,
                                repeat_index=repeat_index,
                                metric=label,
                                slice_name=slice_name,
                                error=f"generation_failed: {gen_trace.error}",
                            )
                        else:
                            response = gen_trace.response

                    reference = _resolve_reference_for_metric(
                        question,
                        metric_name,
                        slice_name=slice_name,
                        context_recall_reference_source=context_recall_reference_source,
                        unanswerable_reference_answer=unanswerable_reference_answer,
                    )
                    if (
                        sample is None
                        and reference is None
                        and metric_name
                        in {
                            "answer_accuracy",
                            "noise_sensitivity",
                            "context_precision",
                            "context_recall",
                        }
                    ):
                        sample = RagasSampleTrace(
                            query_id=question.query_id,
                            mode=mode,
                            top_k=top_k,
                            source_top_k=src_k,
                            repeat_index=repeat_index,
                            metric=label,
                            slice_name=slice_name,
                            skipped_reason="missing_reference",
                            latency_ms=0.0,
                        )

                    if sample is None:
                        scorer = active_scorers.get(metric_name)
                        if scorer is None:
                            raise ValueError(f"No Ragas scorer configured for metric {metric_name!r}")
                        async with semaphore:
                            t0 = time.perf_counter()
                            try:
                                value, reason = await _invoke_metric_ascore(
                                    metric_name,
                                    scorer,
                                    user_input=question.question,
                                    retrieved_contexts=contexts,
                                    response=response,
                                    reference=reference,
                                )
                                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                                sample = RagasSampleTrace(
                                    query_id=question.query_id,
                                    mode=mode,
                                    top_k=top_k,
                                    source_top_k=src_k,
                                    repeat_index=repeat_index,
                                    metric=label,
                                    slice_name=slice_name,
                                    value=value,
                                    reason=reason,
                                    latency_ms=latency_ms,
                                )
                            except Exception as exc:  # noqa: BLE001 - capture per-sample judge errors explicitly
                                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                                sample = RagasSampleTrace(
                                    query_id=question.query_id,
                                    mode=mode,
                                    top_k=top_k,
                                    source_top_k=src_k,
                                    repeat_index=repeat_index,
                                    metric=label,
                                    slice_name=slice_name,
                                    error=f"{type(exc).__name__}: {exc}",
                                    latency_ms=latency_ms,
                                )
            else:
                # Unanswerable slice: evaluate refusal accuracy via AnswerAccuracy against reference refusal.
                reference = _resolve_reference_for_metric(
                    question,
                    metric_name,
                    slice_name="unanswerable",
                    context_recall_reference_source=context_recall_reference_source,
                    unanswerable_reference_answer=unanswerable_reference_answer,
                )
                if gen_trace is None:
                    sample = RagasSampleTrace(
                        query_id=question.query_id,
                        mode=mode,
                        top_k=top_k,
                        source_top_k=src_k,
                        repeat_index=repeat_index,
                        metric=label,
                        slice_name="unanswerable",
                        error="missing_generation_trace",
                    )
                elif gen_trace.error is not None:
                    sample = RagasSampleTrace(
                        query_id=question.query_id,
                        mode=mode,
                        top_k=top_k,
                        source_top_k=src_k,
                        repeat_index=repeat_index,
                        metric=label,
                        slice_name="unanswerable",
                        error=f"generation_failed: {gen_trace.error}",
                    )
                elif reference is None:
                    sample = RagasSampleTrace(
                        query_id=question.query_id,
                        mode=mode,
                        top_k=top_k,
                        source_top_k=src_k,
                        repeat_index=repeat_index,
                        metric=label,
                        slice_name="unanswerable",
                        skipped_reason="missing_reference",
                        latency_ms=0.0,
                    )
                elif (
                    gen_trace.empty_context_short_circuit
                    and gen_trace.response.strip().lower() == reference.strip().lower()
                ):
                    sample = RagasSampleTrace(
                        query_id=question.query_id,
                        mode=mode,
                        top_k=top_k,
                        source_top_k=src_k,
                        repeat_index=repeat_index,
                        metric=label,
                        slice_name="unanswerable",
                        value=1.0,
                        reason="empty_context_refusal_short_circuit",
                        latency_ms=0.0,
                        metadata={"empty_context": True},
                    )
                else:
                    scorer = active_scorers.get("answer_accuracy")
                    if scorer is None:
                        raise ValueError("No Ragas scorer configured for metric 'answer_accuracy'")
                    async with semaphore:
                        t0 = time.perf_counter()
                        try:
                            value, reason = await _invoke_metric_ascore(
                                "answer_accuracy",
                                scorer,
                                user_input=question.question,
                                retrieved_contexts=contexts,
                                response=gen_trace.response,
                                reference=reference,
                            )
                            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                            sample = RagasSampleTrace(
                                query_id=question.query_id,
                                mode=mode,
                                top_k=top_k,
                                source_top_k=src_k,
                                repeat_index=repeat_index,
                                metric=label,
                                slice_name="unanswerable",
                                value=value,
                                reason=reason,
                                latency_ms=latency_ms,
                            )
                        except Exception as exc:  # noqa: BLE001 - capture per-sample judge errors explicitly
                            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                            sample = RagasSampleTrace(
                                query_id=question.query_id,
                                mode=mode,
                                top_k=top_k,
                                source_top_k=src_k,
                                repeat_index=repeat_index,
                                metric=label,
                                slice_name="unanswerable",
                                error=f"{type(exc).__name__}: {exc}",
                                latency_ms=latency_ms,
                            )

            assert sample is not None
            if handle is not None:
                line = f"{json.dumps(sample.model_dump(mode='json'), ensure_ascii=False)}\n"
                async with write_lock:
                    handle.write(line)
                    handle.flush()
            return sample

        if pending_tasks:
            new_samples = list(await asyncio.gather(*(_eval_one(task) for task in pending_tasks)))
    finally:
        if handle is not None:
            handle.close()
        for owned in owned_clients:
            if hasattr(owned, "close"):
                res = owned.close()
                if asyncio.iscoroutine(res):
                    await res

    all_samples = _deduplicate_samples(list(completed_keys.values()) + new_samples)
    evaluations = aggregate_ragas_samples(
        questions,
        traces,
        all_samples,
        ingest_failures=ingest_failures,
        cutoffs=cutoffs,
    )
    runtime_info = get_ragas_runtime_info(
        unique_metrics,
        llm_config=llm_config,
        embedding_config=embedding_config,
        repeats=repeats,
        context_recall_reference_source=context_recall_reference_source,
        allow_missing_package=(scorers is not None),
    )
    return all_samples, evaluations, runtime_info


def score_ragas_traces(
    questions: Sequence[EvalQuestion],
    traces: Sequence[RetrievalTrace],
    *,
    generation_traces: Sequence[GenerationTrace] = (),
    metric_names: Sequence[RagasMetricName] = DEFAULT_RAGAS_METRICS,
    cutoffs: Sequence[int] | None = None,
    ingest_failures: Sequence[IngestFailure] = (),
    llm_config: LLMClientConfig | None = None,
    embedding_config: EmbeddingClientConfig | None = None,
    repeats: int = 1,
    concurrency: int = 4,
    context_recall_reference_source: ContextRecallReferenceSource = "reference_contexts",
    include_unanswerable_refusal: bool = True,
    unanswerable_reference_answer: str = DEFAULT_UNANSWERABLE_RESPONSE,
    scorers: Mapping[RagasMetricName, Any] | None = None,
    llm_client: Any | None = None,
    embedding_client: Any | None = None,
    ragas_trace_path: Path | None = None,
    existing_samples: Sequence[RagasSampleTrace] = (),
    append_mode: bool = False,
) -> tuple[list[RagasSampleTrace], list[RagasConfigEvaluation], RagasRuntimeInfo]:
    """Synchronous wrapper around ``score_ragas_traces_async``."""
    return asyncio.run(
        score_ragas_traces_async(
            questions,
            traces,
            generation_traces=generation_traces,
            metric_names=metric_names,
            cutoffs=cutoffs,
            ingest_failures=ingest_failures,
            llm_config=llm_config,
            embedding_config=embedding_config,
            repeats=repeats,
            concurrency=concurrency,
            context_recall_reference_source=context_recall_reference_source,
            include_unanswerable_refusal=include_unanswerable_refusal,
            unanswerable_reference_answer=unanswerable_reference_answer,
            scorers=scorers,
            llm_client=llm_client,
            embedding_client=embedding_client,
            ragas_trace_path=ragas_trace_path,
            existing_samples=existing_samples,
            append_mode=append_mode,
        )
    )


def run_ragas_evaluation(
    config: EvalConfig,
    work_dir: Path,
    *,
    questions_path: Path | None = None,
    traces_path: Path | None = None,
    generation_traces_path: Path | None = None,
    ragas_trace_path: Path | None = None,
    ingest_failures_path: Path | None = None,
    metric_names: Sequence[RagasMetricName] | None = None,
    cutoffs: Sequence[int] | None = None,
    repeats: int | None = None,
    concurrency: int | None = None,
    resume: bool = False,
    scorers: Mapping[RagasMetricName, Any] | None = None,
    llm_client: Any | None = None,
    embedding_client: Any | None = None,
) -> tuple[list[RagasSampleTrace], list[RagasConfigEvaluation], RagasRuntimeInfo, RunManifest]:
    """Orchestrate Ragas evaluation in ``work_dir`` with manifest persistence and ``--resume``."""
    ragas_cfg = config.ragas
    effective_metrics: list[RagasMetricName] = (
        list(dict.fromkeys(metric_names)) if metric_names is not None else list(ragas_cfg.metrics)
    )
    if not effective_metrics:
        raise ValueError("At least one Ragas metric must be selected.")

    if (
        "context_recall" in effective_metrics
        and config.dataset.adapter == "multihop_rag"
        and ragas_cfg.context_recall_reference_source == "reference_answer"
    ):
        raise ValueError(
            "MultiHop-RAG reference answers are 99.5% <= 3 words and must not be passed directly "
            "to ContextRecall (RFC 3449 §5.4). Use context_recall_reference_source='reference_contexts'."
        )

    effective_repeats = repeats if repeats is not None else ragas_cfg.repeats
    effective_concurrency = concurrency if concurrency is not None else ragas_cfg.concurrency
    effective_cutoffs = (
        list(cutoffs)
        if cutoffs is not None
        else (
            list(ragas_cfg.cutoffs)
            if ragas_cfg.cutoffs is not None
            else (list(config.ir.cutoffs) if config.ir.cutoffs is not None else None)
        )
    )

    q_path = questions_path or (work_dir / "questions.jsonl")
    t_path = traces_path or (work_dir / "retrieval_trace.jsonl")
    g_path = generation_traces_path or (work_dir / "generation_trace.jsonl")
    out_trace_path = ragas_trace_path or (work_dir / "ragas_trace.jsonl")
    manifest_path = work_dir / "manifest.json"
    failures_path = ingest_failures_path or (work_dir / "ingest_failures.json")

    if not q_path.is_file():
        raise FileNotFoundError(f"Questions file not found: {q_path}")
    if not t_path.is_file():
        raise FileNotFoundError(f"Retrieval trace file not found: {t_path}")

    questions = load_questions_jsonl(q_path)
    traces = load_traces_jsonl(t_path)
    generation_traces = load_generation_traces_jsonl(g_path) if g_path.is_file() else []
    ingest_failures = load_ingest_failures_json(failures_path) if failures_path.is_file() else []
    existing_manifest = load_manifest_json(manifest_path) if manifest_path.is_file() else None

    grouped_traces: dict[tuple[RetrievalMode, int], dict[str, RetrievalTrace]] = {}
    for trace in traces:
        grouped_traces.setdefault((trace.mode, trace.top_k), {})[trace.query_id] = trace
    eval_plan = plan_trace_cutoffs(grouped_traces, cutoffs=effective_cutoffs)

    llm_cfg = ragas_cfg.llm
    emb_cfg = ragas_cfg.embeddings
    if scorers is None and llm_cfg is None:
        raise ValueError("ragas.llm must be configured before running `kb-rag-eval score-ragas`.")

    resolved_base_url = (
        resolve_endpoint_base_url(llm_cfg)
        if llm_cfg is not None and scorers is None and llm_client is None
        else (llm_cfg.base_url if llm_cfg is not None else None)
    )
    resume_identity = _build_ragas_resume_identity(
        questions_sha256=_file_sha256(q_path),
        retrieval_traces_sha256=_file_sha256(t_path),
        generation_traces_sha256=_file_sha256(g_path) if g_path.is_file() else None,
        metric_names=effective_metrics,
        llm_config=llm_cfg,
        embedding_config=emb_cfg,
        resolved_base_url=resolved_base_url,
        repeats=effective_repeats,
        context_recall_reference_source=ragas_cfg.context_recall_reference_source,
        include_unanswerable_refusal=ragas_cfg.include_unanswerable_refusal,
        unanswerable_reference_answer=ragas_cfg.unanswerable_reference_answer,
        eval_plan=eval_plan,
    )

    existing_samples: list[RagasSampleTrace] = []
    has_existing = out_trace_path.is_file() and out_trace_path.stat().st_size > 0
    if resume and has_existing:
        _validate_ragas_resume(existing_manifest, resume_identity)
        existing_samples, _ = recover_ragas_traces_jsonl(out_trace_path)

    runtime_preview = get_ragas_runtime_info(
        effective_metrics,
        llm_config=llm_cfg,
        embedding_config=emb_cfg,
        repeats=effective_repeats,
        context_recall_reference_source=ragas_cfg.context_recall_reference_source,
        allow_missing_package=(scorers is not None),
    )

    manifest = (
        existing_manifest.model_copy(deep=True)
        if existing_manifest is not None
        else RunManifest(dataset_name=config.dataset.adapter)
    )
    manifest.ragas_version = runtime_preview.ragas_version
    ragas_meta: dict[str, Any] = {
        "enabled": True,
        "metrics": list(runtime_preview.metrics),
        "repeats": effective_repeats,
        "context_recall_reference_source": ragas_cfg.context_recall_reference_source,
        "include_unanswerable_refusal": ragas_cfg.include_unanswerable_refusal,
    }
    if llm_cfg is not None:
        ragas_meta["evaluator_provider"] = llm_cfg.provider
        ragas_meta["evaluator_model"] = llm_cfg.model
        ragas_meta["evaluator_api_key_env"] = llm_cfg.api_key_env
        ragas_meta["evaluator_temperature"] = llm_cfg.temperature
        if resolved_base_url is not None:
            ragas_meta["evaluator_base_url"] = resolved_base_url
    if emb_cfg is not None:
        ragas_meta["embedding_model"] = emb_cfg.model
        ragas_meta["embedding_api_key_env"] = emb_cfg.api_key_env
    if effective_cutoffs is not None:
        ragas_meta["cutoffs"] = list(effective_cutoffs)
    manifest.ragas = ragas_meta
    manifest.extra["ragas_resume_identity"] = resume_identity
    write_manifest_json(manifest, manifest_path)

    all_samples, evaluations, runtime_info = score_ragas_traces(
        questions,
        traces,
        generation_traces=generation_traces,
        metric_names=effective_metrics,
        cutoffs=effective_cutoffs,
        ingest_failures=ingest_failures,
        llm_config=llm_cfg,
        embedding_config=emb_cfg,
        repeats=effective_repeats,
        concurrency=effective_concurrency,
        context_recall_reference_source=ragas_cfg.context_recall_reference_source,
        include_unanswerable_refusal=ragas_cfg.include_unanswerable_refusal,
        unanswerable_reference_answer=ragas_cfg.unanswerable_reference_answer,
        scorers=scorers,
        llm_client=llm_client,
        embedding_client=embedding_client,
        ragas_trace_path=out_trace_path,
        existing_samples=existing_samples,
        append_mode=bool(resume and existing_samples),
    )
    return all_samples, evaluations, runtime_info, manifest
