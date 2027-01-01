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

"""Standard document-level IR evaluation powered by ``ir-measures`` (Phase 1 primary layer)."""

from __future__ import annotations

import importlib.metadata
import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from powercontext_eval_knowledge_base_rag.config import DEFAULT_IR_METRICS, IRMetricName
from powercontext_eval_knowledge_base_rag.models import (
    EvalQuestion,
    IngestFailure,
    RetrievalMode,
    RetrievalTrace,
)

_MODE_SORT_ORDER: dict[str, int] = {"fts": 0, "vector": 1, "hybrid": 2}


class EmptyResultSummary(BaseModel):
    """Statistics for answerable queries that produced zero retrieved hits."""

    model_config = ConfigDict(extra="forbid")

    count: int = 0
    ratio: float = 0.0
    query_ids: list[str] = Field(default_factory=list)


class IngestFailureImpact(BaseModel):
    """Impact of failed document ingestion on IR evaluation."""

    model_config = ConfigDict(extra="forbid")

    count: int = 0
    query_ids: list[str] = Field(default_factory=list)
    metrics_excluding_ingest_failures: dict[str, float] | None = None


class UnanswerableQueryRecord(BaseModel):
    """Per-query statistics for ``has_answer == False`` queries (isolated from IR)."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    hit_count: int
    unique_doc_count: int
    top_score: float | None = None


class UnanswerableSliceSummary(BaseModel):
    """Summary of physically isolated unanswerable (``null_query``) questions."""

    model_config = ConfigDict(extra="forbid")

    total_queries: int = 0
    queries_with_hits: int = 0
    hit_rate: float = 0.0
    hit_count_stats: dict[str, float] = Field(default_factory=dict)
    top_score_stats: dict[str, float] = Field(default_factory=dict)
    per_query: list[UnanswerableQueryRecord] = Field(default_factory=list)


class PerQueryIRResult(BaseModel):
    """Per-query document-level IR scores and provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    question_type: str | None = None
    metrics: dict[str, float]
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    reference_doc_ids: list[str] = Field(default_factory=list)
    empty_result: bool = False
    gold_docs_ingested: bool = True
    latency_ms: float | None = None


class QuestionTypeSlice(BaseModel):
    """Aggregated IR scores for a single ``question_type`` slice."""

    model_config = ConfigDict(extra="forbid")

    num_queries: int
    metrics: dict[str, float]


class IRConfigEvaluation(BaseModel):
    """IR evaluation output for a single ``(mode, top_k)`` retrieval configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode
    top_k: int
    source_top_k: int | None = None
    num_queries: int
    skipped_no_reference_queries: int = 0
    metrics: dict[str, float]
    metrics_by_question_type: dict[str, QuestionTypeSlice] = Field(default_factory=dict)
    empty_result_queries: EmptyResultSummary = Field(default_factory=EmptyResultSummary)
    ingest_failure_impact: IngestFailureImpact = Field(default_factory=IngestFailureImpact)
    unanswerable_slice: UnanswerableSliceSummary = Field(default_factory=UnanswerableSliceSummary)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    per_query: list[PerQueryIRResult] = Field(default_factory=list)


class IRRuntimeInfo(BaseModel):
    """Runtime provenance for ``ir-measures`` and its active backend provider."""

    model_config = ConfigDict(extra="forbid")

    ir_measures_version: str
    ir_provider: str
    measure_names: list[str] = Field(default_factory=list)


def _require_ir_measures() -> Any:
    try:
        import ir_measures
    except ImportError as exc:
        raise RuntimeError(
            "ir-measures is required for IR scoring. Install the extra with: "
            "uv sync --project evaluation --extra knowledge-base-rag"
        ) from exc
    return ir_measures


def get_ir_runtime_info(measure_names: Sequence[str] = ()) -> IRRuntimeInfo:
    """Return installed ``ir-measures`` and provider metadata for manifest recording."""
    ir_measures = _require_ir_measures()
    version = getattr(ir_measures, "__version__", None) or importlib.metadata.version("ir-measures")
    provider_label = "pytrec_eval"
    for dist_name in ("pytrec-eval-terrier", "pytrec_eval-terrier", "pytrec-eval"):
        try:
            dist_version = importlib.metadata.version(dist_name)
            provider_label = f"{dist_name}=={dist_version}"
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    return IRRuntimeInfo(
        ir_measures_version=str(version),
        ir_provider=provider_label,
        measure_names=list(measure_names),
    )


def resolve_retrieved_doc_ids(
    trace: RetrievalTrace | None,
    doc_id_map: Mapping[str, str] | None = None,
) -> list[str]:
    """Resolve and deduplicate logical dataset ``doc_id``s by first occurrence order."""
    if trace is None:
        return []
    lookup = doc_id_map or {}
    resolved: list[str] = []
    seen: set[str] = set()

    if trace.retrieved_context_ids:
        for raw_id in trace.retrieved_context_ids:
            doc_id = lookup.get(raw_id, raw_id)
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                resolved.append(doc_id)
        return resolved

    for hit in trace.hits:
        candidate: str | None = None
        if hit.doc_id:
            candidate = lookup.get(hit.doc_id, hit.doc_id)
        elif hit.document_id and hit.document_id in lookup:
            candidate = lookup[hit.document_id]
        elif hit.relative_path and hit.relative_path in lookup:
            candidate = lookup[hit.relative_path]
        elif hit.document_id:
            candidate = hit.document_id
        elif hit.relative_path:
            candidate = hit.relative_path

        if candidate and candidate not in seen:
            seen.add(candidate)
            resolved.append(candidate)
    return resolved


def _build_measures(metric_names: Sequence[IRMetricName], cutoff: int) -> list[tuple[str, Any]]:
    ir_measures = _require_ir_measures()
    factories = {
        "recall": lambda k: (f"R@{k}", ir_measures.R @ k),
        "precision": lambda k: (f"P@{k}", ir_measures.P @ k),
        "mrr": lambda k: (f"RR@{k}", ir_measures.RR @ k),
        "map": lambda k: (f"AP@{k}", ir_measures.AP @ k),
        "hit": lambda k: (f"Success@{k}", ir_measures.Success @ k),
        "ndcg": lambda k: (f"nDCG@{k}", ir_measures.nDCG @ k),
    }
    measures: list[tuple[str, Any]] = []
    for name in metric_names:
        if name not in factories:
            raise ValueError(f"Unsupported IR metric name: {name!r}")
        measures.append(factories[name](cutoff))
    return measures


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    index = (len(sorted_values) - 1) * pct
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = index - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)


def _numeric_stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(float(v) for v in values)
    return {
        "count": float(len(ordered)),
        "min": ordered[0],
        "mean": sum(ordered) / len(ordered),
        "p50": _percentile(ordered, 0.50),
        "p90": _percentile(ordered, 0.90),
        "max": ordered[-1],
    }


def _evaluate_qrels_run(
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
    measure_specs: Sequence[tuple[str, Any]],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute exact per-query and aggregate IR scores, pinning missing/empty queries to 0.0."""
    labels = [label for label, _ in measure_specs]
    if not qrels:
        return dict.fromkeys(labels, 0.0), {}

    ir_measures = _require_ir_measures()
    measure_objs = [obj for _, obj in measure_specs]
    measure_label_by_obj = {obj: label for label, obj in measure_specs}

    evaluator = ir_measures.evaluator(measure_objs, qrels)

    # Pre-initialize every answerable query in qrels with 0.0 for every measure so that
    # empty-result queries can never be silently dropped or turn into NaN regardless of provider.
    per_query: dict[str, dict[str, float]] = {query_id: dict.fromkeys(labels, 0.0) for query_id in qrels}

    for item in evaluator.iter_calc(run):
        if item.query_id not in per_query:
            continue
        label = measure_label_by_obj.get(item.measure) or str(item.measure)
        value = float(item.value)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite IR metric value {value!r} for query={item.query_id!r}, measure={label!r}")
        per_query[item.query_id][label] = value

    num_queries = len(qrels)
    aggregate: dict[str, float] = {
        label: sum(scores[label] for scores in per_query.values()) / num_queries for label in labels
    }
    return aggregate, per_query


def _summarize_unanswerable_slice(
    unanswerable_questions: Sequence[EvalQuestion],
    traces_by_query: Mapping[str, RetrievalTrace],
    doc_id_map: Mapping[str, str] | None,
) -> UnanswerableSliceSummary:
    records: list[UnanswerableQueryRecord] = []
    hit_counts: list[float] = []
    top_scores: list[float] = []
    queries_with_hits = 0

    for question in unanswerable_questions:
        trace = traces_by_query.get(question.query_id)
        doc_ids = resolve_retrieved_doc_ids(trace, doc_id_map)
        hit_count = len(trace.hits) if trace and trace.hits else len(doc_ids)
        top_score: float | None = None
        if trace and trace.hits:
            numeric_scores = [float(hit.score) for hit in trace.hits if hit.score is not None]
            if numeric_scores:
                top_score = max(numeric_scores)
        if hit_count > 0:
            queries_with_hits += 1
        hit_counts.append(float(hit_count))
        if top_score is not None:
            top_scores.append(top_score)
        records.append(
            UnanswerableQueryRecord(
                query_id=question.query_id,
                hit_count=hit_count,
                unique_doc_count=len(doc_ids),
                top_score=top_score,
            )
        )

    total = len(unanswerable_questions)
    return UnanswerableSliceSummary(
        total_queries=total,
        queries_with_hits=queries_with_hits,
        hit_rate=(queries_with_hits / total) if total else 0.0,
        hit_count_stats=_numeric_stats(hit_counts),
        top_score_stats=_numeric_stats(top_scores),
        per_query=records,
    )


def _slice_trace_to_cutoff(trace: RetrievalTrace, cutoff: int) -> RetrievalTrace:
    if trace.top_k <= cutoff:
        return trace
    # Derive document IDs and delivered contexts from the same sliced hit prefix so
    # hits, retrieved_context_ids, and retrieved_contexts stay aligned even when some
    # hits have no delivered text.
    if trace.hits:
        sliced_hits = list(trace.hits[:cutoff])
        sliced_doc_ids: list[str] = []
        seen: set[str] = set()
        for hit in sliced_hits:
            candidate = hit.doc_id or hit.document_id or hit.relative_path
            if candidate and candidate not in seen:
                seen.add(candidate)
                sliced_doc_ids.append(candidate)
        if any(hit.delivered_context is not None for hit in trace.hits):
            sliced_contexts = [hit.delivered_context for hit in sliced_hits if hit.delivered_context]
        else:
            sliced_contexts = [hit.text for hit in sliced_hits if hit.text]
    else:
        sliced_hits = []
        sliced_doc_ids = list(trace.retrieved_context_ids[:cutoff])
        sliced_contexts = list(trace.retrieved_contexts[:cutoff])
    return trace.model_copy(
        update={
            "top_k": cutoff,
            "hits": sliced_hits,
            "retrieved_context_ids": sliced_doc_ids,
            "retrieved_contexts": sliced_contexts,
        }
    )


def plan_trace_cutoffs(
    grouped_traces: Mapping[tuple[RetrievalMode, int], Mapping[str, RetrievalTrace]],
    cutoffs: Sequence[int] | None = None,
) -> list[tuple[RetrievalMode, int, int]]:
    """Build an ordered ``(mode, target_top_k, source_top_k)`` evaluation plan."""
    if cutoffs is None:
        sorted_keys = sorted(
            grouped_traces.keys(),
            key=lambda item: (_MODE_SORT_ORDER.get(item[0], 99), item[0], item[1]),
        )
        return [(mode, top_k, top_k) for mode, top_k in sorted_keys]

    normalized_cutoffs = sorted(dict.fromkeys(int(c) for c in cutoffs))
    if not normalized_cutoffs or any(c < 1 for c in normalized_cutoffs):
        raise ValueError("cutoffs must contain positive integers >= 1")

    top_ks_by_mode: dict[RetrievalMode, list[int]] = {}
    for mode, top_k in grouped_traces:
        top_ks_by_mode.setdefault(mode, []).append(top_k)
    sorted_modes = sorted(top_ks_by_mode.keys(), key=lambda m: (_MODE_SORT_ORDER.get(m, 99), m))

    eval_plan: list[tuple[RetrievalMode, int, int]] = []
    for mode in sorted_modes:
        available = sorted(top_ks_by_mode[mode])
        for cutoff in normalized_cutoffs:
            eligible = [k for k in available if k >= cutoff]
            if not eligible:
                raise ValueError(
                    f"Requested cutoff K={cutoff} for mode={mode!r} exceeds available trace top_k={available}."
                )
            source_k = cutoff if cutoff in available else eligible[0]
            eval_plan.append((mode, cutoff, source_k))
    return eval_plan


def score_retrieval_traces(
    questions: Sequence[EvalQuestion],
    traces: Sequence[RetrievalTrace],
    *,
    metric_names: Sequence[IRMetricName] = DEFAULT_IR_METRICS,
    cutoffs: Sequence[int] | None = None,
    ingest_failures: Sequence[IngestFailure] = (),
    doc_id_map: Mapping[str, str] | None = None,
) -> tuple[list[IRConfigEvaluation], IRRuntimeInfo]:
    """Score retrieval traces grouped by ``(mode, top_k)`` using ``ir-measures``.

    Enforces RFC 3449 §5.1 invariants:
    - Deduplicates hits to document level by first occurrence with strictly decreasing rank scores.
    - Physically isolates ``has_answer == False`` queries into ``unanswerable_slice``.
    - Retains answerable queries with empty hits in ``qrels`` with score ``0.0`` and records them
      in ``empty_result_queries``.
    - Retains queries affected by ``ingest_failures`` in primary metrics and also computes
      ``metrics_excluding_ingest_failures``.
    - When ``cutoffs`` is provided, evaluates each mode at every requested cutoff ``K`` by using
      an exact ``top_k == K`` trace group when present, or slicing from the smallest available
      ``top_k >= K`` trace group.
    """
    question_by_id: dict[str, EvalQuestion] = {}
    for question in questions:
        if question.query_id in question_by_id:
            raise ValueError(f"Duplicate question query_id: {question.query_id!r}")
        question_by_id[question.query_id] = question

    failed_doc_ids = {failure.doc_id for failure in ingest_failures}

    grouped_traces: dict[tuple[RetrievalMode, int], dict[str, RetrievalTrace]] = {}
    for trace in traces:
        if trace.query_id not in question_by_id:
            raise ValueError(f"Retrieval trace references unknown query_id: {trace.query_id!r}")
        group_key = (trace.mode, trace.top_k)
        group = grouped_traces.setdefault(group_key, {})
        if trace.query_id in group:
            raise ValueError(
                f"Duplicate retrieval trace for query_id={trace.query_id!r}, mode={trace.mode!r}, top_k={trace.top_k}"
            )
        group[trace.query_id] = trace

    answerable_questions = [q for q in questions if q.has_answer]
    unanswerable_questions = [q for q in questions if not q.has_answer]

    eval_plan = plan_trace_cutoffs(grouped_traces, cutoffs=cutoffs)

    evaluations: list[IRConfigEvaluation] = []
    all_measure_labels: list[str] = []

    for mode, top_k, source_top_k in eval_plan:
        raw_traces_by_query = grouped_traces[(mode, source_top_k)]
        traces_by_query = (
            {qid: _slice_trace_to_cutoff(tr, top_k) for qid, tr in raw_traces_by_query.items()}
            if source_top_k != top_k
            else raw_traces_by_query
        )
        measure_specs = _build_measures(metric_names, top_k)
        labels = [label for label, _ in measure_specs]
        for label in labels:
            if label not in all_measure_labels:
                all_measure_labels.append(label)

        qrels: dict[str, dict[str, int]] = {}
        run: dict[str, dict[str, float]] = {}
        scored_questions: list[EvalQuestion] = []
        skipped_no_ref = 0
        empty_query_ids: list[str] = []
        ingest_failed_query_ids: list[str] = []
        retrieved_docs_by_query: dict[str, list[str]] = {}
        gold_ingested_by_query: dict[str, bool] = {}

        for question in answerable_questions:
            grades = question.relevance_grades()
            if not grades:
                skipped_no_ref += 1
                continue

            scored_questions.append(question)
            qrels[question.query_id] = grades

            trace = traces_by_query.get(question.query_id)
            doc_ids = resolve_retrieved_doc_ids(trace, doc_id_map)
            retrieved_docs_by_query[question.query_id] = doc_ids

            if doc_ids:
                num_docs = len(doc_ids)
                run[question.query_id] = {doc_id: float(num_docs - rank) for rank, doc_id in enumerate(doc_ids)}
            else:
                empty_query_ids.append(question.query_id)

            trace_gold_ingested = trace.gold_docs_ingested if trace is not None else True
            has_failed_gold = any(doc_id in failed_doc_ids for doc_id in grades)
            gold_ingested = trace_gold_ingested and not has_failed_gold
            gold_ingested_by_query[question.query_id] = gold_ingested
            if not gold_ingested:
                ingest_failed_query_ids.append(question.query_id)

        aggregate, per_query_scores = _evaluate_qrels_run(qrels, run, measure_specs)

        # Compute diagnostic metrics excluding queries with failed gold-document ingestion.
        metrics_excluding_failures: dict[str, float] | None = None
        if ingest_failed_query_ids:
            failed_set = set(ingest_failed_query_ids)
            healthy_qrels = {qid: rels for qid, rels in qrels.items() if qid not in failed_set}
            healthy_run = {qid: docs for qid, docs in run.items() if qid not in failed_set}
            metrics_excluding_failures, _ = _evaluate_qrels_run(healthy_qrels, healthy_run, measure_specs)

        # Per-question_type breakdown.
        type_buckets: dict[str, list[str]] = {}
        for question in scored_questions:
            if question.question_type:
                type_buckets.setdefault(question.question_type, []).append(question.query_id)
        metrics_by_question_type: dict[str, QuestionTypeSlice] = {}
        for qtype in sorted(type_buckets):
            qids = type_buckets[qtype]
            slice_metrics = {label: sum(per_query_scores[qid][label] for qid in qids) / len(qids) for label in labels}
            metrics_by_question_type[qtype] = QuestionTypeSlice(num_queries=len(qids), metrics=slice_metrics)

        per_query_records: list[PerQueryIRResult] = []
        latencies: list[float] = []
        for question in scored_questions:
            trace = traces_by_query.get(question.query_id)
            latency = trace.latency_ms if trace is not None else None
            if latency is not None:
                latencies.append(latency)
            retrieved_docs = retrieved_docs_by_query[question.query_id]
            per_query_records.append(
                PerQueryIRResult(
                    query_id=question.query_id,
                    question_type=question.question_type,
                    metrics=per_query_scores[question.query_id],
                    retrieved_doc_ids=retrieved_docs,
                    reference_doc_ids=list(question.reference_doc_ids),
                    empty_result=len(retrieved_docs) == 0,
                    gold_docs_ingested=gold_ingested_by_query[question.query_id],
                    latency_ms=latency,
                )
            )

        num_scored = len(scored_questions)
        evaluations.append(
            IRConfigEvaluation(
                mode=mode,
                top_k=top_k,
                source_top_k=source_top_k if source_top_k != top_k else None,
                num_queries=num_scored,
                skipped_no_reference_queries=skipped_no_ref,
                metrics=aggregate,
                metrics_by_question_type=metrics_by_question_type,
                empty_result_queries=EmptyResultSummary(
                    count=len(empty_query_ids),
                    ratio=(len(empty_query_ids) / num_scored) if num_scored else 0.0,
                    query_ids=empty_query_ids,
                ),
                ingest_failure_impact=IngestFailureImpact(
                    count=len(ingest_failed_query_ids),
                    query_ids=ingest_failed_query_ids,
                    metrics_excluding_ingest_failures=metrics_excluding_failures,
                ),
                unanswerable_slice=_summarize_unanswerable_slice(unanswerable_questions, traces_by_query, doc_id_map),
                latency_ms=_numeric_stats(latencies),
                per_query=per_query_records,
            )
        )

    runtime_info = get_ir_runtime_info(all_measure_labels)
    return evaluations, runtime_info
