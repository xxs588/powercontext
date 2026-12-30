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

"""Machine-readable (JSON) and human-readable (Markdown) report generation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from powercontext_eval_knowledge_base_rag.config import DEFAULT_IR_METRICS, EvidenceAlgorithmName, IRMetricName
from powercontext_eval_knowledge_base_rag.evidence_diagnostics import (
    PAPER_PROTOCOL_DEFAULT_SOURCE,
    WHITESPACE_NORMALIZATION_SPEC,
    EvidenceDiagnosticsSummary,
    PaperProtocolSummary,
    PerQueryEvidenceDiagnostics,
    evaluate_evidence_diagnostics,
    evaluate_paper_protocol,
)
from powercontext_eval_knowledge_base_rag.ir_eval import (
    EmptyResultSummary,
    IRConfigEvaluation,
    QuestionTypeSlice,
    UnanswerableSliceSummary,
    _slice_trace_to_cutoff,
    score_retrieval_traces,
)
from powercontext_eval_knowledge_base_rag.models import (
    REPORT_SCHEMA,
    EvalQuestion,
    IngestFailure,
    RetrievalMode,
    RetrievalTrace,
    RunManifest,
)


def config_label(mode: RetrievalMode, top_k: int) -> str:
    """Return canonical config key used across report sections."""
    return f"{mode}@k={top_k}"


class IngestSummary(BaseModel):
    """Corpus ingestion status and affected query identifiers."""

    model_config = ConfigDict(extra="forbid")

    total_documents: int | None = None
    ingested_documents: int | None = None
    failed_documents: int = 0
    ingest_failures: list[IngestFailure] = Field(default_factory=list)
    affected_query_ids: list[str] = Field(default_factory=list)


class ConfigReportEntry(BaseModel):
    """Primary IR metrics and diagnostic summaries for one ``(mode, top_k)`` run."""

    model_config = ConfigDict(extra="forbid")

    config_key: str
    mode: RetrievalMode
    top_k: int
    num_queries: int
    skipped_no_reference_queries: int = 0
    metrics: dict[str, float]
    metrics_by_question_type: dict[str, QuestionTypeSlice] = Field(default_factory=dict)
    metrics_excluding_ingest_failures: dict[str, float] | None = None
    ingest_failed_query_ids: list[str] = Field(default_factory=list)
    empty_result_queries: EmptyResultSummary = Field(default_factory=EmptyResultSummary)
    latency_ms: dict[str, float] = Field(default_factory=dict)


class EvidenceDiagnosticsCompact(BaseModel):
    """Compact config-level evidence diagnostics stored in ``report.json``."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    internal_only: bool = True
    algorithm: EvidenceAlgorithmName = "whitespace_normalized_partial_ratio"
    normalization: str = WHITESPACE_NORMALIZATION_SPEC
    threshold: float = 0.85
    answerable_queries: int = 0
    queries_with_evidence: int = 0
    evidence_coverage: float = 0.0
    total_evidence_sentences: int = 0
    exact_count: int = 0
    fuzzy_count: int = 0
    missing_count: int = 0
    exact_rate: float = 0.0
    fuzzy_rate: float = 0.0
    missing_rate: float = 0.0
    macro_exact_rate: float = 0.0
    macro_fuzzy_rate: float = 0.0
    macro_missing_rate: float = 0.0
    full_exact_query_rate: float = 0.0
    empty_context_queries: int = 0
    doc_recalled_missing_query_ids: list[str] = Field(default_factory=list)

    @classmethod
    def from_summary(cls, summary: EvidenceDiagnosticsSummary) -> EvidenceDiagnosticsCompact:
        return cls(
            enabled=summary.enabled,
            internal_only=summary.internal_only,
            algorithm=summary.algorithm,
            normalization=summary.normalization,
            threshold=summary.threshold,
            answerable_queries=summary.answerable_queries,
            queries_with_evidence=summary.queries_with_evidence,
            evidence_coverage=summary.evidence_coverage,
            total_evidence_sentences=summary.total_evidence_sentences,
            exact_count=summary.exact_count,
            fuzzy_count=summary.fuzzy_count,
            missing_count=summary.missing_count,
            exact_rate=summary.exact_rate,
            fuzzy_rate=summary.fuzzy_rate,
            missing_rate=summary.missing_rate,
            macro_exact_rate=summary.macro_exact_rate,
            macro_fuzzy_rate=summary.macro_fuzzy_rate,
            macro_missing_rate=summary.macro_missing_rate,
            full_exact_query_rate=summary.full_exact_query_rate,
            empty_context_queries=summary.empty_context_queries,
            doc_recalled_missing_query_ids=list(summary.doc_recalled_missing_query_ids),
        )


class CombinedPerQueryRecord(BaseModel):
    """Merged per-query IR scores, latency, and optional evidence-diagnostic counts."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    question_type: str | None = None
    metrics: dict[str, float]
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    reference_doc_ids: list[str] = Field(default_factory=list)
    empty_result: bool = False
    gold_docs_ingested: bool = True
    latency_ms: float | None = None
    evidence_exact: int | None = None
    evidence_fuzzy: int | None = None
    evidence_missing: int | None = None
    evidence_total: int | None = None
    doc_recalled_but_evidence_missing: bool | None = None


class BadCaseRecord(BaseModel):
    """Auto-extracted failure or diagnostic sample for appendix triage."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    question: str
    question_type: str | None = None
    reasons: list[str]
    primary_metric_name: str
    primary_metric_value: float
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    reference_doc_ids: list[str] = Field(default_factory=list)
    evidence_exact: int | None = None
    evidence_missing: int | None = None


class EvaluationReport(BaseModel):
    """Top-level machine-readable evaluation report (``powercontext.kb-rag-eval-report/v1``)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: str = Field(default=REPORT_SCHEMA, alias="schema")
    manifest: RunManifest
    ingest_summary: IngestSummary
    metrics_by_config: list[ConfigReportEntry] = Field(default_factory=list)
    evidence_diagnostics: dict[str, EvidenceDiagnosticsCompact] = Field(default_factory=dict)
    paper_protocol: dict[str, PaperProtocolSummary] = Field(default_factory=dict)
    empty_result_queries: dict[str, EmptyResultSummary] = Field(default_factory=dict)
    unanswerable_slice: dict[str, UnanswerableSliceSummary] = Field(default_factory=dict)
    bad_cases: dict[str, list[BadCaseRecord]] = Field(default_factory=dict)
    per_query: dict[str, list[CombinedPerQueryRecord]] = Field(default_factory=dict)


def _select_primary_metric(metrics: Mapping[str, float], top_k: int) -> tuple[str, float]:
    preferred = (f"R@{top_k}", f"RR@{top_k}", f"AP@{top_k}", f"Success@{top_k}", f"P@{top_k}", f"nDCG@{top_k}")
    for key in preferred:
        if key in metrics:
            return key, float(metrics[key])
    if metrics:
        first_key = next(iter(metrics))
        return first_key, float(metrics[first_key])
    return "score", 0.0


def _extract_bad_cases(
    ir_eval: IRConfigEvaluation,
    question_by_id: Mapping[str, EvalQuestion],
    ev_by_query: Mapping[str, PerQueryEvidenceDiagnostics],
    *,
    limit: int,
) -> list[BadCaseRecord]:
    if limit <= 0:
        return []

    candidates: list[tuple[tuple[int, float, str], BadCaseRecord]] = []
    for item in ir_eval.per_query:
        ev = ev_by_query.get(item.query_id)
        metric_name, metric_val = _select_primary_metric(item.metrics, ir_eval.top_k)

        reasons: list[str] = []
        if item.empty_result:
            reasons.append("empty_result")
        if not item.gold_docs_ingested:
            reasons.append("ingest_failure")
        if ev is not None and ev.doc_recalled_but_evidence_missing:
            reasons.append("doc_recalled_evidence_missing")
        if metric_val < 1.0:
            reasons.append("low_ir_score")

        if not reasons:
            continue

        # Prioritize actionable diagnostic cases (empty / doc recalled but evidence missing / lowest IR).
        if "empty_result" in reasons:
            priority = 0
        elif "doc_recalled_evidence_missing" in reasons:
            priority = 1
        elif "ingest_failure" in reasons:
            priority = 2
        else:
            priority = 3

        question = question_by_id.get(item.query_id)
        record = BadCaseRecord(
            query_id=item.query_id,
            question=question.question if question is not None else "",
            question_type=item.question_type,
            reasons=reasons,
            primary_metric_name=metric_name,
            primary_metric_value=metric_val,
            retrieved_doc_ids=list(item.retrieved_doc_ids),
            reference_doc_ids=list(item.reference_doc_ids),
            evidence_exact=ev.exact_count if ev is not None else None,
            evidence_missing=ev.missing_count if ev is not None else None,
        )
        candidates.append(((priority, metric_val, item.query_id), record))

    candidates.sort(key=lambda entry: entry[0])
    return [record for _, record in candidates[:limit]]


def build_report(
    questions: Sequence[EvalQuestion],
    traces: Sequence[RetrievalTrace],
    *,
    manifest: RunManifest | None = None,
    metric_names: Sequence[IRMetricName] = DEFAULT_IR_METRICS,
    cutoffs: Sequence[int] | None = None,
    ingest_failures: Sequence[IngestFailure] = (),
    doc_id_map: Mapping[str, str] | None = None,
    evidence_diagnostics_enabled: bool = True,
    evidence_threshold: float = 0.85,
    evidence_algorithm: EvidenceAlgorithmName = "whitespace_normalized_partial_ratio",
    paper_protocol_enabled: bool = False,
    paper_protocol_source: str = PAPER_PROTOCOL_DEFAULT_SOURCE,
    bad_case_limit: int = 20,
) -> EvaluationReport:
    """Run offline IR scoring and diagnostics, returning a complete ``EvaluationReport``."""
    ir_evaluations, runtime_info = score_retrieval_traces(
        questions,
        traces,
        metric_names=metric_names,
        cutoffs=cutoffs,
        ingest_failures=ingest_failures,
        doc_id_map=doc_id_map,
    )

    question_by_id = {q.query_id: q for q in questions}
    has_any_evidence_sentences = any(q.has_answer and bool(q.reference_contexts) for q in questions)
    effective_paper_protocol = paper_protocol_enabled and has_any_evidence_sentences
    grouped_traces: dict[tuple[RetrievalMode, int], dict[str, RetrievalTrace]] = {}
    for trace in traces:
        grouped_traces.setdefault((trace.mode, trace.top_k), {})[trace.query_id] = trace

    failed_doc_ids = {failure.doc_id for failure in ingest_failures}
    affected_query_ids = sorted(
        {
            q.query_id
            for q in questions
            if q.has_answer and any(doc_id in failed_doc_ids for doc_id in q.reference_doc_ids)
        }
        | {qid for ir_eval in ir_evaluations for qid in ir_eval.ingest_failure_impact.query_ids}
    )

    base_manifest = manifest.model_copy(deep=True) if manifest is not None else RunManifest()
    base_manifest.ir_measures_version = runtime_info.ir_measures_version
    base_manifest.ir_provider = runtime_info.ir_provider
    base_manifest.ir_metrics = list(runtime_info.measure_names)
    base_manifest.evidence_diagnostics = {
        "enabled": evidence_diagnostics_enabled,
        "internal_only": True,
        "algorithm": evidence_algorithm,
        "normalization": WHITESPACE_NORMALIZATION_SPEC,
        "threshold": evidence_threshold,
        "classes": ["exact", "fuzzy", "missing"],
        "headline": "exact",
    }
    if effective_paper_protocol:
        base_manifest.paper_protocol_source = base_manifest.paper_protocol_source or paper_protocol_source

    total_docs = base_manifest.total_documents
    failed_docs = len(ingest_failures)
    ingested_docs = (max(total_docs - failed_docs, 0)) if total_docs is not None else None
    ingest_summary = IngestSummary(
        total_documents=total_docs,
        ingested_documents=ingested_docs,
        failed_documents=failed_docs,
        ingest_failures=list(ingest_failures),
        affected_query_ids=affected_query_ids,
    )

    metrics_by_config: list[ConfigReportEntry] = []
    evidence_map: dict[str, EvidenceDiagnosticsCompact] = {}
    paper_map: dict[str, PaperProtocolSummary] = {}
    empty_map: dict[str, EmptyResultSummary] = {}
    unanswerable_map: dict[str, UnanswerableSliceSummary] = {}
    bad_cases_map: dict[str, list[BadCaseRecord]] = {}
    per_query_map: dict[str, list[CombinedPerQueryRecord]] = {}

    for ir_eval in ir_evaluations:
        key = config_label(ir_eval.mode, ir_eval.top_k)
        source_k = ir_eval.source_top_k or ir_eval.top_k
        raw_traces_by_query = grouped_traces.get((ir_eval.mode, source_k), {})
        traces_by_query = (
            {qid: _slice_trace_to_cutoff(tr, ir_eval.top_k) for qid, tr in raw_traces_by_query.items()}
            if source_k != ir_eval.top_k
            else raw_traces_by_query
        )

        metrics_by_config.append(
            ConfigReportEntry(
                config_key=key,
                mode=ir_eval.mode,
                top_k=ir_eval.top_k,
                num_queries=ir_eval.num_queries,
                skipped_no_reference_queries=ir_eval.skipped_no_reference_queries,
                metrics=dict(ir_eval.metrics),
                metrics_by_question_type=dict(ir_eval.metrics_by_question_type),
                metrics_excluding_ingest_failures=ir_eval.ingest_failure_impact.metrics_excluding_ingest_failures,
                ingest_failed_query_ids=list(ir_eval.ingest_failure_impact.query_ids),
                empty_result_queries=ir_eval.empty_result_queries,
                latency_ms=dict(ir_eval.latency_ms),
            )
        )
        empty_map[key] = ir_eval.empty_result_queries
        unanswerable_map[key] = ir_eval.unanswerable_slice

        ev_by_query: dict[str, PerQueryEvidenceDiagnostics] = {}
        if evidence_diagnostics_enabled:
            ev_summary = evaluate_evidence_diagnostics(
                questions,
                traces_by_query,
                threshold=evidence_threshold,
                algorithm=evidence_algorithm,
                doc_id_map=doc_id_map,
            )
            evidence_map[key] = EvidenceDiagnosticsCompact.from_summary(ev_summary)
            ev_by_query = {item.query_id: item for item in ev_summary.per_query}

        if effective_paper_protocol:
            paper_map[key] = evaluate_paper_protocol(
                questions,
                traces_by_query,
                protocol_source=base_manifest.paper_protocol_source or paper_protocol_source,
            )

        combined_rows: list[CombinedPerQueryRecord] = []
        for item in ir_eval.per_query:
            ev = ev_by_query.get(item.query_id)
            combined_rows.append(
                CombinedPerQueryRecord(
                    query_id=item.query_id,
                    question_type=item.question_type,
                    metrics=dict(item.metrics),
                    retrieved_doc_ids=list(item.retrieved_doc_ids),
                    reference_doc_ids=list(item.reference_doc_ids),
                    empty_result=item.empty_result,
                    gold_docs_ingested=item.gold_docs_ingested,
                    latency_ms=item.latency_ms,
                    evidence_exact=ev.exact_count if ev is not None else None,
                    evidence_fuzzy=ev.fuzzy_count if ev is not None else None,
                    evidence_missing=ev.missing_count if ev is not None else None,
                    evidence_total=ev.total_facts if ev is not None else None,
                    doc_recalled_but_evidence_missing=ev.doc_recalled_but_evidence_missing if ev is not None else None,
                )
            )
        per_query_map[key] = combined_rows
        bad_cases_map[key] = _extract_bad_cases(ir_eval, question_by_id, ev_by_query, limit=bad_case_limit)

    return EvaluationReport(
        schema=REPORT_SCHEMA,
        manifest=base_manifest,
        ingest_summary=ingest_summary,
        metrics_by_config=metrics_by_config,
        evidence_diagnostics=evidence_map,
        paper_protocol=paper_map,
        empty_result_queries=empty_map,
        unanswerable_slice=unanswerable_map,
        bad_cases=bad_cases_map,
        per_query=per_query_map,
    )


def _fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _escape_md_cell(text: str, max_len: int = 120) -> str:
    clean = " ".join(text.split()).replace("|", "\\|")
    if len(clean) > max_len:
        return f"{clean[: max_len - 1]}…"
    return clean


def _metric_family_names(metrics_by_config: Sequence[ConfigReportEntry]) -> list[str]:
    families: list[str] = []
    for entry in metrics_by_config:
        for name in entry.metrics:
            family = name.split("@", 1)[0]
            if family not in families:
                families.append(family)
    return families


def render_markdown_report(report: EvaluationReport) -> str:
    """Render an ``EvaluationReport`` into a structured UTF-8 Markdown report."""
    m = report.manifest
    lines: list[str] = [
        f"# Knowledge Base RAG Retrieval Evaluation Report — {m.dataset_name}",
        "",
        f"- **Schema**: `{report.schema_version}`",
        f"- **Dataset**: `{m.dataset_name}`"
        + (f" (version: `{m.dataset_version}`)" if m.dataset_version else "")
        + (f" | **License**: `{m.dataset_license}`" if m.dataset_license else ""),
        (
            f"- **IR Engine**: `ir-measures {m.ir_measures_version or 'unknown'}` "
            f"(provider: `{m.ir_provider or 'unknown'}`)"
        ),
    ]
    if m.git_commit or m.database_backend or m.embedding_model:
        parts = []
        if m.git_commit:
            parts.append(f"commit=`{m.git_commit}`")
        if m.database_backend:
            parts.append(f"db=`{m.database_backend}`")
        if m.embedding_model:
            emb = f"{m.embedding_model}@{m.embedding_revision}" if m.embedding_revision else m.embedding_model
            parts.append(f"embedding=`{emb}`")
        lines.append(f"- **System**: {', '.join(parts)}")
    if m.chunking:
        lines.append(f"- **Chunking**: `{json.dumps(m.chunking, ensure_ascii=False, sort_keys=True)}`")
    if m.sampling:
        lines.append(f"- **Sampling**: `{json.dumps(m.sampling, ensure_ascii=False, sort_keys=True)}`")
    if m.evidence_diagnostics:
        ev_cfg = m.evidence_diagnostics
        lines.append(
            f"- **Evidence Diagnostics (internal)**: enabled=`{ev_cfg.get('enabled')}`, "
            f"algorithm=`{ev_cfg.get('algorithm')}`, threshold=`{ev_cfg.get('threshold')}`, "
            f"normalization=`{ev_cfg.get('normalization')}`"
        )
    lines.append("")

    # Main IR table grouped by mode x top_k (no combined total score).
    lines.append("## Document-Level IR Metrics (`mode × top_k`)")
    lines.append("")
    lines.append(
        "> Primary headline metrics computed by `ir-measures`. "
        "Each `(mode, top_k)` row is evaluated at cutoff `K = top_k`; metrics are not combined into a single total score."
    )
    lines.append("")

    families = _metric_family_names(report.metrics_by_config)
    header_cols = ["Mode", "Top-K", "Queries", *[f"{fam}@K" for fam in families], "Empty", "P50 (ms)"]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(header_cols)) + " |")

    for entry in report.metrics_by_config:
        row = [
            f"`{entry.mode}`",
            str(entry.top_k),
            str(entry.num_queries),
            *[_fmt_float(entry.metrics.get(f"{fam}@{entry.top_k}")) for fam in families],
            f"{entry.empty_result_queries.count} ({_fmt_pct(entry.empty_result_queries.ratio)})",
            _fmt_float(entry.latency_ms.get("p50"), digits=1),
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Per-question_type breakdown (if present).
    configs_with_qtypes = [entry for entry in report.metrics_by_config if entry.metrics_by_question_type]
    if configs_with_qtypes:
        lines.append("## Breakdown by `question_type`")
        lines.append("")
        for entry in configs_with_qtypes:
            lines.append(f"### `{entry.config_key}`")
            lines.append("")
            qtype_headers = ["Question Type", "Queries", *[f"{fam}@{entry.top_k}" for fam in families]]
            lines.append("| " + " | ".join(qtype_headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(qtype_headers)) + " |")
            for qtype, slice_data in entry.metrics_by_question_type.items():
                row = [
                    f"`{qtype}`",
                    str(slice_data.num_queries),
                    *[_fmt_float(slice_data.metrics.get(f"{fam}@{entry.top_k}")) for fam in families],
                ]
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    # Optional Paper Protocol comparison table.
    if report.paper_protocol:
        lines.append("## Paper Protocol Reference (Chunk-Level, Non-Comparable)")
        lines.append("")
        lines.append(
            "> Computed strictly per MultiHop-RAG `retrieval_evaluate.py` (single-chunk stripped substring match). "
            "Do **not** compare directly against document-level primary IR metrics above."
        )
        lines.append("")
        lines.append("| Config | Queries | MRR@10 | MAP@10 | Hits@4 | Hits@10 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for key, pp in report.paper_protocol.items():
            lines.append(
                f"| `{key}` | {pp.num_queries} | {_fmt_float(pp.mrr_at_10)} | "
                f"{_fmt_float(pp.map_at_10)} | {_fmt_float(pp.hits_at_4)} | {_fmt_float(pp.hits_at_10)} |"
            )
        lines.append("")

    # Appendix A: Ingest Summary.
    lines.append("## Appendix A: Ingest Summary & Failures")
    lines.append("")
    ing = report.ingest_summary
    lines.append(
        f"- **Total documents**: `{ing.total_documents if ing.total_documents is not None else 'N/A'}` | "
        f"**Ingested**: `{ing.ingested_documents if ing.ingested_documents is not None else 'N/A'}` | "
        f"**Failed**: `{ing.failed_documents}` | "
        f"**Affected answerable queries**: `{len(ing.affected_query_ids)}`"
    )
    if ing.ingest_failures:
        lines.append("")
        lines.append("| Doc ID | Relative Path | Error |")
        lines.append("| --- | --- | --- |")
        for failure in ing.ingest_failures:
            lines.append(
                f"| `{failure.doc_id}` | `{failure.relative_path or '-'}` | {_escape_md_cell(failure.error)} |"
            )
        entries_with_ex = [e for e in report.metrics_by_config if e.metrics_excluding_ingest_failures is not None]
        if entries_with_ex:
            lines.append("")
            lines.append("### Diagnostic IR Metrics Excluding Ingest Failures")
            lines.append("")
            ex_headers = ["Config", "Affected Queries", *[f"{fam}@K" for fam in families]]
            lines.append("| " + " | ".join(ex_headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(ex_headers)) + " |")
            for entry in entries_with_ex:
                ex_metrics = entry.metrics_excluding_ingest_failures or {}
                row = [
                    f"`{entry.config_key}`",
                    str(len(entry.ingest_failed_query_ids)),
                    *[_fmt_float(ex_metrics.get(f"{fam}@{entry.top_k}")) for fam in families],
                ]
                lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Appendix B: Empty Result Queries.
    lines.append("## Appendix B: Empty Result Queries (`has_answer=True`, `hits=[]`)")
    lines.append("")
    lines.append("| Config | Empty Count | Empty Ratio | Sample Query IDs |")
    lines.append("| --- | --- | --- | --- |")
    for key, empty in report.empty_result_queries.items():
        sample_ids = ", ".join(f"`{qid}`" for qid in empty.query_ids[:10]) or "-"
        if len(empty.query_ids) > 10:
            sample_ids += f" (+{len(empty.query_ids) - 10} more)"
        lines.append(f"| `{key}` | {empty.count} | {_fmt_pct(empty.ratio)} | {sample_ids} |")
    lines.append("")

    # Appendix C: Unanswerable Slice.
    if any(slice_data.total_queries > 0 for slice_data in report.unanswerable_slice.values()):
        lines.append("## Appendix C: Unanswerable Slice (`has_answer=False`)")
        lines.append("")
        lines.append(
            "> Physically isolated from primary IR metrics. Tracks retrieval hit rate and score distribution on null queries."
        )
        lines.append("")
        lines.append("| Config | Total | Queries w/ Hits | Hit Rate | Mean Hits | Top Score P50 | Top Score Max |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for key, slice_data in report.unanswerable_slice.items():
            lines.append(
                f"| `{key}` | {slice_data.total_queries} | {slice_data.queries_with_hits} | "
                f"{_fmt_pct(slice_data.hit_rate)} | {_fmt_float(slice_data.hit_count_stats.get('mean'), digits=2)} | "
                f"{_fmt_float(slice_data.top_score_stats.get('p50'))} | "
                f"{_fmt_float(slice_data.top_score_stats.get('max'))} |"
            )
        lines.append("")

    # Appendix D: Evidence Diagnostics (Internal Only).
    if report.evidence_diagnostics:
        lines.append("## Appendix D: Evidence-Sentence Diagnostics (Internal Only)")
        lines.append("")
        if not any(ev.queries_with_evidence > 0 for ev in report.evidence_diagnostics.values()):
            lines.append(
                "> Skipped: this dataset provides no `reference_contexts` evidence sentences (`coverage = 0.00%`)."
            )
            lines.append("")
        else:
            lines.append(
                "> Evaluated verbatim on delivered `retrieved_contexts` without chunk concatenation. "
                "Internal diagnostic only — not for cross-product ranking."
            )
            lines.append("")
            lines.append(
                "| Config | Coverage | Facts | Exact (Headline) | Fuzzy | Missing | Full-Exact Queries | Doc-Recalled Missing |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for key, ev in report.evidence_diagnostics.items():
                lines.append(
                    f"| `{key}` | {_fmt_pct(ev.evidence_coverage)} | {ev.total_evidence_sentences} | "
                    f"{ev.exact_count} ({_fmt_pct(ev.exact_rate)}) | "
                    f"{ev.fuzzy_count} ({_fmt_pct(ev.fuzzy_rate)}) | "
                    f"{ev.missing_count} ({_fmt_pct(ev.missing_rate)}) | "
                    f"{_fmt_pct(ev.full_exact_query_rate)} | {len(ev.doc_recalled_missing_query_ids)} |"
                )
            lines.append("")

    # Appendix E: Bad Cases.
    configs_with_bad = {key: cases for key, cases in report.bad_cases.items() if cases}
    if configs_with_bad:
        lines.append("## Appendix E: Bad Case Samples")
        lines.append("")
        for key, cases in configs_with_bad.items():
            lines.append(f"### `{key}` (top {len(cases)})")
            lines.append("")
            lines.append("| Query ID | Type | Reasons | Primary Score | Evidence (Exact/Missing) | Question |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for case in cases:
                ev_str = (
                    f"{case.evidence_exact}/{case.evidence_missing}"
                    if case.evidence_exact is not None and case.evidence_missing is not None
                    else "-"
                )
                lines.append(
                    f"| `{case.query_id}` | `{case.question_type or '-'}` | "
                    f"{', '.join(f'`{r}`' for r in case.reasons)} | "
                    f"{case.primary_metric_name}={_fmt_float(case.primary_metric_value)} | "
                    f"{ev_str} | {_escape_md_cell(case.question)} |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_report_artifacts(report: EvaluationReport, output_dir: Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` as literal UTF-8 files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"

    payload: dict[str, Any] = report.model_dump(mode="json", by_alias=True)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
