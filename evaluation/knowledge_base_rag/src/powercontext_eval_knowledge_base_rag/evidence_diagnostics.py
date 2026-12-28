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

"""Internal zero-LLM evidence-sentence diagnostics and optional MultiHop-RAG paper protocol."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from powercontext_eval_knowledge_base_rag.config import EvidenceAlgorithmName
from powercontext_eval_knowledge_base_rag.ir_eval import resolve_retrieved_doc_ids
from powercontext_eval_knowledge_base_rag.models import EvalQuestion, RetrievalTrace

EvidenceMatchClass = Literal["exact", "fuzzy", "missing"]

WHITESPACE_NORMALIZATION_SPEC = "collapse_whitespace_and_strip"
PAPER_PROTOCOL_DEFAULT_SOURCE = "yixuantt/MultiHop-RAG retrieval_evaluate.py (single-chunk stripped substring)"


class EvidenceFactResult(BaseModel):
    """Matching outcome for a single gold evidence sentence against delivered contexts."""

    model_config = ConfigDict(extra="forbid")

    fact: str
    classification: EvidenceMatchClass
    best_similarity: float = Field(ge=0.0, le=1.0)


class PerQueryEvidenceDiagnostics(BaseModel):
    """Per-query evidence-sentence diagnostic summary."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    total_facts: int
    exact_count: int
    fuzzy_count: int
    missing_count: int
    exact_rate: float
    fuzzy_rate: float
    missing_rate: float
    empty_contexts: bool
    any_gold_doc_recalled: bool
    all_gold_docs_recalled: bool
    doc_recalled_but_evidence_missing: bool
    facts: list[EvidenceFactResult] = Field(default_factory=list)


class EvidenceDiagnosticsSummary(BaseModel):
    """Aggregated internal evidence-sentence diagnostics for one ``(mode, top_k)`` group."""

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
    per_query: list[PerQueryEvidenceDiagnostics] = Field(default_factory=list)


class PaperProtocolSummary(BaseModel):
    """Optional MultiHop-RAG paper protocol comparison metrics (chunk-level stripped substring)."""

    model_config = ConfigDict(extra="forbid")

    protocol: str = PAPER_PROTOCOL_DEFAULT_SOURCE
    num_queries: int = 0
    mrr_at_10: float = 0.0
    map_at_10: float = 0.0
    hits_at_4: float = 0.0
    hits_at_10: float = 0.0


def normalize_whitespace(text: str) -> str:
    """Collapse internal whitespace runs to single spaces and strip outer whitespace."""
    return " ".join(text.split())


def strip_all_whitespace(text: str) -> str:
    """Remove all whitespace and newline characters (used by MultiHop-RAG paper protocol)."""
    return "".join(text.split())


def _partial_ratio_unit(needle: str, haystack: str) -> float:
    try:
        from rapidfuzz import fuzz
    except ImportError as exc:
        raise RuntimeError(
            "rapidfuzz is required for evidence-sentence diagnostics. Install the extra with: "
            "uv sync --project evaluation --extra knowledge-base-rag"
        ) from exc
    return float(fuzz.partial_ratio(needle, haystack)) / 100.0


def evaluate_evidence_diagnostics(
    questions: Sequence[EvalQuestion],
    traces_by_query: Mapping[str, RetrievalTrace],
    *,
    threshold: float = 0.85,
    algorithm: EvidenceAlgorithmName = "whitespace_normalized_partial_ratio",
    doc_id_map: Mapping[str, str] | None = None,
) -> EvidenceDiagnosticsSummary:
    """Evaluate three-class evidence-sentence presence on delivered ``retrieved_contexts``.

    Contract (RFC 3449 §5.2):
    - Matches strictly against ``trace.retrieved_contexts`` as delivered (never concatenates
      or rebuilds chunks on the evaluation side).
    - Counts each gold evidence sentence as ``exact`` (headline), ``fuzzy``
      (whitespace-normalized ``rapidfuzz.fuzz.partial_ratio >= threshold``), or ``missing``.
    - Answerable queries with empty delivered contexts score ``0.0`` and stay in the denominator.
    - Excludes ``has_answer == False`` queries and skips cleanly with ``evidence_coverage = 0.0``
      when no answerable question provides ``reference_contexts``.
    """
    answerable_questions = [q for q in questions if q.has_answer]
    questions_with_evidence = [q for q in answerable_questions if q.reference_contexts]
    answerable_count = len(answerable_questions)
    coverage = (len(questions_with_evidence) / answerable_count) if answerable_count else 0.0

    if not questions_with_evidence:
        return EvidenceDiagnosticsSummary(
            enabled=True,
            algorithm=algorithm,
            threshold=threshold,
            answerable_queries=answerable_count,
            queries_with_evidence=0,
            evidence_coverage=coverage,
        )

    total_sentences = 0
    total_exact = 0
    total_fuzzy = 0
    total_missing = 0
    macro_exact_sum = 0.0
    macro_fuzzy_sum = 0.0
    macro_missing_sum = 0.0
    full_exact_queries = 0
    empty_context_queries = 0
    doc_recalled_missing_ids: list[str] = []
    per_query_results: list[PerQueryEvidenceDiagnostics] = []

    for question in questions_with_evidence:
        trace = traces_by_query.get(question.query_id)
        raw_contexts = trace.retrieved_contexts if trace is not None else []
        norm_contexts = [norm for ctx in raw_contexts if (norm := normalize_whitespace(ctx))]
        empty_contexts = len(norm_contexts) == 0
        if empty_contexts:
            empty_context_queries += 1

        recalled_doc_ids = set(resolve_retrieved_doc_ids(trace, doc_id_map))
        gold_doc_set = set(question.reference_doc_ids)
        any_gold_recalled = bool(gold_doc_set and recalled_doc_ids.intersection(gold_doc_set))
        all_gold_recalled = bool(gold_doc_set and gold_doc_set.issubset(recalled_doc_ids))

        q_exact = 0
        q_fuzzy = 0
        q_missing = 0
        fact_results: list[EvidenceFactResult] = []

        for fact in question.reference_contexts:
            norm_fact = normalize_whitespace(fact)
            if empty_contexts or not norm_fact:
                classification: EvidenceMatchClass = "missing"
                best_similarity = 0.0
                q_missing += 1
            elif any(norm_fact in ctx for ctx in norm_contexts):
                classification = "exact"
                best_similarity = 1.0
                q_exact += 1
            else:
                best_similarity = max(_partial_ratio_unit(norm_fact, ctx) for ctx in norm_contexts)
                if best_similarity >= threshold:
                    classification = "fuzzy"
                    q_fuzzy += 1
                else:
                    classification = "missing"
                    q_missing += 1

            fact_results.append(
                EvidenceFactResult(
                    fact=fact,
                    classification=classification,
                    best_similarity=best_similarity,
                )
            )

        q_total = len(question.reference_contexts)
        q_exact_rate = q_exact / q_total
        q_fuzzy_rate = q_fuzzy / q_total
        q_missing_rate = q_missing / q_total

        total_sentences += q_total
        total_exact += q_exact
        total_fuzzy += q_fuzzy
        total_missing += q_missing
        macro_exact_sum += q_exact_rate
        macro_fuzzy_sum += q_fuzzy_rate
        macro_missing_sum += q_missing_rate
        if q_exact == q_total:
            full_exact_queries += 1

        doc_recalled_missing = any_gold_recalled and q_missing > 0
        if doc_recalled_missing:
            doc_recalled_missing_ids.append(question.query_id)

        per_query_results.append(
            PerQueryEvidenceDiagnostics(
                query_id=question.query_id,
                total_facts=q_total,
                exact_count=q_exact,
                fuzzy_count=q_fuzzy,
                missing_count=q_missing,
                exact_rate=q_exact_rate,
                fuzzy_rate=q_fuzzy_rate,
                missing_rate=q_missing_rate,
                empty_contexts=empty_contexts,
                any_gold_doc_recalled=any_gold_recalled,
                all_gold_docs_recalled=all_gold_recalled,
                doc_recalled_but_evidence_missing=doc_recalled_missing,
                facts=fact_results,
            )
        )

    num_ev_queries = len(questions_with_evidence)
    return EvidenceDiagnosticsSummary(
        enabled=True,
        algorithm=algorithm,
        threshold=threshold,
        answerable_queries=answerable_count,
        queries_with_evidence=num_ev_queries,
        evidence_coverage=coverage,
        total_evidence_sentences=total_sentences,
        exact_count=total_exact,
        fuzzy_count=total_fuzzy,
        missing_count=total_missing,
        exact_rate=(total_exact / total_sentences) if total_sentences else 0.0,
        fuzzy_rate=(total_fuzzy / total_sentences) if total_sentences else 0.0,
        missing_rate=(total_missing / total_sentences) if total_sentences else 0.0,
        macro_exact_rate=macro_exact_sum / num_ev_queries,
        macro_fuzzy_rate=macro_fuzzy_sum / num_ev_queries,
        macro_missing_rate=macro_missing_sum / num_ev_queries,
        full_exact_query_rate=full_exact_queries / num_ev_queries,
        empty_context_queries=empty_context_queries,
        doc_recalled_missing_query_ids=doc_recalled_missing_ids,
        per_query=per_query_results,
    )


def evaluate_paper_protocol(
    questions: Sequence[EvalQuestion],
    traces_by_query: Mapping[str, RetrievalTrace],
    *,
    protocol_source: str = PAPER_PROTOCOL_DEFAULT_SOURCE,
) -> PaperProtocolSummary:
    """Compute MultiHop-RAG paper-protocol comparison metrics on single retrieved chunks.

    Each gold ``fact`` and each retrieved chunk ``hit.text`` has all whitespace and
    newlines stripped. A chunk matches if a previously unseen gold fact appears as a
    contiguous substring within that single chunk. Computes chunk-rank ``MRR@10``,
    ``MAP@10``, ``Hits@4``, and ``Hits@10``.
    """
    questions_with_evidence = [q for q in questions if q.has_answer and q.reference_contexts]
    if not questions_with_evidence:
        return PaperProtocolSummary(protocol=protocol_source, num_queries=0)

    mrr_sum = 0.0
    map_sum = 0.0
    hits4_sum = 0.0
    hits10_sum = 0.0

    for question in questions_with_evidence:
        gold_facts = [stripped for fact in question.reference_contexts if (stripped := strip_all_whitespace(fact))]
        if not gold_facts:
            continue

        trace = traces_by_query.get(question.query_id)
        chunks = [strip_all_whitespace(hit.text) for hit in (trace.hits[:10] if trace is not None else [])]

        matched_indices: set[int] = set()
        first_hit_rank: int | None = None
        hit_within_4 = False
        relevant_ranks = 0
        ap_sum = 0.0

        for rank, chunk_text in enumerate(chunks, start=1):
            if not chunk_text:
                continue
            newly_matched = [
                idx for idx, fact in enumerate(gold_facts) if idx not in matched_indices and fact in chunk_text
            ]
            if newly_matched:
                matched_indices.update(newly_matched)
                if first_hit_rank is None:
                    first_hit_rank = rank
                if rank <= 4:
                    hit_within_4 = True
                relevant_ranks += 1
                ap_sum += relevant_ranks / rank

        if first_hit_rank is not None:
            mrr_sum += 1.0 / first_hit_rank
            hits10_sum += 1.0
        if hit_within_4:
            hits4_sum += 1.0
        map_sum += ap_sum / len(gold_facts)

    num_queries = len(questions_with_evidence)
    return PaperProtocolSummary(
        protocol=protocol_source,
        num_queries=num_queries,
        mrr_at_10=mrr_sum / num_queries,
        map_at_10=map_sum / num_queries,
        hits_at_4=hits4_sum / num_queries,
        hits_at_10=hits10_sum / num_queries,
    )
