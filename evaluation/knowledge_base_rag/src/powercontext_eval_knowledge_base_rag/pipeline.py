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

"""End-to-end ``prepare`` / ``run`` / chunk-inspection orchestration pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import queue
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from powercontext_eval_knowledge_base_rag.adapters.base import PreparedDataset, get_adapter, sha256_bytes
from powercontext_eval_knowledge_base_rag.client import ImportTimeoutError, KnowledgeBaseAPIError, KnowledgeBaseClient
from powercontext_eval_knowledge_base_rag.config import EvalConfig, ServerConfig
from powercontext_eval_knowledge_base_rag.models import (
    EvalQuestion,
    IngestFailure,
    IngestMappingEntry,
    RetrievalHit,
    RetrievalMode,
    RetrievalTrace,
    RunManifest,
    load_ingest_mappings_json,
    load_manifest_json,
    load_questions_jsonl,
    recover_traces_jsonl,
    write_manifest_json,
    write_questions_jsonl,
)


class CorpusIndexEntry(BaseModel):
    """On-disk index entry for one prepared corpus document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    relative_path: str = Field(min_length=1)
    title: str | None = None
    sha256: str = Field(min_length=1)
    byte_size: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunSummary(BaseModel):
    """Concise summary returned by ``run_evaluation``."""

    model_config = ConfigDict(extra="forbid")

    scope_id: str
    space_scope_id: str | None = None
    total_documents: int
    ingested_documents: int
    failed_documents: int
    total_traces: int
    chunk_stats: dict[str, Any] = Field(default_factory=dict)
    trace_path: str
    manifest_path: str


def _safe_corpus_path(corpus_root: Path, relative_path: str) -> Path:
    resolved_root = corpus_root.resolve()
    target = (resolved_root / relative_path).resolve()
    if resolved_root not in target.parents:
        raise ValueError(f"Unsafe relative_path outside corpus directory: {relative_path!r}")
    return target


def _write_corpus_index_jsonl(entries: Sequence[CorpusIndexEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry.model_dump(mode="json"), ensure_ascii=False))
            handle.write("\n")


def _load_corpus_index_jsonl(path: Path) -> list[CorpusIndexEntry]:
    entries: list[CorpusIndexEntry] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                entries.append(CorpusIndexEntry.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid corpus index entry at {path}:{line_no}: {exc}") from exc
    return entries


def _detect_git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    return commit or None


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = (len(sorted_values) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (idx - lo))


def _distribution_stats(values: Sequence[int | float]) -> dict[str, float]:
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


def _dataset_fingerprint(manifest: RunManifest, config: EvalConfig) -> str:
    payload = {
        "dataset_name": manifest.dataset_name,
        "dataset_sha256": manifest.dataset_sha256,
        "sampling": manifest.sampling,
        "chunking": config.knowledge_base.chunking.model_dump(mode="json")
        if config.knowledge_base.chunking is not None
        else None,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _corpus_entries_sha256(entries: Sequence[CorpusIndexEntry]) -> str:
    payload = [[entry.doc_id, entry.relative_path, entry.sha256] for entry in entries]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _questions_sha256(questions: Sequence[EvalQuestion]) -> str:
    payload = [[q.query_id, q.question, q.reference_doc_ids, q.reference_contexts, q.has_answer] for q in questions]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _build_resume_identity(
    *,
    dataset_fingerprint: str,
    corpus_sha256: str,
    questions_sha256: str,
    scope_id: str | None,
    chunking: Mapping[str, Any] | None,
    embedding_model: str | None,
    embedding_revision: str | None,
    retrieval: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "dataset_fingerprint": dataset_fingerprint,
        "corpus_sha256": corpus_sha256,
        "questions_sha256": questions_sha256,
        "scope_id": scope_id,
        "chunking": dict(chunking) if chunking is not None else None,
        "embedding_model": embedding_model,
        "embedding_revision": embedding_revision,
        "retrieval": dict(retrieval),
    }


def _resume_fingerprint(identity: Mapping[str, Any]) -> str:
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _collect_dict_mismatches(prefix: str, expected: Any, actual: Any) -> list[str]:
    if expected == actual:
        return []
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        mismatches: list[str] = []
        for key in sorted(set(expected.keys()) | set(actual.keys()), key=str):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            if key not in expected:
                mismatches.append(f"{child_prefix} (previous=<unset>, current={actual[key]!r})")
            elif key not in actual:
                mismatches.append(f"{child_prefix} (previous={expected[key]!r}, current=<unset>)")
            else:
                mismatches.extend(_collect_dict_mismatches(child_prefix, expected[key], actual[key]))
        return mismatches
    return [f"{prefix} (previous={expected!r}, current={actual!r})"]


def _validate_resume_manifest(
    manifest: RunManifest | None,
    *,
    expected_identity: Mapping[str, Any],
    total_documents: int,
    config: EvalConfig,
    stage: str,
) -> None:
    """Verify existing run manifest matches the current dataset and runtime configuration."""
    if manifest is None:
        raise ValueError(
            "Cannot --resume because manifest.json is missing; existing retrieval_trace.jsonl "
            "cannot be verified against the current run configuration."
        )

    mismatches: list[str] = []
    recorded = manifest.extra.get("resume_identity")

    if isinstance(recorded, Mapping):
        fields_to_check = ["dataset_fingerprint", "corpus_sha256", "questions_sha256", "retrieval"]
        if stage == "full" or expected_identity.get("scope_id") is not None:
            fields_to_check.append("scope_id")
        if stage == "full":
            fields_to_check.extend(["chunking", "embedding_model", "embedding_revision"])
        for field in fields_to_check:
            mismatches.extend(_collect_dict_mismatches(field, recorded.get(field), expected_identity.get(field)))
    else:
        # Legacy manifest without resume_identity: require verifiable run metadata rather than
        # blindly skipping traces against a prepare-only or mismatched manifest.
        has_run_provenance = bool(manifest.chunking) or bool(manifest.extra.get("scope_id"))
        if not has_run_provenance:
            raise ValueError(
                "Cannot --resume because manifest.json lacks previous run provenance "
                "(resume_identity / scope_id / chunking). Re-run without --resume to avoid "
                "mixing incompatible retrieval traces."
            )
        if manifest.total_documents is not None and manifest.total_documents != total_documents:
            mismatches.append(f"total_documents (previous={manifest.total_documents!r}, current={total_documents!r})")
        mismatches.extend(_collect_dict_mismatches("retrieval", manifest.retrieval, expected_identity["retrieval"]))
        recorded_scope = manifest.extra.get("scope_id")
        if expected_identity.get("scope_id") is not None and recorded_scope is not None:
            mismatches.extend(_collect_dict_mismatches("scope_id", recorded_scope, expected_identity["scope_id"]))
        if stage == "preflight":
            chunking_override = config.knowledge_base.chunking
            if chunking_override is not None and manifest.chunking:
                if (
                    chunking_override.max_chars is not None
                    and manifest.chunking.get("max_chars") != chunking_override.max_chars
                ):
                    mismatches.append(
                        f"chunking.max_chars (previous={manifest.chunking.get('max_chars')!r}, "
                        f"current={chunking_override.max_chars!r})"
                    )
                if (
                    chunking_override.overlap is not None
                    and manifest.chunking.get("overlap") != chunking_override.overlap
                ):
                    mismatches.append(
                        f"chunking.overlap (previous={manifest.chunking.get('overlap')!r}, "
                        f"current={chunking_override.overlap!r})"
                    )
        else:
            mismatches.extend(_collect_dict_mismatches("chunking", manifest.chunking, expected_identity["chunking"]))
            if manifest.embedding_model is not None or expected_identity.get("embedding_model") is not None:
                mismatches.extend(
                    _collect_dict_mismatches(
                        "embedding_model", manifest.embedding_model, expected_identity.get("embedding_model")
                    )
                )
            if manifest.embedding_revision is not None or expected_identity.get("embedding_revision") is not None:
                mismatches.extend(
                    _collect_dict_mismatches(
                        "embedding_revision",
                        manifest.embedding_revision,
                        expected_identity.get("embedding_revision"),
                    )
                )

    if mismatches:
        details = "; ".join(mismatches)
        raise ValueError(
            f"Cannot --resume because existing retrieval traces do not match the current run "
            f"configuration ({details}). Re-run without --resume or use a fresh --work-dir."
        )


def prepare_dataset(
    config: EvalConfig,
    work_dir: Path,
    *,
    source_dir: Path | None = None,
) -> PreparedDataset:
    """Download/validate/normalize a dataset and persist corpus, questions, and manifest."""
    work_dir.mkdir(parents=True, exist_ok=True)
    adapter = get_adapter(config.dataset.adapter)
    prepared = adapter.prepare(config.dataset, work_dir=work_dir, source_dir=source_dir)

    corpus_root = work_dir / "corpus"
    corpus_root.mkdir(parents=True, exist_ok=True)

    index_entries: list[CorpusIndexEntry] = []
    for doc in prepared.documents:
        out_path = _safe_corpus_path(corpus_root, doc.relative_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(doc.content_bytes)
        index_entries.append(
            CorpusIndexEntry(
                doc_id=doc.doc_id,
                relative_path=doc.relative_path,
                title=doc.title,
                sha256=sha256_bytes(doc.content_bytes),
                byte_size=len(doc.content_bytes),
                metadata=dict(doc.metadata),
            )
        )

    _write_corpus_index_jsonl(index_entries, work_dir / "corpus_index.jsonl")
    write_questions_jsonl(prepared.questions, work_dir / "questions.jsonl")

    manifest = RunManifest(
        git_commit=_detect_git_commit(),
        dataset_name=prepared.dataset_name,
        dataset_version=prepared.dataset_version,
        dataset_sha256=dict(prepared.dataset_sha256),
        dataset_license=prepared.dataset_license,
        sampling=dict(prepared.sampling),
        total_documents=len(prepared.documents),
        retrieval=config.retrieval.model_dump(mode="json"),
    )
    write_manifest_json(manifest, work_dir / "manifest.json")
    return prepared


def _extract_hit_document_id(raw_hit: Mapping[str, Any]) -> str | None:
    doc_ref = raw_hit.get("document")
    if isinstance(doc_ref, Mapping):
        artifact_id = doc_ref.get("artifact_id")
        if artifact_id:
            return str(artifact_id)
    doc_id = raw_hit.get("document_id")
    return str(doc_id) if doc_id else None


def _build_hit_delivered_context(raw_hit: Mapping[str, Any]) -> str:
    """Assemble one hit's delivered context verbatim from ``POST /retrieve`` payload fields."""
    segments: list[str] = []
    seen_chunk_ids: set[str] = set()

    primary_chunk_id = raw_hit.get("chunk_id")
    primary_text = str(raw_hit.get("text") or "")
    if primary_text:
        segments.append(primary_text)
        if primary_chunk_id:
            seen_chunk_ids.add(str(primary_chunk_id))

    # Same-section expansion (`expand_section=True`).
    expanded_chunks = raw_hit.get("expanded_chunks")
    if isinstance(expanded_chunks, list):
        for chunk in expanded_chunks:
            if not isinstance(chunk, Mapping):
                continue
            cid = str(chunk.get("chunk_id") or "")
            text = str(chunk.get("text") or "")
            if text and (not cid or cid not in seen_chunk_ids):
                segments.append(text)
                if cid:
                    seen_chunk_ids.add(cid)

    # Same-document match expansion (`expand_document=True`).
    doc_matches = raw_hit.get("document_matches")
    if isinstance(doc_matches, list):
        for match in doc_matches:
            if not isinstance(match, Mapping):
                continue
            cid = str(match.get("chunk_id") or "")
            text = str(match.get("text") or "")
            if text and (not cid or cid not in seen_chunk_ids):
                segments.append(text)
                if cid:
                    seen_chunk_ids.add(cid)

    # Bounded link expansion (`expand_links`).
    related_links = raw_hit.get("related_links")
    if isinstance(related_links, list):
        for link in related_links:
            if not isinstance(link, Mapping):
                continue
            snippet = str(link.get("snippet") or link.get("text") or "").strip()
            if snippet:
                segments.append(snippet)

    return "\n\n".join(segments)


def assemble_delivered_contexts(
    raw_hits: Sequence[Mapping[str, Any]],
    *,
    doc_id_map: Mapping[str, str],
    context_max_chars: int | None = None,
) -> tuple[list[RetrievalHit], list[str], list[str]]:
    """Convert raw ``/retrieve`` hits into trace hits, deduplicated doc IDs, and delivered contexts."""
    parsed_hits: list[RetrievalHit] = []
    deduped_doc_ids: list[str] = []
    seen_doc_ids: set[str] = set()
    delivered_contexts: list[str] = []
    remaining_chars = context_max_chars

    for raw_hit in raw_hits:
        server_doc_id = _extract_hit_document_id(raw_hit)
        rel_path = str(raw_hit["relative_path"]) if raw_hit.get("relative_path") else None
        logical_doc_id: str | None = None
        if server_doc_id and server_doc_id in doc_id_map:
            logical_doc_id = doc_id_map[server_doc_id]
        elif rel_path and rel_path in doc_id_map:
            logical_doc_id = doc_id_map[rel_path]
        elif raw_hit.get("doc_id"):
            logical_doc_id = str(raw_hit["doc_id"])
        elif server_doc_id:
            logical_doc_id = server_doc_id
        elif rel_path:
            logical_doc_id = rel_path

        if logical_doc_id and logical_doc_id not in seen_doc_ids:
            seen_doc_ids.add(logical_doc_id)
            deduped_doc_ids.append(logical_doc_id)

        delivered = _build_hit_delivered_context(raw_hit)
        kept_delivered: str | None = None
        if delivered:
            if remaining_chars is None:
                kept_delivered = delivered
                delivered_contexts.append(delivered)
            elif remaining_chars > 0:
                clipped = delivered[:remaining_chars]
                kept_delivered = clipped
                delivered_contexts.append(clipped)
                remaining_chars -= len(clipped)

        raw_score = raw_hit.get("score")
        parsed_hits.append(
            RetrievalHit(
                chunk_id=str(raw_hit["chunk_id"]) if raw_hit.get("chunk_id") else None,
                document_id=server_doc_id,
                doc_id=logical_doc_id,
                relative_path=rel_path,
                score=float(raw_score) if raw_score is not None else None,
                text=str(raw_hit.get("text") or ""),
                delivered_context=kept_delivered,
                source_locator=dict(raw_hit["source_locator"])
                if isinstance(raw_hit.get("source_locator"), Mapping)
                else None,
                metadata={
                    "heading_path": raw_hit.get("heading_path"),
                    "section_key": raw_hit.get("section_key"),
                    "match_reasons": raw_hit.get("match_reasons"),
                },
            )
        )

    return parsed_hits, deduped_doc_ids, delivered_contexts


def inspect_chunk_distribution(
    client: KnowledgeBaseClient,
    scope_id: str,
    mappings: Sequence[IngestMappingEntry],
    *,
    sample_limit: int = 20,
) -> dict[str, Any]:
    """Inspect server-side chunk counts and lengths via read-only ``GET .../chunks`` API."""
    completed = [
        entry
        for entry in mappings
        if entry.status == "completed" and entry.document_id and entry.published_revision is not None
    ]
    selected = completed[: max(0, sample_limit)]
    if not selected:
        return {"docs_inspected": 0, "total_chunks": 0}

    chunks_per_doc: list[int] = []
    chunk_char_lengths: list[int] = []

    for entry in selected:
        assert entry.document_id is not None
        assert entry.published_revision is not None
        offset = 0
        chunk_ids: list[str] = []
        total_for_doc = 0
        while True:
            page = client.list_chunks(
                scope_id,
                entry.document_id,
                entry.published_revision,
                offset=offset,
                limit=100,
            )
            items = page.get("items") or []
            total_for_doc = int(page.get("total", len(items)))
            for item in items:
                if isinstance(item, Mapping) and item.get("chunk_id"):
                    chunk_ids.append(str(item["chunk_id"]))
            next_offset = page.get("next_offset")
            if next_offset is None:
                break
            offset = int(next_offset)

        chunks_per_doc.append(total_for_doc)
        if chunk_ids:
            detailed = client.batch_get_chunks(scope_id, entry.document_id, entry.published_revision, chunk_ids)
            for chunk in detailed:
                text = str(chunk.get("text") or "")
                chunk_char_lengths.append(len(text))

    return {
        "docs_inspected": len(selected),
        "total_ingested_docs": len(completed),
        "total_chunks": sum(chunks_per_doc),
        "chunks_per_doc": _distribution_stats(chunks_per_doc),
        "chunk_char_length": _distribution_stats(chunk_char_lengths),
    }


def _extract_embedding_metadata(settings_payload: Mapping[str, Any]) -> tuple[str | None, str | None]:
    value = settings_payload.get("value")
    if not isinstance(value, Mapping):
        return None, None
    profile = value.get("embedding_profile")
    if isinstance(profile, Mapping):
        model = profile.get("model") or profile.get("model_name") or profile.get("name")
        revision = profile.get("revision") or profile.get("model_revision")
        return (str(model) if model else None, str(revision) if revision else None)
    if isinstance(profile, str) and profile:
        return profile, None
    return None, None


def _ingest_corpus_batched(
    client: KnowledgeBaseClient,
    scope_id: str,
    corpus_entries: Sequence[CorpusIndexEntry],
    *,
    corpus_root: Path,
    fingerprint: str,
    upload_batch_size: int,
    poll_interval_seconds: float,
    import_timeout_seconds: float,
    resume_mappings: Mapping[str, IngestMappingEntry] | None = None,
    checkpoint_callback: Any | None = None,
) -> tuple[list[IngestMappingEntry], list[IngestFailure], dict[str, str], set[int]]:
    """Upload documents in batches, checkpointing completed imports as they finish."""
    batch_size = max(1, upload_batch_size)
    outcomes: dict[str, IngestMappingEntry | IngestFailure] = {}
    reusable = resume_mappings or {}

    def persist() -> None:
        if checkpoint_callback is not None:
            checkpoint_callback(_materialize_ingest_outcomes(outcomes, corpus_entries))

    for entry in corpus_entries:
        mapping = reusable.get(entry.doc_id)
        if (
            mapping is not None
            and mapping.relative_path == entry.relative_path
            and mapping.status == "completed"
            and mapping.document_id
            and mapping.request_id
            and mapping.published_revision is not None
        ):
            outcomes[entry.doc_id] = mapping

    for start in range(0, len(corpus_entries), batch_size):
        batch = corpus_entries[start : start + batch_size]
        pending: list[tuple[CorpusIndexEntry, str, str, float]] = []

        for entry in batch:
            if entry.doc_id in outcomes:
                continue
            file_path = _safe_corpus_path(corpus_root, entry.relative_path)
            content_bytes = file_path.read_bytes()
            idem_key = hashlib.sha256(f"{fingerprint}:{entry.doc_id}".encode()).hexdigest()[:64]
            try:
                uploaded = client.upload_document(
                    scope_id,
                    relative_path=entry.relative_path,
                    content_bytes=content_bytes,
                    idempotency_key=idem_key,
                )
                request_id = str(uploaded["request_id"])
                uploaded_doc_id = str(uploaded.get("document_id") or "")
                deadline = time.monotonic() + import_timeout_seconds
                pending.append((entry, request_id, uploaded_doc_id, deadline))
            except (KnowledgeBaseAPIError, ValueError) as exc:
                outcomes[entry.doc_id] = IngestFailure(
                    doc_id=entry.doc_id,
                    relative_path=entry.relative_path,
                    request_id=None,
                    error=str(exc),
                )
                persist()

        while pending:
            next_pending: list[tuple[CorpusIndexEntry, str, str, float]] = []
            for entry, request_id, uploaded_doc_id, deadline in pending:
                try:
                    status = client.get_import_status(scope_id, request_id)
                except (KnowledgeBaseAPIError, ValueError) as exc:
                    outcomes[entry.doc_id] = IngestFailure(
                        doc_id=entry.doc_id,
                        relative_path=entry.relative_path,
                        request_id=request_id,
                        error=str(exc),
                    )
                    persist()
                    continue

                state = str(status.get("state") or "")
                document_id = str(status.get("document_id") or uploaded_doc_id)
                if state == "completed":
                    published_rev = status.get("published_revision")
                    rev_int = int(published_rev) if published_rev is not None else None
                    outcomes[entry.doc_id] = IngestMappingEntry(
                        doc_id=entry.doc_id,
                        relative_path=entry.relative_path,
                        document_id=document_id or None,
                        request_id=request_id,
                        published_revision=rev_int,
                        status="completed",
                    )
                    persist()
                elif state == "failed":
                    error_msg = str(status.get("error") or f"import ended in state={state!r}")
                    outcomes[entry.doc_id] = IngestFailure(
                        doc_id=entry.doc_id,
                        relative_path=entry.relative_path,
                        request_id=request_id,
                        error=error_msg,
                    )
                    persist()
                elif time.monotonic() >= deadline:
                    timeout_err = ImportTimeoutError(
                        f"Import request {request_id!r} in scope {scope_id!r} timed out after "
                        f"{import_timeout_seconds:.1f}s (last state={state!r})."
                    )
                    outcomes[entry.doc_id] = IngestFailure(
                        doc_id=entry.doc_id,
                        relative_path=entry.relative_path,
                        request_id=request_id,
                        error=str(timeout_err),
                    )
                    persist()
                else:
                    next_pending.append((entry, request_id, uploaded_doc_id, deadline))
            pending = next_pending
            if pending:
                time.sleep(max(0.01, poll_interval_seconds))

    mappings, ingest_failures, doc_id_map, published_revisions = _materialize_ingest_outcomes(outcomes, corpus_entries)
    return mappings, ingest_failures, doc_id_map, published_revisions


def _materialize_ingest_outcomes(
    outcomes: Mapping[str, IngestMappingEntry | IngestFailure],
    corpus_entries: Sequence[CorpusIndexEntry],
) -> tuple[list[IngestMappingEntry], list[IngestFailure], dict[str, str], set[int]]:
    mappings: list[IngestMappingEntry] = []
    ingest_failures: list[IngestFailure] = []
    doc_id_map: dict[str, str] = {}
    published_revisions: set[int] = set()

    for entry in corpus_entries:
        outcome = outcomes.get(entry.doc_id)
        if outcome is None:
            continue
        if isinstance(outcome, IngestMappingEntry):
            mappings.append(outcome)
            if outcome.published_revision is not None:
                published_revisions.add(outcome.published_revision)
            if outcome.document_id:
                doc_id_map[outcome.document_id] = entry.doc_id
            doc_id_map[entry.relative_path] = entry.doc_id
        else:
            ingest_failures.append(outcome)

    return mappings, ingest_failures, doc_id_map, published_revisions


def _execute_single_retrieve(
    client: KnowledgeBaseClient,
    scope_id: str,
    *,
    question: EvalQuestion,
    mode: RetrievalMode,
    top_k: int,
    config: EvalConfig,
    doc_id_map: Mapping[str, str],
    failed_doc_ids: set[str],
) -> RetrievalTrace:
    retrieval_cfg = config.retrieval
    t0 = time.perf_counter()
    response = client.retrieve(
        scope_id,
        query=question.question,
        mode=mode,
        limit=top_k,
        expand_document=retrieval_cfg.expand_document,
        expand_section=retrieval_cfg.expand_section,
        expand_links=retrieval_cfg.expand_links,
        include_outline=retrieval_cfg.include_outline,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    raw_hits = response.get("hits") or []
    parsed_hits, retrieved_ids, delivered_contexts = assemble_delivered_contexts(
        raw_hits,
        doc_id_map=doc_id_map,
        context_max_chars=retrieval_cfg.context_max_chars,
    )
    gold_ingested = not any(doc_id in failed_doc_ids for doc_id in question.reference_doc_ids)
    return RetrievalTrace(
        query_id=question.query_id,
        mode=mode,
        top_k=top_k,
        latency_ms=round(latency_ms, 3),
        hits=parsed_hits,
        retrieved_context_ids=retrieved_ids,
        retrieved_contexts=delivered_contexts,
        gold_docs_ingested=gold_ingested,
    )


def _run_retrieval_tasks(
    config: EvalConfig,
    scope_id: str,
    pending_tasks: Sequence[tuple[RetrievalMode, int, EvalQuestion]],
    *,
    trace_path: Path,
    append_mode: bool,
    doc_id_map: Mapping[str, str],
    failed_doc_ids: set[str],
    primary_client: KnowledgeBaseClient,
    owns_primary_client: bool,
    retrieve_workers: int,
    retrieve_base_urls: Sequence[str] | None,
) -> tuple[int, int, int]:
    """Execute pending retrieval tasks sequentially or across concurrent worker clients."""
    endpoint_urls = (
        [
            ServerConfig(
                base_url=url,
                api_prefix=config.server.api_prefix,
                api_key_env=config.server.api_key_env,
                timeout_seconds=config.server.timeout_seconds,
            ).base_url
            for url in retrieve_base_urls
        ]
        if retrieve_base_urls
        else [config.server.base_url]
    )
    effective_workers = max(1, retrieve_workers)
    if len(endpoint_urls) > 1 and retrieve_workers == 1:
        effective_workers = len(endpoint_urls)

    file_mode = "a" if append_mode else "w"
    if not pending_tasks:
        if not append_mode:
            trace_path.write_text("", encoding="utf-8")
        return 0, effective_workers, len(endpoint_urls)

    written_count = 0
    if effective_workers == 1 and len(endpoint_urls) == 1 and endpoint_urls[0] == config.server.base_url:
        with trace_path.open(file_mode, encoding="utf-8") as trace_handle:
            for mode, top_k, question in pending_tasks:
                trace = _execute_single_retrieve(
                    primary_client,
                    scope_id,
                    question=question,
                    mode=mode,
                    top_k=top_k,
                    config=config,
                    doc_id_map=doc_id_map,
                    failed_doc_ids=failed_doc_ids,
                )
                trace_handle.write(f"{json.dumps(trace.model_dump(mode='json'), ensure_ascii=False)}\n")
                trace_handle.flush()
                written_count += 1
        return written_count, effective_workers, len(endpoint_urls)

    worker_clients: list[KnowledgeBaseClient] = []
    client_pool: queue.Queue[KnowledgeBaseClient] = queue.Queue()
    try:
        if owns_primary_client:
            for idx in range(effective_workers):
                url = endpoint_urls[idx % len(endpoint_urls)]
                shard_cfg = ServerConfig(
                    base_url=url,
                    api_prefix=config.server.api_prefix,
                    api_key_env=config.server.api_key_env,
                    timeout_seconds=config.server.timeout_seconds,
                )
                worker_client = KnowledgeBaseClient(shard_cfg)
                worker_clients.append(worker_client)
                client_pool.put(worker_client)
        else:
            for _ in range(effective_workers):
                client_pool.put(primary_client)

        write_lock = threading.Lock()

        def _worker(task: tuple[RetrievalMode, int, EvalQuestion]) -> RetrievalTrace:
            mode, top_k, question = task
            worker_client = client_pool.get()
            try:
                return _execute_single_retrieve(
                    worker_client,
                    scope_id,
                    question=question,
                    mode=mode,
                    top_k=top_k,
                    config=config,
                    doc_id_map=doc_id_map,
                    failed_doc_ids=failed_doc_ids,
                )
            finally:
                client_pool.put(worker_client)

        with (
            trace_path.open(file_mode, encoding="utf-8") as trace_handle,
            ThreadPoolExecutor(max_workers=effective_workers) as pool,
        ):
            futures = [pool.submit(_worker, task) for task in pending_tasks]
            for future in as_completed(futures):
                trace = future.result()
                line = f"{json.dumps(trace.model_dump(mode='json'), ensure_ascii=False)}\n"
                with write_lock:
                    trace_handle.write(line)
                    trace_handle.flush()
                    written_count += 1
        return written_count, effective_workers, len(endpoint_urls)
    finally:
        for worker_client in worker_clients:
            worker_client.close()


def run_evaluation(
    config: EvalConfig,
    work_dir: Path,
    *,
    client: KnowledgeBaseClient | None = None,
    scope_id: str | None = None,
    kb_title: str | None = None,
    inspect_chunks_sample: int = 20,
    upload_batch_size: int = 20,
    poll_interval_seconds: float = 0.5,
    import_timeout_seconds: float = 180.0,
    retrieve_workers: int = 1,
    retrieve_base_urls: Sequence[str] | None = None,
    resume: bool = False,
) -> RunSummary:
    """Ingest prepared corpus into Knowledge Base via HTTP and stream ``retrieval_trace.jsonl``."""
    corpus_index_path = work_dir / "corpus_index.jsonl"
    questions_path = work_dir / "questions.jsonl"
    manifest_path = work_dir / "manifest.json"
    if not corpus_index_path.is_file() or not questions_path.is_file():
        raise FileNotFoundError(f"Prepared corpus/questions not found in {work_dir}. Run `kb-rag-eval prepare` first.")

    corpus_entries = _load_corpus_index_jsonl(corpus_index_path)
    questions = load_questions_jsonl(questions_path)
    has_existing_manifest = manifest_path.is_file()
    existing_manifest = load_manifest_json(manifest_path) if has_existing_manifest else None
    manifest = (
        existing_manifest.model_copy(deep=True)
        if existing_manifest is not None
        else RunManifest(
            dataset_name=config.dataset.adapter,
            total_documents=len(corpus_entries),
        )
    )

    fingerprint = _dataset_fingerprint(manifest, config)
    corpus_sha256 = _corpus_entries_sha256(corpus_entries)
    questions_sha256 = _questions_sha256(questions)
    current_retrieval = config.retrieval.model_dump(mode="json")
    trace_path = work_dir / "retrieval_trace.jsonl"
    has_existing_trace_data = trace_path.is_file() and trace_path.stat().st_size > 0
    mapping_path = work_dir / "doc_id_map.json"
    has_existing_mapping_data = resume and mapping_path.is_file()

    if resume and (has_existing_trace_data or has_existing_mapping_data):
        preflight_identity = _build_resume_identity(
            dataset_fingerprint=fingerprint,
            corpus_sha256=corpus_sha256,
            questions_sha256=questions_sha256,
            scope_id=scope_id,
            chunking=None,
            embedding_model=None,
            embedding_revision=None,
            retrieval=current_retrieval,
        )
        _validate_resume_manifest(
            existing_manifest,
            expected_identity=preflight_identity,
            total_documents=len(corpus_entries),
            config=config,
            stage="preflight",
        )

    corpus_root = work_dir / "corpus"

    owns_client = client is None
    active_client = client if client is not None else KnowledgeBaseClient(config.server)
    try:
        space_scope_id: str | None = None
        active_scope_id = scope_id
        existing_mappings: dict[str, IngestMappingEntry] = {}
        if has_existing_mapping_data:
            existing_mappings = {item.doc_id: item for item in load_ingest_mappings_json(mapping_path)}
            recorded_scope = existing_manifest.extra.get("scope_id") if existing_manifest is not None else None
            if active_scope_id is None and recorded_scope:
                active_scope_id = str(recorded_scope)
            elif active_scope_id is None and existing_mappings:
                raise ValueError(
                    "Cannot --resume ingestion because the checkpoint has no recorded scope_id; "
                    "pass --scope-id explicitly or start a fresh work directory."
                )
        if active_scope_id is None:
            default_space = active_client.get_default_space()
            if default_space.get("available", True) and default_space.get("space_scope_id"):
                space_scope_id = str(default_space["space_scope_id"])
            else:
                created_space = active_client.create_space(
                    title="kb-rag-eval",
                    idempotency_key=f"kb-rag-eval-space-{fingerprint[:24]}",
                )
                space_scope_id = str(created_space["space_scope_id"])
            kb = active_client.create_knowledge_base(
                title=kb_title or f"kb-rag-eval-{config.dataset.adapter}-{fingerprint[:8]}",
                space_scope_id=space_scope_id,
                idempotency_key=f"kb-rag-eval-{fingerprint[:32]}",
            )
            active_scope_id = str(kb["scope_id"])

        chunking_override = config.knowledge_base.chunking
        if chunking_override is not None and (
            chunking_override.max_chars is not None or chunking_override.overlap is not None
        ):
            settings_row = active_client.update_chunking(
                active_scope_id,
                max_chars=chunking_override.max_chars,
                overlap=chunking_override.overlap,
            )
        else:
            settings_row = active_client.get_settings(active_scope_id)

        if space_scope_id is None and settings_row.get("space_scope_id"):
            space_scope_id = str(settings_row["space_scope_id"])

        effective_chunking = dict(settings_row.get("value", {}).get("chunking", {}))
        settings_version = settings_row.get("version")
        if settings_version is not None:
            effective_chunking["settings_version"] = int(settings_version)
        emb_model, emb_rev = _extract_embedding_metadata(settings_row)

        resume_identity = _build_resume_identity(
            dataset_fingerprint=fingerprint,
            corpus_sha256=corpus_sha256,
            questions_sha256=questions_sha256,
            scope_id=active_scope_id,
            chunking=effective_chunking,
            embedding_model=emb_model,
            embedding_revision=emb_rev,
            retrieval=current_retrieval,
        )
        resume_fp = _resume_fingerprint(resume_identity)

        if resume and (has_existing_trace_data or has_existing_mapping_data):
            _validate_resume_manifest(
                existing_manifest,
                expected_identity=resume_identity,
                total_documents=len(corpus_entries),
                config=config,
                stage="full",
            )

        manifest.git_commit = manifest.git_commit or _detect_git_commit()
        manifest.chunking = effective_chunking
        manifest.retrieval = current_retrieval
        manifest.total_documents = len(corpus_entries)
        if emb_model:
            manifest.embedding_model = emb_model
        if emb_rev:
            manifest.embedding_revision = emb_rev
        manifest.extra["scope_id"] = active_scope_id
        manifest.extra["upload_batch_size"] = max(1, upload_batch_size)
        manifest.extra["resume_identity"] = resume_identity
        manifest.extra["resume_fingerprint"] = resume_fp
        if space_scope_id:
            manifest.extra["space_scope_id"] = space_scope_id
        write_manifest_json(manifest, manifest_path)

        def persist_ingest_checkpoint(
            state: tuple[list[IngestMappingEntry], list[IngestFailure], dict[str, str], set[int]],
        ) -> None:
            checkpoint_mappings, checkpoint_failures, _, _ = state
            temporary_mapping = mapping_path.with_suffix(".json.tmp")
            temporary_failures = (work_dir / "ingest_failures.json").with_suffix(".json.tmp")
            temporary_mapping.write_text(
                json.dumps([item.model_dump(mode="json") for item in checkpoint_mappings], ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            temporary_failures.write_text(
                json.dumps([item.model_dump(mode="json") for item in checkpoint_failures], ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            temporary_mapping.replace(mapping_path)
            temporary_failures.replace(work_dir / "ingest_failures.json")

        mappings, ingest_failures, doc_id_map, published_revisions = _ingest_corpus_batched(
            active_client,
            active_scope_id,
            corpus_entries,
            corpus_root=corpus_root,
            fingerprint=fingerprint,
            upload_batch_size=upload_batch_size,
            poll_interval_seconds=poll_interval_seconds,
            import_timeout_seconds=import_timeout_seconds,
            resume_mappings=existing_mappings,
            checkpoint_callback=persist_ingest_checkpoint,
        )

        # Persist mapping and ingest failures immediately after upload phase.
        (work_dir / "doc_id_map.json").write_text(
            json.dumps([m.model_dump(mode="json") for m in mappings], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (work_dir / "ingest_failures.json").write_text(
            json.dumps([f.model_dump(mode="json") for f in ingest_failures], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        chunk_stats: dict[str, Any] = {}
        if inspect_chunks_sample > 0 and mappings:
            chunk_stats = inspect_chunk_distribution(
                active_client,
                active_scope_id,
                mappings,
                sample_limit=inspect_chunks_sample,
            )
            (work_dir / "chunk_stats.json").write_text(
                json.dumps(chunk_stats, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        failed_doc_ids = {f.doc_id for f in ingest_failures}
        retrieval_cfg = config.retrieval
        trace_path.parent.mkdir(parents=True, exist_ok=True)

        completed_keys: set[tuple[str, str, int]] = set()
        if resume and has_existing_trace_data:
            recovered_traces, _ = recover_traces_jsonl(trace_path)
            for existing_trace in recovered_traces:
                completed_keys.add((existing_trace.query_id, existing_trace.mode, existing_trace.top_k))

        manifest.published_revisions = sorted(published_revisions)
        if chunk_stats:
            manifest.extra["chunk_stats"] = chunk_stats
        write_manifest_json(manifest, manifest_path)

        pending_tasks: list[tuple[RetrievalMode, int, EvalQuestion]] = [
            (mode, top_k, question)
            for mode in retrieval_cfg.modes
            for top_k in retrieval_cfg.top_k
            for question in questions
            if (question.query_id, mode, top_k) not in completed_keys
        ]

        written_count, effective_workers, endpoint_count = _run_retrieval_tasks(
            config,
            active_scope_id,
            pending_tasks,
            trace_path=trace_path,
            append_mode=bool(resume and completed_keys),
            doc_id_map=doc_id_map,
            failed_doc_ids=failed_doc_ids,
            primary_client=active_client,
            owns_primary_client=owns_client,
            retrieve_workers=retrieve_workers,
            retrieve_base_urls=retrieve_base_urls,
        )

        total_traces = len(completed_keys) + written_count

        manifest.extra["retrieve_workers"] = effective_workers
        manifest.extra["retrieve_endpoints"] = endpoint_count
        write_manifest_json(manifest, manifest_path)

        return RunSummary(
            scope_id=active_scope_id,
            space_scope_id=space_scope_id,
            total_documents=len(corpus_entries),
            ingested_documents=len(mappings),
            failed_documents=len(ingest_failures),
            total_traces=total_traces,
            chunk_stats=chunk_stats,
            trace_path=str(trace_path),
            manifest_path=str(manifest_path),
        )
    finally:
        if owns_client:
            active_client.close()
