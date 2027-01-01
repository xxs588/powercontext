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

"""Shared data contracts and JSON/JSONL IO helpers for Knowledge Base RAG evaluation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

REPORT_SCHEMA = "powercontext.kb-rag-eval-report/v1"
TRACE_SCHEMA = "powercontext.kb-rag-eval-trace/v1"
GENERATION_TRACE_SCHEMA = "powercontext.kb-rag-eval-generation-trace/v1"
RAGAS_TRACE_SCHEMA = "powercontext.kb-rag-eval-ragas-trace/v1"

RetrievalMode = Literal["fts", "vector", "hybrid"]
RagasSliceName = Literal["answerable", "unanswerable"]
_ModelT = TypeVar("_ModelT", bound=BaseModel)

_FORBIDDEN_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "bearer_token",
        "access_token",
        "refresh_token",
        "secret",
        "secret_key",
        "password",
        "private_key",
    }
)


def _assert_no_secret_keys(value: Any, *, path: str = "") -> None:
    """Reject secret-bearing keys anywhere in manifest dictionaries."""
    if isinstance(value, dict):
        for key, item in value.items():
            key_str = str(key)
            normalized = key_str.strip().lower().replace("-", "_")
            current_path = f"{path}.{key_str}" if path else key_str
            if normalized in _FORBIDDEN_SECRET_KEYS:
                raise ValueError(f"Secret field {current_path!r} must never be persisted in evaluation artifacts.")
            _assert_no_secret_keys(item, path=current_path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_secret_keys(item, path=f"{path}[{index}]")


class CorpusDocument(BaseModel):
    """Normalized corpus document produced by a DatasetAdapter."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    relative_path: str = Field(min_length=1)
    content_bytes: bytes
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalQuestion(BaseModel):
    """Normalized evaluation query with gold document and optional evidence annotations."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_doc_ids: list[str] = Field(default_factory=list)
    reference_contexts: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    has_answer: bool = True
    question_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def relevance_grades(self) -> dict[str, int]:
        """Return per-document integer relevance grades for this query.

        Graded datasets may specify ``metadata["relevance_grades"]`` as a
        ``{doc_id: int_grade}`` mapping; otherwise each ``reference_doc_ids`` entry
        receives binary relevance ``1``.
        """
        raw_grades = self.metadata.get("relevance_grades")
        grades: dict[str, int] = {}
        if isinstance(raw_grades, dict):
            for doc_id, raw_grade in raw_grades.items():
                grade = int(raw_grade)
                if grade > 0:
                    grades[str(doc_id)] = grade
        for doc_id in self.reference_doc_ids:
            grades.setdefault(doc_id, 1)
        return grades


class RetrievalHit(BaseModel):
    """Single hit returned by production ``POST /retrieve``."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str | None = None
    document_id: str | None = None
    doc_id: str | None = None
    relative_path: str | None = None
    score: float | None = None
    text: str = ""
    delivered_context: str | None = None
    source_locator: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalTrace(BaseModel):
    """One recorded ``(query_id, mode, top_k)`` retrieval trace line."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=TRACE_SCHEMA)
    query_id: str = Field(min_length=1)
    mode: RetrievalMode
    top_k: int = Field(ge=1)
    latency_ms: float | None = Field(default=None, ge=0.0)
    hits: list[RetrievalHit] = Field(default_factory=list)
    retrieved_context_ids: list[str] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    gold_docs_ingested: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenerationTrace(BaseModel):
    """One recorded ``(query_id, mode, top_k)`` fixed external LLM answer trace line."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=GENERATION_TRACE_SCHEMA)
    query_id: str = Field(min_length=1)
    mode: RetrievalMode
    top_k: int = Field(ge=1)
    source_top_k: int | None = Field(default=None, ge=1)
    response: str = ""
    prompt_version: str = Field(min_length=1)
    model: str = Field(min_length=1)
    latency_ms: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    empty_context_short_circuit: bool = False
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _reject_secrets(self) -> GenerationTrace:
        _assert_no_secret_keys(self.metadata, path="metadata")
        return self


class RagasSampleTrace(BaseModel):
    """One recorded ``(query_id, mode, top_k, repeat_index, metric)`` Ragas evaluation sample."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=RAGAS_TRACE_SCHEMA)
    query_id: str = Field(min_length=1)
    mode: RetrievalMode
    top_k: int = Field(ge=1)
    source_top_k: int | None = Field(default=None, ge=1)
    repeat_index: int = Field(default=0, ge=0)
    metric: str = Field(min_length=1)
    slice_name: RagasSliceName = "answerable"
    value: float | None = None
    reason: str | None = None
    skipped_reason: str | None = None
    error: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _reject_secrets(self) -> RagasSampleTrace:
        _assert_no_secret_keys(self.metadata, path="metadata")
        return self


class IngestFailure(BaseModel):
    """Record of one document that failed ingestion during ``run``."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    relative_path: str | None = None
    request_id: str | None = None
    error: str = Field(min_length=1)


class IngestMappingEntry(BaseModel):
    """Mapping between dataset logical ``doc_id`` and Knowledge Base server identifiers."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    relative_path: str = Field(min_length=1)
    document_id: str | None = None
    request_id: str | None = None
    published_revision: int | None = None
    status: str = "completed"


class RunManifest(BaseModel):
    """Reproducibility manifest recorded alongside retrieval traces and reports."""

    model_config = ConfigDict(extra="forbid")

    git_commit: str | None = None
    database_backend: str | None = None
    plugin_version: str | None = None
    embedding_model: str | None = None
    embedding_revision: str | None = None
    chunking: dict[str, Any] = Field(default_factory=dict)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    published_revisions: list[int] = Field(default_factory=list)
    dataset_name: str = "unknown"
    dataset_version: str | None = None
    dataset_sha256: dict[str, str] = Field(default_factory=dict)
    dataset_license: str | None = None
    sampling: dict[str, Any] = Field(default_factory=dict)
    total_documents: int | None = Field(default=None, ge=0)
    ir_measures_version: str | None = None
    ir_provider: str | None = None
    ir_metrics: list[str] = Field(default_factory=list)
    evidence_diagnostics: dict[str, Any] = Field(default_factory=dict)
    paper_protocol_source: str | None = None
    ragas_version: str | None = None
    generation: dict[str, Any] = Field(default_factory=dict)
    ragas: dict[str, Any] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _reject_secrets(self) -> RunManifest:
        for field_name in ("chunking", "retrieval", "sampling", "evidence_diagnostics", "generation", "ragas", "extra"):
            _assert_no_secret_keys(getattr(self, field_name), path=field_name)
        return self


def load_questions_jsonl(path: Path) -> list[EvalQuestion]:
    """Read normalized evaluation questions from a UTF-8 JSONL file."""
    questions: list[EvalQuestion] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                questions.append(EvalQuestion.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid question entry at {path}:{line_no}: {exc}") from exc
    return questions


def write_questions_jsonl(questions: Sequence[EvalQuestion], path: Path) -> None:
    """Write normalized evaluation questions to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for question in questions:
            handle.write(json.dumps(question.model_dump(mode="json"), ensure_ascii=False))
            handle.write("\n")


def _load_models_jsonl(path: Path, model_cls: type[_ModelT], label: str) -> list[_ModelT]:
    items: list[_ModelT] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                items.append(model_cls.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid {label} at {path}:{line_no}: {exc}") from exc
    return items


def _write_models_jsonl(items: Sequence[BaseModel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False))
            handle.write("\n")


def _recover_models_jsonl(path: Path, model_cls: type[_ModelT], label: str) -> tuple[list[_ModelT], int]:
    """Load valid JSONL records for ``--resume``, truncating only a torn trailing record."""
    items: list[_ModelT] = []
    file_size = path.stat().st_size
    valid_end_offset = 0
    truncated_bytes = 0
    needs_trailing_newline = False

    with path.open("rb") as handle:
        line_no = 0
        while True:
            raw_line = handle.readline()
            if not raw_line:
                break
            line_no += 1
            line_end = handle.tell()
            if not raw_line.strip():
                if raw_line.endswith(b"\n"):
                    valid_end_offset = line_end
                continue

            try:
                decoded = raw_line.decode("utf-8")
                parsed = json.loads(decoded)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                trailing = handle.read()
                if not trailing.strip():
                    truncated_bytes = file_size - valid_end_offset
                    break
                raise ValueError(f"Invalid {label} at {path}:{line_no}: {exc}") from exc

            try:
                items.append(model_cls.model_validate(parsed))
            except Exception as exc:
                raise ValueError(f"Invalid {label} at {path}:{line_no}: {exc}") from exc

            valid_end_offset = line_end
            needs_trailing_newline = not raw_line.endswith(b"\n")

    if truncated_bytes > 0:
        with path.open("r+b") as handle:
            handle.truncate(valid_end_offset)
    elif needs_trailing_newline and valid_end_offset > 0:
        with path.open("ab") as handle:
            handle.write(b"\n")

    return items, truncated_bytes


def load_traces_jsonl(path: Path) -> list[RetrievalTrace]:
    """Read retrieval traces from a UTF-8 JSONL file."""
    return _load_models_jsonl(path, RetrievalTrace, "retrieval trace")


def recover_traces_jsonl(path: Path) -> tuple[list[RetrievalTrace], int]:
    """Load valid retrieval traces for ``--resume``, truncating only a torn trailing record."""
    return _recover_models_jsonl(path, RetrievalTrace, "retrieval trace")


def write_traces_jsonl(traces: Sequence[RetrievalTrace], path: Path) -> None:
    """Write retrieval traces to a UTF-8 JSONL file."""
    _write_models_jsonl(traces, path)


def load_generation_traces_jsonl(path: Path) -> list[GenerationTrace]:
    """Read generation traces from a UTF-8 JSONL file."""
    return _load_models_jsonl(path, GenerationTrace, "generation trace")


def recover_generation_traces_jsonl(path: Path) -> tuple[list[GenerationTrace], int]:
    """Load valid generation traces for ``--resume``, truncating only a torn trailing record."""
    return _recover_models_jsonl(path, GenerationTrace, "generation trace")


def write_generation_traces_jsonl(traces: Sequence[GenerationTrace], path: Path) -> None:
    """Write generation traces to a UTF-8 JSONL file."""
    _write_models_jsonl(traces, path)


def load_ragas_traces_jsonl(path: Path) -> list[RagasSampleTrace]:
    """Read Ragas per-sample traces from a UTF-8 JSONL file."""
    return _load_models_jsonl(path, RagasSampleTrace, "Ragas sample trace")


def recover_ragas_traces_jsonl(path: Path) -> tuple[list[RagasSampleTrace], int]:
    """Load valid Ragas sample traces for ``--resume``, truncating only a torn trailing record."""
    return _recover_models_jsonl(path, RagasSampleTrace, "Ragas sample trace")


def write_ragas_traces_jsonl(traces: Sequence[RagasSampleTrace], path: Path) -> None:
    """Write Ragas per-sample traces to a UTF-8 JSONL file."""
    _write_models_jsonl(traces, path)


def load_manifest_json(path: Path) -> RunManifest:
    """Read a run manifest JSON file."""
    return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))


def write_manifest_json(manifest: RunManifest, path: Path) -> None:
    """Write a run manifest JSON file with UTF-8 preservation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2)
    path.write_text(f"{payload}\n", encoding="utf-8")


def load_ingest_failures_json(path: Path) -> list[IngestFailure]:
    """Read ingest failures from a JSON list file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(f"Expected a JSON list of ingest failures in {path}")
    return [IngestFailure.model_validate(item) for item in raw]


def load_doc_id_map_json(path: Path) -> dict[str, str]:
    """Load a server-ID/relative-path to logical ``doc_id`` lookup table.

    Accepts either:
    - a flat JSON object ``{"document_id_or_path": "doc_id"}``, or
    - a JSON list of ``IngestMappingEntry`` records, mapping both ``document_id``
      and ``relative_path`` to ``doc_id``.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return {str(key): str(value) for key, value in raw.items()}
    if isinstance(raw, list):
        mapping: dict[str, str] = {}
        for item in raw:
            entry = IngestMappingEntry.model_validate(item)
            if entry.document_id:
                mapping[entry.document_id] = entry.doc_id
            mapping[entry.relative_path] = entry.doc_id
        return mapping
    raise ValueError(f"Unsupported doc_id map format in {path}; expected object or list")


def load_ingest_mappings_json(path: Path) -> list[IngestMappingEntry]:
    """Load persisted ingestion mappings used to resume an interrupted run.

    Older runs stored ``doc_id_map.json`` as a flat lookup object.  That format
    has no request or published revision and therefore cannot safely resume an
    ingestion; treat it as an empty reusable checkpoint while keeping it valid
    for report loading through :func:`load_doc_id_map_json`.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return []
    if not isinstance(raw, list):
        raise TypeError(f"Expected a JSON list of ingestion mappings in {path}")
    return [IngestMappingEntry.model_validate(item) for item in raw]
