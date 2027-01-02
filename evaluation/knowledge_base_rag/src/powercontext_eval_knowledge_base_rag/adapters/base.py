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

"""DatasetAdapter protocol, adapter registry, download helper, and deterministic sampling."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from powercontext_eval_knowledge_base_rag.config import AdapterName, DatasetConfig
from powercontext_eval_knowledge_base_rag.models import CorpusDocument, EvalQuestion


class AdapterCapabilities(BaseModel):
    """Declarative capability metadata describing what a dataset adapter provides."""

    model_config = ConfigDict(extra="forbid")

    has_doc_qrels: bool = True
    has_graded_relevance: bool = False
    has_evidence_sentences: bool = False
    has_unanswerable_queries: bool = False
    supported_paper_protocols: tuple[str, ...] = ()


class PreparedDataset(BaseModel):
    """Normalized corpus, questions, and provenance returned by a DatasetAdapter."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    dataset_version: str | None = None
    dataset_license: str | None = None
    dataset_sha256: dict[str, str] = Field(default_factory=dict)
    sampling: dict[str, Any] = Field(default_factory=dict)
    documents: list[CorpusDocument]
    questions: list[EvalQuestion]


class DatasetAdapter(Protocol):
    """Protocol implemented by all public dataset adapters."""

    name: AdapterName

    def prepare(
        self,
        config: DatasetConfig,
        *,
        work_dir: Path,
        source_dir: Path | None = None,
    ) -> PreparedDataset:
        """Download or load, validate, normalize, and optionally sample a dataset."""
        ...


def get_adapter_capabilities(adapter: DatasetAdapter) -> AdapterCapabilities:
    """Return declared ``AdapterCapabilities`` for an adapter, or conservative defaults."""
    declared = getattr(adapter, "capabilities", None)
    if isinstance(declared, AdapterCapabilities):
        return declared
    return AdapterCapabilities()


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    target_path: Path,
    *,
    timeout_seconds: float = 120.0,
    max_retries: int = 3,
) -> Path:
    """Download a remote dataset artifact atomically with bounded exponential retries."""
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError(
            "httpx is required to download datasets. Install the extra with: "
            "uv sync --project evaluation --extra knowledge-base-rag"
        ) from exc

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            with (
                httpx.Client(follow_redirects=True, timeout=timeout_seconds) as client,
                client.stream("GET", url) as response,
            ):
                if response.status_code in {429, 502, 503, 504} and attempt + 1 < max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                response.raise_for_status()
                with tmp_path.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        handle.write(chunk)
            tmp_path.replace(target_path)
            return target_path
        except httpx.HTTPError as exc:
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt + 1 < max_retries:
                time.sleep(0.5 * (2**attempt))
                continue
            raise RuntimeError(f"Failed to download {url}: {exc}") from exc
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def sample_documents_with_questions(
    documents: Sequence[CorpusDocument],
    questions: Sequence[EvalQuestion],
    *,
    sample_docs: int,
    seed: int = 42,
    background_ratio: float = 0.25,
) -> tuple[list[CorpusDocument], list[EvalQuestion], dict[str, Any]]:
    """Deterministically sample up to ``sample_docs`` documents while keeping gold docs intact.

    Guarantees that every selected answerable question has 100% of its
    ``reference_doc_ids`` present in the returned document list, reserves a
    configurable background distractor ratio, and includes a proportional slice
    of unanswerable (``has_answer == False``) questions when present.
    """
    if sample_docs < 1:
        raise ValueError("sample_docs must be >= 1")
    if sample_docs >= len(documents):
        return (
            list(documents),
            list(questions),
            {
                "mode": "full",
                "seed": seed,
                "sample_docs": len(documents),
                "total_corpus_docs": len(documents),
                "selected_questions": len(questions),
            },
        )

    rng = random.Random(seed)
    doc_by_id = {doc.doc_id: doc for doc in documents}
    answerable = [q for q in questions if q.has_answer]
    unanswerable = [q for q in questions if not q.has_answer]

    # Target budget for gold-bearing docs leaves room for background distractors.
    gold_doc_budget = max(1, round(sample_docs * (1.0 - max(0.0, min(background_ratio, 0.8)))))

    shuffled_answerable = list(answerable)
    rng.shuffle(shuffled_answerable)

    selected_doc_ids: set[str] = set()
    for question in shuffled_answerable:
        gold_ids = [doc_id for doc_id in question.reference_doc_ids if doc_id in doc_by_id]
        if not gold_ids:
            continue
        union_size = len(selected_doc_ids | set(gold_ids))
        if union_size <= gold_doc_budget or (not selected_doc_ids and union_size <= sample_docs):
            selected_doc_ids.update(gold_ids)
        if len(selected_doc_ids) >= gold_doc_budget:
            break

    # Fill remaining slots up to sample_docs with deterministic random background docs.
    remaining_doc_ids = [doc.doc_id for doc in documents if doc.doc_id not in selected_doc_ids]
    rng.shuffle(remaining_doc_ids)
    needed = max(0, sample_docs - len(selected_doc_ids))
    background_ids = remaining_doc_ids[:needed]
    selected_doc_ids.update(background_ids)

    # Preserve original corpus order for deterministic diffs & ingestion order.
    sampled_docs = [doc for doc in documents if doc.doc_id in selected_doc_ids]

    # Keep every answerable question whose entire gold document set is covered.
    sampled_answerable = [
        q
        for q in answerable
        if q.reference_doc_ids and all(doc_id in selected_doc_ids for doc_id in q.reference_doc_ids)
    ]

    # Include a proportional deterministic slice of unanswerable questions if any exist.
    sampled_unanswerable: list[EvalQuestion] = []
    if unanswerable and answerable:
        proportion = len(sampled_answerable) / len(answerable)
        target_unans = max(1, round(len(unanswerable) * proportion)) if sampled_answerable else 0
        shuffled_unans = list(unanswerable)
        rng.shuffle(shuffled_unans)
        chosen_unans_ids = {q.query_id for q in shuffled_unans[:target_unans]}
        sampled_unanswerable = [q for q in unanswerable if q.query_id in chosen_unans_ids]

    selected_q_ids = {q.query_id for q in sampled_answerable} | {q.query_id for q in sampled_unanswerable}
    sampled_questions = [q for q in questions if q.query_id in selected_q_ids]

    sampling_meta: dict[str, Any] = {
        "mode": "sample_docs",
        "seed": seed,
        "sample_docs": len(sampled_docs),
        "requested_sample_docs": sample_docs,
        "background_docs": len(background_ids),
        "total_corpus_docs": len(documents),
        "selected_questions": len(sampled_questions),
        "selected_answerable_questions": len(sampled_answerable),
        "selected_unanswerable_questions": len(sampled_unanswerable),
    }
    return sampled_docs, sampled_questions, sampling_meta


def sample_queries_with_background_pool(
    documents: Sequence[CorpusDocument],
    questions: Sequence[EvalQuestion],
    *,
    sample_queries: int | None = None,
    background_pool_size: int | None = None,
    seed: int = 42,
) -> tuple[list[CorpusDocument], list[EvalQuestion], dict[str, Any]]:
    """Deterministically sample queries plus a disjoint background distractor pool.

    Designed for large retrieval corpora (e.g., DuReader-Retrieval with 100k+ passages)
    where full-corpus HTTP ingestion is impractical. Every selected answerable question
    retains 100% of its gold documents, supplemented by an explicit ``background_pool_size``
    of randomly sampled non-gold documents so pool difficulty is controlled and reproducible.
    """
    if sample_queries is not None and sample_queries < 1:
        raise ValueError("sample_queries must be >= 1")
    if background_pool_size is not None and background_pool_size < 0:
        raise ValueError("background_pool_size must be >= 0")

    rng = random.Random(seed)
    doc_by_id = {doc.doc_id: doc for doc in documents}
    answerable = [q for q in questions if q.has_answer and any(d in doc_by_id for d in q.reference_doc_ids)]
    unanswerable = [q for q in questions if not q.has_answer]

    if sample_queries is None or sample_queries >= len(answerable):
        sampled_answerable = list(answerable)
    else:
        shuffled = list(answerable)
        rng.shuffle(shuffled)
        chosen_ids = {q.query_id for q in shuffled[:sample_queries]}
        sampled_answerable = [q for q in answerable if q.query_id in chosen_ids]

    sampled_unanswerable: list[EvalQuestion] = []
    if unanswerable and answerable:
        if sample_queries is None or sample_queries >= len(answerable):
            sampled_unanswerable = list(unanswerable)
        else:
            proportion = len(sampled_answerable) / len(answerable)
            target_unans = max(1, round(len(unanswerable) * proportion)) if sampled_answerable else 0
            shuffled_unans = list(unanswerable)
            rng.shuffle(shuffled_unans)
            chosen_unans = {q.query_id for q in shuffled_unans[:target_unans]}
            sampled_unanswerable = [q for q in unanswerable if q.query_id in chosen_unans]

    selected_q_ids = {q.query_id for q in sampled_answerable} | {q.query_id for q in sampled_unanswerable}
    sampled_questions = [q for q in questions if q.query_id in selected_q_ids]

    gold_doc_ids: set[str] = set()
    for question in sampled_answerable:
        for doc_id in question.reference_doc_ids:
            if doc_id in doc_by_id:
                gold_doc_ids.add(doc_id)

    non_gold_ids = [doc.doc_id for doc in documents if doc.doc_id not in gold_doc_ids]
    if background_pool_size is None:
        # Keep the entire corpus when no background cap is requested.
        background_ids = non_gold_ids
    else:
        shuffled_bg = list(non_gold_ids)
        rng.shuffle(shuffled_bg)
        background_ids = shuffled_bg[: min(background_pool_size, len(shuffled_bg))]

    selected_doc_ids = gold_doc_ids | set(background_ids)
    sampled_docs = [doc for doc in documents if doc.doc_id in selected_doc_ids]

    sampling_meta: dict[str, Any] = {
        "mode": "query_background_pool",
        "seed": seed,
        "requested_sample_queries": sample_queries,
        "requested_background_pool_size": background_pool_size,
        "gold_docs": len(gold_doc_ids),
        "background_docs": len(background_ids),
        "sample_docs": len(sampled_docs),
        "total_corpus_docs": len(documents),
        "total_corpus_queries": len(questions),
        "selected_questions": len(sampled_questions),
        "selected_answerable_questions": len(sampled_answerable),
        "selected_unanswerable_questions": len(sampled_unanswerable),
    }
    return sampled_docs, sampled_questions, sampling_meta


_AdapterFactory = Callable[[], DatasetAdapter]
_ADAPTER_REGISTRY: dict[str, _AdapterFactory] = {}
_BUILTINS_REGISTERED = False


def register_adapter(name: str, factory: _AdapterFactory) -> None:
    """Register a dataset adapter factory by canonical name."""
    _ADAPTER_REGISTRY[name] = factory


def _ensure_builtin_adapters() -> None:
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    from powercontext_eval_knowledge_base_rag.adapters.crud_rag import CRUDRAGAdapter
    from powercontext_eval_knowledge_base_rag.adapters.multihop_rag import MultiHopRAGAdapter

    _ADAPTER_REGISTRY.setdefault("crud_rag", CRUDRAGAdapter)
    _ADAPTER_REGISTRY.setdefault("multihop_rag", MultiHopRAGAdapter)
    dr_module_name = "powercontext_eval_knowledge_base_rag.adapters.dureader_retrieval"
    if importlib.util.find_spec(dr_module_name) is not None:
        dr_module = importlib.import_module(dr_module_name)
        dr_cls = getattr(dr_module, "DuReaderRetrievalAdapter", None)
        if dr_cls is not None:
            _ADAPTER_REGISTRY.setdefault("dureader_retrieval", dr_cls)
    _BUILTINS_REGISTERED = True


def list_adapters() -> list[str]:
    """Return sorted names of all registered dataset adapters."""
    _ensure_builtin_adapters()
    return sorted(_ADAPTER_REGISTRY.keys())


def get_adapter(name: AdapterName | str) -> DatasetAdapter:
    """Instantiate a registered dataset adapter by name."""
    _ensure_builtin_adapters()
    factory = _ADAPTER_REGISTRY.get(name)
    if factory is None:
        supported = ", ".join(repr(item) for item in sorted(_ADAPTER_REGISTRY))
        raise ValueError(f"Dataset adapter {name!r} is not registered. Supported adapters: {supported}.")
    return factory()
