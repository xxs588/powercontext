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

"""DatasetAdapter protocol, deterministic sampling, and digest utilities."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from powercontext_eval_knowledge_base_rag.config import AdapterName, DatasetConfig
from powercontext_eval_knowledge_base_rag.models import CorpusDocument, EvalQuestion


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


def get_adapter(name: AdapterName) -> DatasetAdapter:
    """Instantiate a registered Phase 1 dataset adapter by name."""
    if name == "multihop_rag":
        from powercontext_eval_knowledge_base_rag.adapters.multihop_rag import MultiHopRAGAdapter

        return MultiHopRAGAdapter()
    if name == "dureader_retrieval":
        from powercontext_eval_knowledge_base_rag.adapters.dureader_retrieval import DuReaderRetrievalAdapter

        return DuReaderRetrievalAdapter()
    raise ValueError(
        f"Dataset adapter {name!r} is not yet implemented. Supported adapters: 'multihop_rag', 'dureader_retrieval'."
    )
