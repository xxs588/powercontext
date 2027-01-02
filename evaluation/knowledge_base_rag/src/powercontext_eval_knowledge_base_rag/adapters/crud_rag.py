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

"""CRUD-RAG adapter for the Chinese generation benchmark extension.

CRUD-RAG does not expose a stable corpus-to-question qrels mapping in the
published split used by the official runner.  This adapter therefore prepares
the corpus and generation questions for the shared HTTP and Phase 2 pipelines,
while explicitly leaving document-level IR relevance empty.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from powercontext_eval_knowledge_base_rag.adapters.base import (
    AdapterCapabilities,
    PreparedDataset,
    sha256_file,
)
from powercontext_eval_knowledge_base_rag.config import AdapterName, DatasetConfig
from powercontext_eval_knowledge_base_rag.models import CorpusDocument, EvalQuestion

_DATASET_FILENAME = "split_merged.json"
_CORPUS_DIRNAME = "80000_docs"
_TASK_KEYS = ("questanswer_1doc", "questanswer_2docs", "questanswer_3docs")
_TASK_ALIASES = {"read": _TASK_KEYS, "quest_answer": _TASK_KEYS}


def _find_source_file(source_dir: Path, filename: str) -> Path:
    candidates = (
        source_dir / filename,
        source_dir / "data" / filename,
        source_dir / "data" / "crud_split" / filename,
        source_dir / "crud_split" / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Expected {filename} under source_dir={source_dir} or source_dir/data")


def _find_corpus_dir(source_dir: Path) -> Path:
    candidates = (source_dir / _CORPUS_DIRNAME, source_dir / "data" / _CORPUS_DIRNAME)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Expected {_CORPUS_DIRNAME}/ under source_dir={source_dir} or source_dir/data")


def _stable_doc_id(relative_path: str, index: int) -> str:
    digest = hashlib.sha256(f"{relative_path}:{index}".encode()).hexdigest()[:16]
    return f"crud_{digest}"


def _load_corpus_documents(corpus_dir: Path) -> tuple[list[CorpusDocument], dict[str, str]]:
    paths = sorted(path for path in corpus_dir.glob("documents_dup_part_*") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No documents_dup_part_* files found under {corpus_dir}")

    documents: list[CorpusDocument] = []
    digests: dict[str, str] = {}
    for path in paths:
        digests[path.name] = sha256_file(path)
        # A record in the observed shards ends at an LF. Unicode line and
        # paragraph separators inside a news article are part of its text.
        for index, item in enumerate(path.read_text(encoding="utf-8").split("\n")):
            if not item.strip():
                continue
            relative_path = f"documents/{path.name}_{index:06d}.md"
            doc_id = _stable_doc_id(relative_path, index)
            documents.append(
                CorpusDocument(
                    doc_id=doc_id,
                    relative_path=relative_path,
                    content_bytes=item.encode("utf-8"),
                    metadata={
                        "dataset": "CRUD-RAG",
                        "source_file": path.name,
                        "source_index": index,
                    },
                )
            )
    return documents, digests


def _task_question(task: str, item: Mapping[str, Any], index: int) -> tuple[str, str | None, str]:
    question = item.get("questions")
    answer = item.get("answers")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"CRUD-RAG {task}[{index}] has no non-empty prompt field")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"CRUD-RAG {task}[{index}] has no non-empty answer field")
    return question.strip(), answer.strip() if answer else None, task


def _sample_generation_questions_and_background(
    documents: list[CorpusDocument],
    questions: list[EvalQuestion],
    *,
    sample_queries: int | None,
    background_pool_size: int | None,
    seed: int,
) -> tuple[list[CorpusDocument], list[EvalQuestion], dict[str, Any]]:
    rng = random.Random(seed)
    selected_questions = list(questions)
    if sample_queries is not None and sample_queries < len(selected_questions):
        selected_ids = {question.query_id for question in rng.sample(selected_questions, sample_queries)}
        selected_questions = [question for question in selected_questions if question.query_id in selected_ids]

    if background_pool_size is None:
        selected_documents = list(documents)
        background_count = len(selected_documents)
    else:
        if background_pool_size > len(documents):
            raise ValueError("background_pool_size exceeds the available CRUD-RAG corpus files")
        if background_pool_size == 0:
            raise ValueError("background_pool_size must be positive for CRUD-RAG")
        selected_ids = {document.doc_id for document in rng.sample(documents, background_pool_size)}
        selected_documents = [document for document in documents if document.doc_id in selected_ids]
        background_count = len(selected_documents)

    return (
        selected_documents,
        selected_questions,
        {
            "mode": "query_background_pool",
            "seed": seed,
            "requested_sample_queries": sample_queries,
            "background_pool_size": background_count,
            "sample_docs": len(selected_documents),
            "selected_queries": len(selected_questions),
            "total_corpus_docs": len(documents),
            "total_corpus_queries": len(questions),
        },
    )


class CRUDRAGAdapter:
    """Adapter for the published CRUD-RAG split and local 80k news corpus."""

    name: AdapterName = "crud_rag"
    capabilities = AdapterCapabilities(
        has_doc_qrels=False,
        has_graded_relevance=False,
        has_evidence_sentences=False,
        has_unanswerable_queries=False,
    )

    def prepare(
        self,
        config: DatasetConfig,
        *,
        work_dir: Path,
        source_dir: Path | None = None,
    ) -> PreparedDataset:
        """Load the local CRUD-RAG artifacts and normalize generation tasks.

        The official corpus is large and the benchmark repository does not
        provide a pinned HTTP artifact suitable for transparent automatic
        downloading.  Requiring ``source_dir`` keeps the corpus provenance and
        license review explicit.
        """
        del work_dir
        if source_dir is None:
            raise ValueError(
                "CRUD-RAG requires --source-dir containing split_merged.json and 80000_docs/. "
                "Automatic download is intentionally disabled for this large corpus."
            )

        if config.sample_docs is not None:
            raise ValueError("CRUD-RAG does not support sample_docs; use background_pool_size")
        dataset_path = _find_source_file(source_dir, _DATASET_FILENAME)
        corpus_dir = _find_corpus_dir(source_dir)
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"CRUD-RAG dataset must contain a JSON object: {dataset_path}")

        requested_tasks = _TASK_ALIASES.get(config.split or "read", (config.split or "read",))
        unknown = [task for task in requested_tasks if task not in _TASK_KEYS]
        if unknown:
            raise ValueError(f"Unsupported CRUD-RAG task(s): {unknown}")

        documents, corpus_digests = _load_corpus_documents(corpus_dir)
        questions: list[EvalQuestion] = []
        for task in requested_tasks:
            rows = raw.get(task)
            if not isinstance(rows, list):
                raise TypeError(f"CRUD-RAG dataset is missing task list {task!r}")
            for index, item in enumerate(rows):
                if not isinstance(item, dict):
                    raise TypeError(f"CRUD-RAG {task}[{index}] must be an object")
                normalized_item = cast(dict[str, Any], item)
                prompt, answer, task_name = _task_question(task, normalized_item, index)
                questions.append(
                    EvalQuestion(
                        query_id=f"crud_{task}_{index:06d}",
                        question=prompt,
                        reference_answer=answer,
                        question_type=task_name,
                        metadata={
                            "crud_task": task_name,
                            "corpus_alignment": "unresolved",
                            "reference_fields": sorted(str(key) for key in normalized_item),
                        },
                    )
                )

        sampling: dict[str, Any] = {
            "mode": "full",
            "seed": config.seed,
            "selected_tasks": list(requested_tasks),
            "total_corpus_docs": len(documents),
            "total_queries": len(questions),
            "corpus_alignment": "no_stable_document_qrels",
        }
        if config.sample_queries is not None or config.background_pool_size is not None:
            documents, questions, sampled = _sample_generation_questions_and_background(
                documents,
                questions,
                sample_queries=config.sample_queries,
                background_pool_size=config.background_pool_size,
                seed=config.seed,
            )
            sampling.update(sampled)

        return PreparedDataset(
            dataset_name="CRUD-RAG",
            dataset_version="local (see input SHA-256 hashes)",
            dataset_license="unverified; review upstream data terms",
            dataset_sha256={_DATASET_FILENAME: sha256_file(dataset_path), **corpus_digests},
            sampling=sampling,
            documents=documents,
            questions=questions,
        )
