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

"""MTEB DuRetrieval adapter for the Phase 1 document retrieval benchmark."""

from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path
from typing import Any

from powercontext_eval_knowledge_base_rag.adapters.base import PreparedDataset, sha256_file
from powercontext_eval_knowledge_base_rag.config import AdapterName, DatasetConfig
from powercontext_eval_knowledge_base_rag.models import CorpusDocument, EvalQuestion

DUREADER_RETRIEVAL_REPO = "mteb/DuRetrieval"
DUREADER_RETRIEVAL_REVISION = "8d9b3d6a6a62b7fd2d4df0821d612366dc52d14e"
DUREADER_RETRIEVAL_LICENSE = "pending-upstream-verification"
DEFAULT_SAMPLE_QUERIES = 200
DEFAULT_BACKGROUND_POOL_SIZE = 1000

_FILES = {
    "corpus": "corpus/{split}-00000-of-00001.parquet",
    "queries": "queries/{split}-00000-of-00001.parquet",
    "relevance": "data/{split}-00000-of-00001.parquet",
}
# Git LFS object IDs for the three dev files at DUREADER_RETRIEVAL_REVISION.
_PINNED_SHA256 = {
    "corpus": "dc60d5f9b5a642371c19602c94e79b4a6df2e1a667b0642d0980f4e47f072df2",
    "queries": "bfb7b9433ab3ccbb1f18d1ded6f6ce8f3988f2bf65f374735714a26ba09089ea",
    "relevance": "e310a25c8cfe7164fc4bed6e115dc9b43b02a8399c44e61ca28cadda93ae2ad4",
}
_HF_RESOLVE_URL = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def _download_file(url: str, target_path: Path, expected_sha256: str, *, timeout_seconds: float = 120.0) -> None:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - exercised by dependency installation
        raise RuntimeError("httpx is required to download DuRetrieval. Install the knowledge-base-rag extra.") from exc

    target_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with (
                httpx.Client(follow_redirects=True, timeout=timeout_seconds) as client,
                client.stream("GET", url) as response,
            ):
                if response.status_code in {429, 502, 503, 504} and attempt < 2:
                    time.sleep(0.5 * (2**attempt))
                    continue
                response.raise_for_status()
                with tempfile.TemporaryDirectory(dir=target_path.parent) as staging:
                    tmp_path = Path(staging) / target_path.name
                    with tmp_path.open("wb") as handle:
                        for chunk in response.iter_bytes():
                            handle.write(chunk)
                    if sha256_file(tmp_path) != expected_sha256:
                        raise ValueError(f"DuRetrieval SHA-256 mismatch for {url}")
                    tmp_path.replace(target_path)
            return
        except httpx.HTTPError as exc:
            if attempt == 2:
                raise RuntimeError(f"Failed to download {url}: {exc}") from exc
            time.sleep(0.5 * (2**attempt))


class DuReaderRetrievalAdapter:
    """Adapter for the pinned MTEB DuRetrieval ``dev`` split."""

    name: AdapterName = "dureader_retrieval"

    @staticmethod
    def _render_markdown(text: str, title: str | None) -> bytes:
        """Render a parser-compatible document while preserving the passage bytes."""
        if not title:
            return text.encode("utf-8")
        return f"# {title}\n\n{text}".encode()

    def _resolve_files(
        self, config: DatasetConfig, *, work_dir: Path, source_dir: Path | None
    ) -> tuple[dict[str, Path], dict[str, str]]:
        split = config.split or "dev"
        if split != "dev":
            raise ValueError(f"DuRetrieval only supports split='dev', got {split!r}")
        root = source_dir or (Path(config.cache_dir) if config.cache_dir else work_dir / "raw" / self.name)
        files = {key: root / pattern.format(split=split) for key, pattern in _FILES.items()}
        digests: dict[str, str] = {}
        for key, path in files.items():
            if path.is_file():
                digests[key] = sha256_file(path)
                if source_dir is None and digests[key] != _PINNED_SHA256[key]:
                    raise ValueError(f"DuRetrieval SHA-256 mismatch in cache: {path}. Remove it to download again.")
            elif source_dir is not None:
                raise FileNotFoundError(f"Missing DuRetrieval file: {path}")
            else:
                url = _HF_RESOLVE_URL.format(
                    repo=DUREADER_RETRIEVAL_REPO,
                    revision=DUREADER_RETRIEVAL_REVISION,
                    path=path.relative_to(root).as_posix(),
                )
                _download_file(url, path, _PINNED_SHA256[key])
                digests[key] = _PINNED_SHA256[key]
        return files, digests

    def prepare(
        self,
        config: DatasetConfig,
        *,
        work_dir: Path,
        source_dir: Path | None = None,
    ) -> PreparedDataset:
        """Load, validate, normalize, and deterministically sample DuRetrieval."""
        try:
            from pyarrow import parquet
        except ImportError as exc:  # pragma: no cover - exercised by dependency installation
            raise RuntimeError(
                "pyarrow is required to read DuRetrieval Parquet files. Install the knowledge-base-rag extra."
            ) from exc

        files, digests = self._resolve_files(config, work_dir=work_dir, source_dir=source_dir)
        version = f"{DUREADER_RETRIEVAL_REPO}@{DUREADER_RETRIEVAL_REVISION}" if digests == _PINNED_SHA256 else "local"
        tables = {key: parquet.read_table(path) for key, path in files.items()}
        corpus_rows = tables["corpus"].to_pylist()
        query_rows = tables["queries"].to_pylist()
        relevance_rows = tables["relevance"].to_pylist()

        self._validate_columns(tables)
        documents: list[CorpusDocument] = []
        doc_ids: set[str] = set()
        for index, row in enumerate(corpus_rows):
            doc_id = str(row.get("_id") or "").strip()
            if not doc_id:
                raise ValueError(f"Missing corpus _id at row {index}")
            if doc_id in doc_ids:
                raise ValueError(f"Duplicate corpus _id: {doc_id!r}")
            doc_ids.add(doc_id)
            text = row.get("text")
            if not isinstance(text, str):
                raise TypeError(f"Corpus text must be a string at row {index}")
            title = row.get("title")
            title = title.strip() if isinstance(title, str) else None
            documents.append(
                CorpusDocument(
                    doc_id=doc_id,
                    # The production parser currently accepts Markdown but not standalone TXT.
                    # Render non-empty upstream titles, while keeping the passage body verbatim.
                    relative_path=f"documents/{doc_id}.md",
                    content_bytes=self._render_markdown(text, title or None),
                    title=title or None,
                    metadata={"dataset": "DuRetrieval", "split": config.split or "dev"},
                )
            )

        query_ids: set[str] = set()
        query_order: list[str] = []
        query_texts: dict[str, str] = {}
        for index, row in enumerate(query_rows):
            query_id = str(row.get("_id") or "").strip()
            if not query_id:
                raise ValueError(f"Missing query _id at row {index}")
            if query_id in query_ids:
                raise ValueError(f"Duplicate query _id: {query_id!r}")
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Query text must be non-empty at row {index}")
            query_ids.add(query_id)
            query_order.append(query_id)
            query_texts[query_id] = text

        qrels: dict[str, dict[str, int]] = {query_id: {} for query_id in query_order}
        pairs: set[tuple[str, str]] = set()
        for index, row in enumerate(relevance_rows):
            query_id = str(row.get("query-id") or "").strip()
            doc_id = str(row.get("corpus-id") or "").strip()
            score = row.get("score")
            if query_id not in query_ids:
                raise ValueError(f"Relevance query-id not found at row {index}: {query_id!r}")
            if doc_id not in doc_ids:
                raise ValueError(f"Relevance corpus-id not found at row {index}: {doc_id!r}")
            pair = (query_id, doc_id)
            if pair in pairs:
                raise ValueError(f"Duplicate relevance pair: {pair!r}")
            pairs.add(pair)
            if score != 1:
                raise ValueError(f"DuRetrieval expects binary score=1, got {score!r} at row {index}")
            qrels[query_id][doc_id] = 1

        for query_id, grades in qrels.items():
            if not grades:
                raise ValueError(f"DuRetrieval query {query_id!r} has no positive relevance annotation")

        questions = [
            EvalQuestion(
                query_id=query_id,
                question=query_texts[query_id],
                reference_doc_ids=list(qrels[query_id]),
                reference_contexts=[],
                reference_answer=None,
                has_answer=True,
                question_type="retrieval",
                metadata={"relevance_grades": qrels[query_id]},
            )
            for query_id in query_order
        ]

        documents, questions, sampling = self._sample(
            documents,
            questions,
            sample_queries=config.sample_queries,
            background_pool_size=config.background_pool_size,
            seed=config.seed,
        )
        sampling.update(
            {
                "selected_query_ids": [q.query_id for q in questions],
                "selected_doc_ids": [d.doc_id for d in documents],
                "relevance_score_rule": "score == 1",
            }
        )
        return PreparedDataset(
            dataset_name="DuRetrieval",
            dataset_version=version,
            dataset_license=DUREADER_RETRIEVAL_LICENSE,
            dataset_sha256=digests,
            sampling=sampling,
            documents=documents,
            questions=questions,
        )

    @staticmethod
    def _validate_columns(tables: dict[str, Any]) -> None:
        expected = {
            "corpus": {"_id", "text", "title"},
            "queries": {"_id", "text"},
            "relevance": {"query-id", "corpus-id", "score"},
        }
        for name, columns in expected.items():
            actual = set(tables[name].column_names)
            missing = columns - actual
            if missing:
                raise ValueError(f"Missing {name} columns: {sorted(missing)}")

    @staticmethod
    def _sample(
        documents: list[CorpusDocument],
        questions: list[EvalQuestion],
        *,
        sample_queries: int | None,
        background_pool_size: int | None,
        seed: int,
    ) -> tuple[list[CorpusDocument], list[EvalQuestion], dict[str, object]]:
        if sample_queries is None:
            sample_queries = DEFAULT_SAMPLE_QUERIES
        rng = random.Random(seed)
        selected_questions = questions
        if sample_queries < len(questions):
            selected_query_ids = {q.query_id for q in rng.sample(questions, sample_queries)}
            selected_questions = [q for q in questions if q.query_id in selected_query_ids]
        positive_ids = {doc_id for q in selected_questions for doc_id in q.reference_doc_ids}
        background_candidates = [doc for doc in documents if doc.doc_id not in positive_ids]
        if background_pool_size is None:
            background_pool_size = min(DEFAULT_BACKGROUND_POOL_SIZE, len(background_candidates))
        if background_pool_size > len(background_candidates):
            raise ValueError("background_pool_size exceeds the available non-relevant corpus documents")
        rng.shuffle(background_candidates)
        background_ids = {doc.doc_id for doc in background_candidates[:background_pool_size]}
        selected_ids = positive_ids | background_ids
        selected_documents = [doc for doc in documents if doc.doc_id in selected_ids]
        full = len(selected_questions) == len(questions) and len(selected_documents) == len(documents)
        return (
            selected_documents,
            selected_questions,
            {
                "mode": "full" if full else "query_sample",
                "seed": seed,
                "sample_queries": len(selected_questions),
                "requested_sample_queries": sample_queries,
                "background_pool_size": len(background_ids),
                "positive_docs": len(positive_ids),
                "total_corpus_docs": len(documents),
            },
        )
