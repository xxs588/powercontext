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

"""MultiHop-RAG public dataset adapter (RFC 3449 §3)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from powercontext_eval_knowledge_base_rag.adapters.base import (
    PreparedDataset,
    sample_documents_with_questions,
    sha256_file,
)
from powercontext_eval_knowledge_base_rag.config import AdapterName, DatasetConfig
from powercontext_eval_knowledge_base_rag.models import CorpusDocument, EvalQuestion

MULTIHOP_RAG_REPO = "yixuantt/MultiHopRAG"
MULTIHOP_RAG_DEFAULT_REF = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
MULTIHOP_RAG_LICENSE = "ODC-BY"

_CORPUS_FILENAME = "corpus.json"
_QUERIES_FILENAME = "MultiHopRAG.json"

_HF_RESOLVE_URL = "https://huggingface.co/datasets/{repo}/resolve/{ref}/{filename}"


def normalize_url(url: str) -> str:
    """Normalize article URLs consistently for stable ``doc_id`` derivation."""
    stripped = url.strip()
    parts = urlsplit(stripped)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def doc_id_from_url(url: str) -> str:
    """Derive a stable, filesystem-safe logical document ID from a normalized URL."""
    digest = hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()[:16]
    return f"mh_{digest}"


def render_multihop_markdown(article: Mapping[Any, Any]) -> str:
    """Render one MultiHop-RAG corpus article as Markdown without rewriting ``body``.

    Per RFC 3449 §3, 91.2% of MultiHop-RAG queries mention ``source`` and 18.0%
    mention publication dates, so H1 ``title`` plus ``Source`` and ``Published``
    metadata lines are placed above the verbatim ``body``.
    """
    title = str(article.get("title") or "").strip()
    source = str(article.get("source") or "").strip()
    published_at = str(article.get("published_at") or "").strip()
    body = str(article.get("body") or "")

    header_lines: list[str] = []
    if title:
        header_lines.append(f"# {title}")
        header_lines.append("")
    if source:
        header_lines.append(f"Source: {source}")
    if published_at:
        header_lines.append(f"Published: {published_at}")
    if header_lines and header_lines[-1] != "":
        header_lines.append("")

    if header_lines:
        return "\n".join(header_lines) + "\n" + body
    return body


def _download_file(url: str, target_path: Path, *, timeout_seconds: float = 120.0, max_retries: int = 3) -> Path:
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError(
            "httpx is required to download datasets. Install the extra with: "
            "uv sync --project evaluation --extra knowledge-base-rag"
        ) from exc

    import time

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


class MultiHopRAGAdapter:
    """Adapter for ``yixuantt/MultiHop-RAG`` (609 news articles / 2,556 queries, ODC-BY)."""

    name: AdapterName = "multihop_rag"

    def __init__(self, *, strict_fact_check: bool = True) -> None:
        self.strict_fact_check = strict_fact_check

    def _resolve_raw_files(
        self,
        config: DatasetConfig,
        *,
        work_dir: Path,
        source_dir: Path | None,
    ) -> tuple[Path, Path, str]:
        ref = config.split or MULTIHOP_RAG_DEFAULT_REF
        if source_dir is not None:
            corpus_path = source_dir / _CORPUS_FILENAME
            queries_path = source_dir / _QUERIES_FILENAME
            if not corpus_path.is_file() or not queries_path.is_file():
                raise FileNotFoundError(
                    f"Expected {_CORPUS_FILENAME} and {_QUERIES_FILENAME} under source_dir={source_dir}"
                )
            return corpus_path, queries_path, f"local:{source_dir.name}"

        cache_root = Path(config.cache_dir) if config.cache_dir else (work_dir / "raw" / "multihop_rag")
        corpus_path = cache_root / _CORPUS_FILENAME
        queries_path = cache_root / _QUERIES_FILENAME

        if not corpus_path.is_file():
            url = _HF_RESOLVE_URL.format(repo=MULTIHOP_RAG_REPO, ref=ref, filename=_CORPUS_FILENAME)
            _download_file(url, corpus_path)
        if not queries_path.is_file():
            url = _HF_RESOLVE_URL.format(repo=MULTIHOP_RAG_REPO, ref=ref, filename=_QUERIES_FILENAME)
            _download_file(url, queries_path)
        return corpus_path, queries_path, f"{MULTIHOP_RAG_REPO}@{ref}"

    def prepare(
        self,
        config: DatasetConfig,
        *,
        work_dir: Path,
        source_dir: Path | None = None,
    ) -> PreparedDataset:
        """Load/download MultiHop-RAG, run alignment assertions, convert to Markdown, and sample."""
        corpus_path, queries_path, version_label = self._resolve_raw_files(
            config, work_dir=work_dir, source_dir=source_dir
        )

        raw_corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        raw_queries = json.loads(queries_path.read_text(encoding="utf-8"))
        if not isinstance(raw_corpus, list):
            raise TypeError(f"Expected a JSON list in {corpus_path}")
        if not isinstance(raw_queries, list):
            raise TypeError(f"Expected a JSON list in {queries_path}")

        documents: list[CorpusDocument] = []
        url_to_doc_id: dict[str, str] = {}
        doc_id_to_body: dict[str, str] = {}

        for index, article in enumerate(raw_corpus):
            if not isinstance(article, dict):
                raise TypeError(f"Expected article object at corpus[{index}]")
            raw_url = str(article.get("url") or "").strip()
            if not raw_url:
                raise ValueError(f"Missing 'url' at corpus[{index}]")
            norm_url = normalize_url(raw_url)
            if norm_url in url_to_doc_id:
                raise ValueError(f"Duplicate article URL in corpus.json: {raw_url!r}")

            doc_id = doc_id_from_url(norm_url)
            if doc_id in doc_id_to_body:
                raise ValueError(f"Hash collision for doc_id {doc_id!r} on URL {raw_url!r}")

            body = str(article.get("body") or "")
            markdown = render_multihop_markdown(article)
            url_to_doc_id[norm_url] = doc_id
            doc_id_to_body[doc_id] = body

            documents.append(
                CorpusDocument(
                    doc_id=doc_id,
                    relative_path=f"news/{doc_id}.md",
                    content_bytes=markdown.encode("utf-8"),
                    title=str(article.get("title") or "").strip() or None,
                    metadata={
                        "url": raw_url,
                        "source": article.get("source"),
                        "published_at": article.get("published_at"),
                        "author": article.get("author"),
                        "category": article.get("category"),
                    },
                )
            )

        questions: list[EvalQuestion] = []
        for idx, item in enumerate(raw_queries):
            if not isinstance(item, dict):
                raise TypeError(f"Expected query object at MultiHopRAG[{idx}]")
            query_text = str(item.get("query") or "").strip()
            if not query_text:
                raise ValueError(f"Missing 'query' text at MultiHopRAG[{idx}]")

            question_type = str(item.get("question_type") or "").strip() or None
            answer = item.get("answer")
            answer_str = str(answer) if answer is not None else None
            evidence_list = item.get("evidence_list") or []
            if not isinstance(evidence_list, list):
                raise TypeError(f"Expected list 'evidence_list' at MultiHopRAG[{idx}]")

            is_null = question_type == "null_query" or len(evidence_list) == 0
            ref_doc_ids: list[str] = []
            ref_contexts: list[str] = []

            if not is_null:
                seen_ref_docs: set[str] = set()
                for ev_idx, ev in enumerate(evidence_list):
                    if not isinstance(ev, dict):
                        raise TypeError(f"Expected evidence object at MultiHopRAG[{idx}].evidence_list[{ev_idx}]")
                    ev_url = str(ev.get("url") or "").strip()
                    if not ev_url:
                        raise ValueError(f"Missing evidence URL at MultiHopRAG[{idx}].evidence_list[{ev_idx}]")
                    norm_ev_url = normalize_url(ev_url)
                    if norm_ev_url not in url_to_doc_id:
                        raise ValueError(f"Evidence URL {ev_url!r} at MultiHopRAG[{idx}] not found in corpus.json")
                    ev_doc_id = url_to_doc_id[norm_ev_url]
                    if ev_doc_id not in seen_ref_docs:
                        seen_ref_docs.add(ev_doc_id)
                        ref_doc_ids.append(ev_doc_id)

                    fact = str(ev.get("fact") or "").strip()
                    if fact:
                        if self.strict_fact_check and fact not in doc_id_to_body[ev_doc_id]:
                            raise ValueError(
                                f"Evidence fact at MultiHopRAG[{idx}].evidence_list[{ev_idx}] "
                                f"is not a verbatim substring of article {ev_doc_id} ({ev_url})"
                            )
                        ref_contexts.append(fact)

            questions.append(
                EvalQuestion(
                    query_id=f"mh_q_{idx:05d}",
                    question=query_text,
                    reference_doc_ids=ref_doc_ids,
                    reference_contexts=ref_contexts,
                    reference_answer=answer_str,
                    has_answer=not is_null,
                    question_type=question_type,
                )
            )

        sampling_meta: dict[str, Any] = {
            "mode": "full",
            "seed": config.seed,
            "sample_docs": len(documents),
            "total_corpus_docs": len(documents),
            "selected_questions": len(questions),
        }
        if config.sample_docs is not None:
            documents, questions, sampling_meta = sample_documents_with_questions(
                documents,
                questions,
                sample_docs=config.sample_docs,
                seed=config.seed,
            )

        return PreparedDataset(
            dataset_name="MultiHop-RAG",
            dataset_version=version_label,
            dataset_license=MULTIHOP_RAG_LICENSE,
            dataset_sha256={
                _CORPUS_FILENAME: sha256_file(corpus_path),
                _QUERIES_FILENAME: sha256_file(queries_path),
            },
            sampling=sampling_meta,
            documents=documents,
            questions=questions,
        )
