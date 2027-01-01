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

from __future__ import annotations

from pathlib import Path

import pytest

from powercontext_eval_knowledge_base_rag.adapters.dureader_retrieval import DuReaderRetrievalAdapter
from powercontext_eval_knowledge_base_rag.config import DatasetConfig
from powercontext_eval_knowledge_base_rag.models import CorpusDocument, EvalQuestion

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _write_fixture(root: Path) -> Path:
    (root / "corpus").mkdir(parents=True)
    (root / "queries").mkdir()
    (root / "data").mkdir()
    pq.write_table(
        pa.table(
            {
                "_id": ["d1", "d2", "d3", "d4", "d5"],
                "text": ["一", "二", "三", "四", "五"],
                "title": ["", "", "", "", ""],
            }
        ),
        root / "corpus/dev-00000-of-00001.parquet",
    )
    pq.write_table(
        pa.table({"_id": ["q1", "q2", "q3"], "text": ["问题一", "问题二", "问题三"]}),
        root / "queries/dev-00000-of-00001.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "query-id": ["q1", "q1", "q2", "q3"],
                "corpus-id": ["d1", "d2", "d3", "d4"],
                "score": [1, 1, 1, 1],
            }
        ),
        root / "data/dev-00000-of-00001.parquet",
    )
    return root


def test_prepare_maps_parquet_to_shared_contract(tmp_path: Path) -> None:
    prepared = DuReaderRetrievalAdapter().prepare(
        DatasetConfig(adapter="dureader_retrieval"),
        work_dir=tmp_path / "work",
        source_dir=_write_fixture(tmp_path / "raw"),
    )

    assert prepared.dataset_name == "DuRetrieval"
    assert prepared.dataset_version == "local"
    assert set(prepared.dataset_sha256) == {"corpus", "queries", "relevance"}
    assert len(prepared.documents) == 5
    assert prepared.sampling["background_pool_size"] == 1
    assert prepared.documents[0].relative_path == "documents/d1.md"
    assert prepared.documents[0].content_bytes == "一".encode()
    assert prepared.documents[0].title is None
    assert prepared.questions[0].reference_doc_ids == ["d1", "d2"]
    assert prepared.questions[0].metadata["relevance_grades"] == {"d1": 1, "d2": 1}
    assert prepared.sampling["relevance_score_rule"] == "score == 1"


@pytest.mark.parametrize("sample_queries", [3, 4])
def test_all_queries_still_honor_the_background_pool(tmp_path: Path, sample_queries: int) -> None:
    prepared = DuReaderRetrievalAdapter().prepare(
        DatasetConfig(adapter="dureader_retrieval", sample_queries=sample_queries, background_pool_size=0),
        work_dir=tmp_path / "work",
        source_dir=_write_fixture(tmp_path / "raw"),
    )

    assert len(prepared.questions) == 3
    assert {d.doc_id for d in prepared.documents} == {"d1", "d2", "d3", "d4"}
    assert prepared.sampling["background_pool_size"] == 0
    assert prepared.sampling["positive_docs"] == 4


def test_explicit_pool_must_fit_even_when_all_queries_are_selected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="background_pool_size"):
        DuReaderRetrievalAdapter().prepare(
            DatasetConfig(adapter="dureader_retrieval", background_pool_size=2),
            work_dir=tmp_path / "work",
            source_dir=_write_fixture(tmp_path / "raw"),
        )


def test_cached_files_must_match_the_pinned_revision(tmp_path: Path) -> None:
    cache_dir = _write_fixture(tmp_path / "cache")
    with pytest.raises(ValueError, match="SHA-256"):
        DuReaderRetrievalAdapter().prepare(
            DatasetConfig(adapter="dureader_retrieval", cache_dir=str(cache_dir)), work_dir=tmp_path / "work"
        )


def test_local_queries_without_a_positive_are_rejected_before_sampling(tmp_path: Path) -> None:
    raw = _write_fixture(tmp_path / "raw")
    path = raw / "data/dev-00000-of-00001.parquet"
    pq.write_table(pq.read_table(path).slice(0, 3), path)
    with pytest.raises(ValueError, match="q3"):
        DuReaderRetrievalAdapter().prepare(
            DatasetConfig(adapter="dureader_retrieval", sample_queries=1, background_pool_size=0),
            work_dir=tmp_path / "work",
            source_dir=raw,
        )


def test_query_sampling_keeps_all_positives_and_is_reproducible(tmp_path: Path) -> None:
    raw = _write_fixture(tmp_path / "raw")
    config = DatasetConfig(adapter="dureader_retrieval", sample_queries=2, background_pool_size=1, seed=42)
    adapter = DuReaderRetrievalAdapter()
    first = adapter.prepare(config, work_dir=tmp_path / "work-1", source_dir=raw)
    second = adapter.prepare(config, work_dir=tmp_path / "work-2", source_dir=raw)

    assert [doc.doc_id for doc in first.documents] == [doc.doc_id for doc in second.documents]
    assert [question.query_id for question in first.questions] == [question.query_id for question in second.questions]
    selected_doc_ids = {doc.doc_id for doc in first.documents}
    for question in first.questions:
        assert set(question.reference_doc_ids) <= selected_doc_ids
    assert first.sampling["background_pool_size"] == 1


def test_prepare_renders_non_empty_title_without_rewriting_passage(tmp_path: Path) -> None:
    raw = _write_fixture(tmp_path / "raw")
    pq.write_table(
        pa.table(
            {
                "_id": ["d1", "d2", "d3", "d4", "d5"],
                "text": ["正文", "二", "三", "四", "五"],
                "title": ["标题", "", "", "", ""],
            }
        ),
        raw / "corpus/dev-00000-of-00001.parquet",
    )

    prepared = DuReaderRetrievalAdapter().prepare(
        DatasetConfig(adapter="dureader_retrieval"),
        work_dir=tmp_path / "work",
        source_dir=raw,
    )

    assert prepared.documents[0].content_bytes == "# 标题\n\n正文".encode()
    assert prepared.documents[1].content_bytes == "二".encode()


def test_sampling_defaults_avoid_full_duretrieval_corpus() -> None:
    documents = [
        CorpusDocument(doc_id=f"d{index}", relative_path=f"{index}.md", content_bytes=b"x") for index in range(1201)
    ]
    questions = [
        EvalQuestion(
            query_id=f"q{index}",
            question=f"question {index}",
            reference_doc_ids=[f"d{index}"],
            has_answer=True,
        )
        for index in range(201)
    ]

    selected_documents, selected_questions, sampling = DuReaderRetrievalAdapter._sample(
        documents, questions, sample_queries=None, background_pool_size=None, seed=42
    )

    assert len(selected_questions) == 200
    assert len(selected_documents) == 1200
    assert sampling["mode"] == "query_sample"
    assert sampling["requested_sample_queries"] == 200
    assert sampling["background_pool_size"] == 1000


def test_sampling_allows_background_pool_override_with_default_query_sample() -> None:
    documents = [
        CorpusDocument(doc_id=f"d{index}", relative_path=f"{index}.md", content_bytes=b"x") for index in range(301)
    ]
    questions = [
        EvalQuestion(
            query_id=f"q{index}",
            question=f"question {index}",
            reference_doc_ids=[f"d{index}"],
            has_answer=True,
        )
        for index in range(201)
    ]

    _, selected_questions, sampling = DuReaderRetrievalAdapter._sample(
        documents, questions, sample_queries=None, background_pool_size=10, seed=42
    )

    assert len(selected_questions) == 200
    assert sampling["requested_sample_queries"] == 200
    assert sampling["background_pool_size"] == 10
