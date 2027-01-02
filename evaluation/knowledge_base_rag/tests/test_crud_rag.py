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

"""Offline tests for the CRUD-RAG generation benchmark adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from powercontext_eval_knowledge_base_rag.adapters import CRUDRAGAdapter, get_adapter, get_adapter_capabilities
from powercontext_eval_knowledge_base_rag.config import DatasetConfig


def _write_fixture(root: Path) -> Path:
    data_dir = root / "data"
    corpus_dir = data_dir / "80000_docs"
    corpus_dir.mkdir(parents=True)
    (data_dir / "crud_split").mkdir()
    (data_dir / "crud_split" / "split_merged.json").write_text(
        json.dumps(
            {
                "event_summary": [{"event": "事件一", "summary": "摘要一", "type": "doc"}],
                "continuing_writing": [{"beginning": "开头", "continuing": "续写", "type": "gen"}],
                "hallu_modified": [
                    {
                        "newsBeginning": "新闻开头",
                        "hallucinatedContinuation": "错误续写",
                        "hallucinatedMod": "修正后的续写",
                        "type": "kno",
                    }
                ],
                "questanswer_1doc": [{"questions": "问题一", "answers": "答案一", "type": "num"}],
                "questanswer_2docs": [{"questions": "问题二", "answers": "答案二", "type": "num"}],
                "questanswer_3docs": [{"questions": "问题三", "answers": "答案三", "type": "num"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (corpus_dir / "documents_dup_part_1_part_1").write_text("第一篇新闻\n\n第二篇新闻\n", encoding="utf-8")
    return root


def test_crud_rag_adapter_read_subset_and_rejects_other_tasks(tmp_path: Path) -> None:
    source_dir = _write_fixture(tmp_path / "crud")
    prepared = CRUDRAGAdapter().prepare(
        DatasetConfig(adapter="crud_rag", split="read"), work_dir=tmp_path / "work", source_dir=source_dir
    )
    assert [document.content_bytes.decode() for document in prepared.documents] == ["第一篇新闻", "第二篇新闻"]
    assert [document.metadata["source_index"] for document in prepared.documents] == [0, 2]
    assert len(prepared.questions) == 3
    assert all(question.reference_doc_ids == [] for question in prepared.questions)
    with pytest.raises(ValueError, match="Unsupported CRUD-RAG"):
        CRUDRAGAdapter().prepare(
            DatasetConfig(adapter="crud_rag", split="all"), work_dir=tmp_path, source_dir=source_dir
        )


def test_crud_rag_read_alias_and_query_sampling_are_deterministic(tmp_path: Path) -> None:
    source_dir = _write_fixture(tmp_path / "crud")
    config = DatasetConfig(adapter="crud_rag", split="read", sample_queries=2, background_pool_size=1, seed=7)
    first = CRUDRAGAdapter().prepare(config, work_dir=tmp_path / "w1", source_dir=source_dir)
    second = CRUDRAGAdapter().prepare(config, work_dir=tmp_path / "w2", source_dir=source_dir)

    assert [item.query_id for item in first.questions] == [item.query_id for item in second.questions]
    assert [item.doc_id for item in first.documents] == [item.doc_id for item in second.documents]
    assert {item.question_type for item in first.questions} <= {
        "questanswer_1doc",
        "questanswer_2docs",
        "questanswer_3docs",
    }


def test_crud_rag_adapter_splits_official_plain_text_shards_by_line(tmp_path: Path) -> None:
    source_dir = _write_fixture(tmp_path / "crud")
    plain_path = source_dir / "data" / "80000_docs" / "documents_dup_part_2_part_1"
    plain_path.write_text("第一篇纯文本新闻\u2028正文续段\n第二篇纯文本新闻\n", encoding="utf-8")

    prepared = CRUDRAGAdapter().prepare(
        DatasetConfig(adapter="crud_rag", split="read", sample_queries=1),
        work_dir=tmp_path / "work",
        source_dir=source_dir,
    )

    assert len(prepared.documents) == 4
    assert all(document.relative_path.endswith(".md") for document in prepared.documents)
    assert {document.content_bytes.decode() for document in prepared.documents} == {
        "第一篇新闻",
        "第二篇新闻",
        "第一篇纯文本新闻\u2028正文续段",
        "第二篇纯文本新闻",
    }


def test_crud_rag_requires_local_source_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires --source-dir"):
        CRUDRAGAdapter().prepare(DatasetConfig(adapter="crud_rag"), work_dir=tmp_path)


def test_crud_rag_registry_capability_declares_missing_doc_qrels() -> None:
    adapter = get_adapter("crud_rag")
    capabilities = get_adapter_capabilities(adapter)
    assert isinstance(adapter, CRUDRAGAdapter)
    assert capabilities.has_doc_qrels is False
