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

"""Unit tests for Phase 1 config and shared data contract models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from powercontext_eval_knowledge_base_rag.config import EvalConfig, load_config
from powercontext_eval_knowledge_base_rag.models import (
    CorpusDocument,
    EvalQuestion,
    IngestFailure,
    IngestMappingEntry,
    RetrievalHit,
    RetrievalTrace,
    RunManifest,
    load_doc_id_map_json,
    load_ingest_failures_json,
    load_manifest_json,
    load_questions_jsonl,
    load_traces_jsonl,
    write_manifest_json,
    write_questions_jsonl,
    write_traces_jsonl,
)


def test_minimal_yaml_config_applies_rfc_defaults(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(
        "dataset:\n  adapter: multihop_rag\n  sample_docs: 30\nserver:\n  base_url: http://127.0.0.1:8123/\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    assert cfg.dataset.adapter == "multihop_rag"
    assert cfg.dataset.sample_docs == 30
    assert cfg.dataset.seed == 42
    assert cfg.server.base_url == "http://127.0.0.1:8123"
    assert cfg.server.api_prefix == "/v1/plugins/knowledge-base/api"
    assert cfg.server.timeout_seconds == 120.0
    assert cfg.retrieval.modes == ["fts", "vector", "hybrid"]
    assert cfg.retrieval.top_k == [3, 5, 10]
    assert cfg.retrieval.expand_document is True
    assert cfg.retrieval.expand_section is False
    assert cfg.retrieval.expand_links == 0
    assert cfg.retrieval.context_max_chars is None
    assert cfg.ir.metrics == ["recall", "precision", "mrr", "map", "hit"]
    assert cfg.effective_cutoffs() == [3, 5, 10]
    assert cfg.evidence_diagnostics.enabled is True
    assert cfg.evidence_diagnostics.threshold == 0.85


def test_dureader_configs_enable_evidence_coverage_reporting() -> None:
    for name in ("dureader_retrieval.yaml", "dureader_retrieval_smoke.yaml"):
        cfg = load_config(Path(__file__).parents[1] / "configs" / name)
        assert cfg.evidence_diagnostics.enabled is True


def test_config_rejects_plaintext_api_key_and_phase2_llm_fields() -> None:
    with pytest.raises(ValidationError):
        EvalConfig.model_validate(
            {
                "dataset": {"adapter": "multihop_rag"},
                "server": {"base_url": "http://127.0.0.1:8123", "api_key": "sk-plaintext"},
            }
        )

    with pytest.raises(ValidationError):
        EvalConfig.model_validate(
            {
                "dataset": {"adapter": "multihop_rag"},
                "server": {"base_url": "http://127.0.0.1:8123"},
                "ragas": {"llm_metrics_enabled": True},
            }
        )

    with pytest.raises(ValidationError):
        EvalConfig.model_validate(
            {
                "dataset": {"adapter": "multihop_rag"},
                "server": {"base_url": "http://127.0.0.1:8123"},
                "generation": {"enabled": True},
            }
        )


def test_chunking_validation_rejects_overlap_ge_max_chars() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        EvalConfig.model_validate(
            {
                "dataset": {"adapter": "dureader_retrieval"},
                "server": {"base_url": "http://127.0.0.1:8123"},
                "knowledge_base": {"chunking": {"max_chars": 360, "overlap": 360}},
            }
        )


def test_run_manifest_rejects_secret_keys_but_allows_env_var_name() -> None:
    manifest = RunManifest(
        dataset_name="MultiHop-RAG",
        extra={"api_key_env": "PC_KB_API_KEY"},
    )
    assert manifest.extra["api_key_env"] == "PC_KB_API_KEY"

    with pytest.raises(ValidationError, match="Secret field"):
        RunManifest(
            dataset_name="MultiHop-RAG",
            extra={"nested": {"api_key": "secret-value"}},
        )


def test_jsonl_and_json_roundtrip_preserves_utf8(tmp_path: Path) -> None:
    doc = CorpusDocument(
        doc_id="doc-zh-1",
        relative_path="news/zh_001.md",
        content_bytes="中文正文".encode(),
        title="测试标题",
    )
    assert doc.doc_id == "doc-zh-1"

    questions = [
        EvalQuestion(
            query_id="q1",
            question="什么是混合检索？",
            reference_doc_ids=["doc-zh-1"],
            reference_contexts=["混合检索结合全文与向量召回。"],
            question_type="inference_query",
            metadata={"relevance_grades": {"doc-zh-1": 2}},
        ),
        EvalQuestion(
            query_id="q_null",
            question="Unanswerable question",
            reference_doc_ids=[],
            has_answer=False,
            question_type="null_query",
        ),
    ]
    q_path = tmp_path / "questions.jsonl"
    write_questions_jsonl(questions, q_path)
    raw_q_text = q_path.read_text(encoding="utf-8")
    assert "什么是混合检索？" in raw_q_text
    assert "\\u" not in raw_q_text
    loaded_q = load_questions_jsonl(q_path)
    assert loaded_q == questions
    assert loaded_q[0].relevance_grades() == {"doc-zh-1": 2}

    traces = [
        RetrievalTrace(
            query_id="q1",
            mode="hybrid",
            top_k=5,
            latency_ms=14.5,
            hits=[RetrievalHit(chunk_id="c1", document_id="srv_1", score=0.9, text="混合检索结合全文与向量召回。")],
            retrieved_context_ids=["doc-zh-1"],
            retrieved_contexts=["混合检索结合全文与向量召回。"],
        )
    ]
    t_path = tmp_path / "retrieval_trace.jsonl"
    write_traces_jsonl(traces, t_path)
    assert load_traces_jsonl(t_path) == traces

    manifest = RunManifest(dataset_name="DuReader-retrieval", dataset_license="academic-only")
    m_path = tmp_path / "manifest.json"
    write_manifest_json(manifest, m_path)
    assert load_manifest_json(m_path) == manifest

    f_path = tmp_path / "ingest_failures.json"
    failures = [IngestFailure(doc_id="d_bad", relative_path="bad.md", error="422 invalid")]
    f_path.write_text(json.dumps([f.model_dump(mode="json") for f in failures]), encoding="utf-8")
    assert load_ingest_failures_json(f_path) == failures

    # Support both flat dict and list of IngestMappingEntry for doc_id_map.json
    flat_map_path = tmp_path / "doc_id_map_flat.json"
    flat_map_path.write_text(json.dumps({"srv_1": "doc-zh-1"}), encoding="utf-8")
    assert load_doc_id_map_json(flat_map_path) == {"srv_1": "doc-zh-1"}

    entries = [IngestMappingEntry(doc_id="doc-zh-1", relative_path="news/zh_001.md", document_id="srv_1")]
    list_map_path = tmp_path / "doc_id_map_list.json"
    list_map_path.write_text(json.dumps([e.model_dump(mode="json") for e in entries]), encoding="utf-8")
    assert load_doc_id_map_json(list_map_path) == {"srv_1": "doc-zh-1", "news/zh_001.md": "doc-zh-1"}
