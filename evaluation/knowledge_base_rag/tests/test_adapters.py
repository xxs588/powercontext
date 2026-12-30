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

"""Offline unit tests for dataset adapters, MultiHop-RAG normalization, and deterministic sampling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from powercontext_eval_knowledge_base_rag.adapters import (
    AdapterCapabilities,
    MultiHopRAGAdapter,
    PreparedDataset,
    get_adapter,
    get_adapter_capabilities,
    list_adapters,
    register_adapter,
    sample_queries_with_background_pool,
)
from powercontext_eval_knowledge_base_rag.adapters.multihop_rag import (
    doc_id_from_url,
    render_multihop_markdown,
)
from powercontext_eval_knowledge_base_rag.cli import app
from powercontext_eval_knowledge_base_rag.config import DatasetConfig, EvalConfig, ServerConfig, load_config
from powercontext_eval_knowledge_base_rag.models import (
    CorpusDocument,
    EvalQuestion,
    load_manifest_json,
    load_questions_jsonl,
)
from powercontext_eval_knowledge_base_rag.pipeline import prepare_dataset

runner = CliRunner()


def _write_multihop_fixture(root: Path, *, num_articles: int = 8) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    corpus = []
    for idx in range(num_articles):
        fact = f"Company {idx} launched Product {idx} on 2024-01-{idx + 10:02d}."
        corpus.append(
            {
                "title": f"Article {idx} Headline",
                "body": f"Opening paragraph for article {idx}.\n\n{fact}\n\nClosing sentence.",
                "url": f"https://Example.com/news/article-{idx}/",
                "source": f"NewsWire {idx % 3}",
                "published_at": f"2024-01-{idx + 10:02d}T12:00:00Z",
                "author": f"Author {idx}",
                "category": "tech",
            }
        )

    queries = [
        {
            "query": "Which products did Company 0 and Company 1 launch according to NewsWire?",
            "answer": "Product 0 and Product 1",
            "question_type": "comparison_query",
            "evidence_list": [
                {
                    "url": "https://example.com/news/article-0",
                    "fact": "Company 0 launched Product 0 on 2024-01-10.",
                },
                {
                    "url": "https://example.com/news/article-1/",
                    "fact": "Company 1 launched Product 1 on 2024-01-11.",
                },
            ],
        },
        {
            "query": "When did Company 2 launch Product 2?",
            "answer": "2024-01-12",
            "question_type": "temporal_query",
            "evidence_list": [
                {
                    "url": "https://example.com/news/article-2/",
                    "fact": "Company 2 launched Product 2 on 2024-01-12.",
                }
            ],
        },
        {
            "query": "Which product did Company 3 and Company 4 jointly announce?",
            "answer": "Yes",
            "question_type": "inference_query",
            "evidence_list": [
                {
                    "url": "https://example.com/news/article-3/",
                    "fact": "Company 3 launched Product 3 on 2024-01-13.",
                },
                {
                    "url": "https://example.com/news/article-4/",
                    "fact": "Company 4 launched Product 4 on 2024-01-14.",
                },
            ],
        },
        {
            "query": "What did Company 999 announce in 2030?",
            "answer": "Insufficient information.",
            "question_type": "null_query",
            "evidence_list": [],
        },
    ]

    (root / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "MultiHopRAG.json").write_text(json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8")
    return root


def test_multihop_markdown_preserves_metadata_and_verbatim_body() -> None:
    article = {
        "title": "Market Update",
        "source": "TechCrunch",
        "published_at": "2024-02-01T08:00:00Z",
        "body": "Paragraph 1.\n\nExact fact stays untouched.",
    }
    rendered = render_multihop_markdown(article)
    assert rendered.startswith("# Market Update\n\nSource: TechCrunch\nPublished: 2024-02-01T08:00:00Z\n\n")
    assert rendered.endswith("Paragraph 1.\n\nExact fact stays untouched.")


def test_multihop_adapter_prepare_validates_and_normalizes(tmp_path: Path) -> None:
    raw_dir = _write_multihop_fixture(tmp_path / "raw")
    adapter = MultiHopRAGAdapter()
    prepared = adapter.prepare(
        DatasetConfig(adapter="multihop_rag", seed=42),
        work_dir=tmp_path / "work",
        source_dir=raw_dir,
    )

    assert prepared.dataset_name == "MultiHop-RAG"
    assert prepared.dataset_license == "ODC-BY"
    assert set(prepared.dataset_sha256.keys()) == {"corpus.json", "MultiHopRAG.json"}
    assert len(prepared.documents) == 8
    assert len(prepared.questions) == 4

    q0 = prepared.questions[0]
    assert q0.has_answer is True
    assert q0.reference_doc_ids == [
        doc_id_from_url("https://example.com/news/article-0"),
        doc_id_from_url("https://example.com/news/article-1"),
    ]
    assert len(q0.reference_contexts) == 2

    q_null = prepared.questions[3]
    assert q_null.has_answer is False
    assert q_null.reference_doc_ids == []
    assert q_null.reference_contexts == []


def test_multihop_adapter_rejects_alignment_violations(tmp_path: Path) -> None:
    adapter = MultiHopRAGAdapter()

    # 1. Duplicate URL in corpus
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    (dup_dir / "corpus.json").write_text(
        json.dumps(
            [
                {"title": "A", "body": "text", "url": "https://example.com/a/"},
                {"title": "B", "body": "text", "url": "https://EXAMPLE.com/a"},
            ]
        ),
        encoding="utf-8",
    )
    (dup_dir / "MultiHopRAG.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate article URL"):
        adapter.prepare(DatasetConfig(adapter="multihop_rag"), work_dir=tmp_path / "w1", source_dir=dup_dir)

    # 2. Evidence URL missing from corpus
    missing_url_dir = _write_multihop_fixture(tmp_path / "missing_url", num_articles=2)
    (missing_url_dir / "MultiHopRAG.json").write_text(
        json.dumps(
            [
                {
                    "query": "Q",
                    "answer": "A",
                    "question_type": "inference_query",
                    "evidence_list": [{"url": "https://example.com/does-not-exist", "fact": "x"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not found in corpus.json"):
        adapter.prepare(DatasetConfig(adapter="multihop_rag"), work_dir=tmp_path / "w2", source_dir=missing_url_dir)

    # 3. Evidence fact not a verbatim substring of article body
    bad_fact_dir = _write_multihop_fixture(tmp_path / "bad_fact", num_articles=2)
    (bad_fact_dir / "MultiHopRAG.json").write_text(
        json.dumps(
            [
                {
                    "query": "Q",
                    "answer": "A",
                    "question_type": "inference_query",
                    "evidence_list": [{"url": "https://example.com/news/article-0/", "fact": "Fabricated fact."}],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not a verbatim substring"):
        adapter.prepare(DatasetConfig(adapter="multihop_rag"), work_dir=tmp_path / "w3", source_dir=bad_fact_dir)


def test_deterministic_sample_docs_preserves_all_gold_documents(tmp_path: Path) -> None:
    raw_dir = _write_multihop_fixture(tmp_path / "raw", num_articles=8)
    adapter = MultiHopRAGAdapter()
    cfg = DatasetConfig(adapter="multihop_rag", sample_docs=4, seed=42)

    run1 = adapter.prepare(cfg, work_dir=tmp_path / "w1", source_dir=raw_dir)
    run2 = adapter.prepare(cfg, work_dir=tmp_path / "w2", source_dir=raw_dir)

    assert [d.doc_id for d in run1.documents] == [d.doc_id for d in run2.documents]
    assert [q.query_id for q in run1.questions] == [q.query_id for q in run2.questions]
    assert len(run1.documents) == 4
    assert run1.sampling["mode"] == "sample_docs"
    assert run1.sampling["seed"] == 42

    sampled_doc_ids = {d.doc_id for d in run1.documents}
    answerable_selected = [q for q in run1.questions if q.has_answer]
    assert len(answerable_selected) >= 1
    for q in answerable_selected:
        assert set(q.reference_doc_ids).issubset(sampled_doc_ids)


def test_prepare_dataset_and_cli_prepare_write_expected_artifacts(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    raw_dir = _write_multihop_fixture(tmp_path / "raw", num_articles=5)
    work_dir = tmp_path / "work"
    cfg = EvalConfig(
        dataset=DatasetConfig(adapter="multihop_rag", sample_docs=4, seed=7),
        server=ServerConfig(base_url="http://127.0.0.1:8123"),
    )

    prepared = prepare_dataset(cfg, work_dir, source_dir=raw_dir)
    assert len(prepared.documents) == 4
    assert (work_dir / "corpus_index.jsonl").is_file()
    assert (work_dir / "questions.jsonl").is_file()
    assert (work_dir / "manifest.json").is_file()

    for doc in prepared.documents:
        disk_file = work_dir / "corpus" / doc.relative_path
        assert disk_file.is_file()
        assert disk_file.read_bytes() == doc.content_bytes

    manifest = load_manifest_json(work_dir / "manifest.json")
    assert manifest.dataset_name == "MultiHop-RAG"
    assert manifest.total_documents == 4
    assert len(load_questions_jsonl(work_dir / "questions.jsonl")) == len(prepared.questions)

    # Exercise CLI prepare
    yaml_cfg = tmp_path / "cfg.yaml"
    yaml_cfg.write_text(
        "dataset:\n  adapter: multihop_rag\n  sample_docs: 4\n  seed: 7\nserver:\n  base_url: http://127.0.0.1:8123\n",
        encoding="utf-8",
    )
    cli_work = tmp_path / "cli_work"
    res = runner.invoke(
        app,
        ["prepare", "--config", str(yaml_cfg), "--work-dir", str(cli_work), "--source-dir", str(raw_dir)],
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    assert out["documents"] == 4
    assert (cli_work / "questions.jsonl").is_file()


def test_bundled_multihop_yaml_configs_are_valid() -> None:
    pytest.importorskip("yaml")
    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    smoke = load_config(configs_dir / "multihop_rag_smoke.yaml")
    full = load_config(configs_dir / "multihop_rag.yaml")

    assert smoke.dataset.adapter == "multihop_rag"
    assert smoke.dataset.sample_docs == 30
    assert smoke.dataset.seed == 42
    assert full.dataset.adapter == "multihop_rag"
    assert full.dataset.sample_docs is None
    assert "ndcg" in full.ir.metrics


def test_adapter_registry_custom_registration_and_cli_list_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    from powercontext_eval_knowledge_base_rag.adapters import base as adapter_base

    names = list_adapters()
    assert "multihop_rag" in names
    assert isinstance(get_adapter("multihop_rag"), MultiHopRAGAdapter)
    assert get_adapter_capabilities(get_adapter("multihop_rag")).has_evidence_sentences is True

    # Unknown adapter names must still fail fast at config validation.
    with pytest.raises(ValueError, match="Unknown dataset adapter"):
        DatasetConfig(adapter="nonexistent_dataset")

    # Dynamically registered adapters (even without explicit .capabilities) work seamlessly.
    class _CustomMiniAdapter:
        name = "custom_mini"

        def prepare(
            self,
            config: DatasetConfig,
            *,
            work_dir: Path,
            source_dir: Path | None = None,
        ) -> PreparedDataset:
            return PreparedDataset(
                dataset_name="CustomMini",
                documents=[
                    CorpusDocument(doc_id="c_1", relative_path="docs/c_1.md", content_bytes=b"hello"),
                ],
                questions=[
                    EvalQuestion(query_id="q_1", question="hello?", reference_doc_ids=["c_1"]),
                ],
            )

    monkeypatch.setitem(adapter_base._ADAPTER_REGISTRY, "custom_mini", _CustomMiniAdapter)
    register_adapter("custom_mini", _CustomMiniAdapter)
    cfg = DatasetConfig(adapter="custom_mini")
    assert cfg.adapter == "custom_mini"
    adapter = get_adapter("custom_mini")
    assert get_adapter_capabilities(adapter) == AdapterCapabilities()

    res = runner.invoke(app, ["list-adapters"])
    assert res.exit_code == 0, res.output
    listed = json.loads(res.stdout)
    listed_names = {item["name"] for item in listed}
    assert {"multihop_rag", "custom_mini"}.issubset(listed_names)


def test_sample_queries_with_background_pool_is_deterministic_and_preserves_gold_docs() -> None:
    docs = [
        CorpusDocument(
            doc_id=f"d_{idx}",
            relative_path=f"passages/d_{idx}.md",
            content_bytes=f"Passage {idx}".encode(),
        )
        for idx in range(20)
    ]
    questions = [
        EvalQuestion(query_id="q0", question="Q0", reference_doc_ids=["d_0", "d_1"]),
        EvalQuestion(query_id="q1", question="Q1", reference_doc_ids=["d_2"]),
        EvalQuestion(query_id="q2", question="Q2", reference_doc_ids=["d_3", "d_4"]),
        EvalQuestion(query_id="q3", question="Q3", reference_doc_ids=["d_5"]),
        EvalQuestion(query_id="q_null", question="Unanswerable", reference_doc_ids=[], has_answer=False),
    ]

    s1_docs, s1_qs, meta1 = sample_queries_with_background_pool(
        docs, questions, sample_queries=2, background_pool_size=5, seed=42
    )
    s2_docs, s2_qs, meta2 = sample_queries_with_background_pool(
        docs, questions, sample_queries=2, background_pool_size=5, seed=42
    )

    assert [d.doc_id for d in s1_docs] == [d.doc_id for d in s2_docs]
    assert [q.query_id for q in s1_qs] == [q.query_id for q in s2_qs]
    assert meta1 == meta2
    assert meta1["mode"] == "query_background_pool"
    assert meta1["background_docs"] == 5

    answerable = [q for q in s1_qs if q.has_answer]
    assert len(answerable) == 2
    sampled_doc_ids = {d.doc_id for d in s1_docs}
    gold_doc_ids = {doc_id for q in answerable for doc_id in q.reference_doc_ids}
    assert gold_doc_ids.issubset(sampled_doc_ids)
    assert len(sampled_doc_ids) == len(gold_doc_ids) + 5
