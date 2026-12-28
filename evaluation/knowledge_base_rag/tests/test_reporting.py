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

"""Offline tests for report generation and ``kb-rag-eval`` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("ir_measures")
pytest.importorskip("rapidfuzz")
pytest.importorskip("yaml")

from powercontext_eval_knowledge_base_rag.cli import app
from powercontext_eval_knowledge_base_rag.models import (
    REPORT_SCHEMA,
    EvalQuestion,
    IngestFailure,
    RetrievalHit,
    RetrievalTrace,
    RunManifest,
    write_manifest_json,
    write_questions_jsonl,
    write_traces_jsonl,
)

runner = CliRunner()


def _seed_work_dir(work_dir: Path) -> None:
    questions = [
        EvalQuestion(
            query_id="q1",
            question="Which company acquired Beta Labs?",
            reference_doc_ids=["d1"],
            reference_contexts=["Acme acquired Beta Labs in 2024."],
            question_type="inference_query",
        ),
        EvalQuestion(
            query_id="q2",
            question="知识库默认采用什么分片参数？",
            reference_doc_ids=["d2"],
            reference_contexts=["默认分片上限为 360 字符。"],
            question_type="comparison_query",
        ),
        EvalQuestion(
            query_id="q3_fail",
            question="Query whose gold doc failed ingestion",
            reference_doc_ids=["d_fail"],
            reference_contexts=["Failed document sentence."],
            question_type="inference_query",
        ),
        EvalQuestion(
            query_id="q_null",
            question="Question with no evidence",
            reference_doc_ids=[],
            has_answer=False,
            question_type="null_query",
        ),
    ]
    write_questions_jsonl(questions, work_dir / "questions.jsonl")

    traces = [
        RetrievalTrace(
            query_id="q1",
            mode="hybrid",
            top_k=5,
            latency_ms=18.2,
            hits=[
                RetrievalHit(chunk_id="c1", document_id="srv_d1", score=0.91, text="Acme acquired Beta Labs in 2024.")
            ],
            retrieved_context_ids=["d1"],
            retrieved_contexts=["Acme acquired Beta Labs in 2024."],
        ),
        # Gold doc d2 recalled, but delivered context truncated away the evidence sentence.
        RetrievalTrace(
            query_id="q2",
            mode="hybrid",
            top_k=5,
            latency_ms=22.4,
            hits=[RetrievalHit(chunk_id="c2", document_id="srv_d2", score=0.77, text="介绍部分，无具体数字。")],
            retrieved_context_ids=["d2"],
            retrieved_contexts=["介绍部分，无具体数字。"],
        ),
        RetrievalTrace(
            query_id="q3_fail",
            mode="hybrid",
            top_k=5,
            latency_ms=11.0,
            hits=[],
            retrieved_context_ids=[],
            retrieved_contexts=[],
            gold_docs_ingested=False,
        ),
        RetrievalTrace(
            query_id="q_null",
            mode="hybrid",
            top_k=5,
            latency_ms=9.5,
            hits=[RetrievalHit(chunk_id="c9", document_id="srv_d1", score=0.25, text="noise")],
            retrieved_context_ids=["d1"],
            retrieved_contexts=["noise"],
        ),
    ]
    write_traces_jsonl(traces, work_dir / "retrieval_trace.jsonl")

    manifest = RunManifest(
        git_commit="1be6ec955",
        database_backend="sqlite",
        embedding_model="BAAI/bge-small-zh-v1.5",
        embedding_revision="46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59",
        chunking={"max_chars": 360, "overlap": 40},
        dataset_name="MultiHop-RAG",
        dataset_version="smoke-fixture",
        dataset_license="ODC-BY",
        sampling={"sample_docs": 3, "seed": 42},
        total_documents=3,
    )
    write_manifest_json(manifest, work_dir / "manifest.json")

    failures = [IngestFailure(doc_id="d_fail", relative_path="fail.md", error="422 invalid utf-8")]
    (work_dir / "ingest_failures.json").write_text(
        json.dumps([f.model_dump(mode="json") for f in failures], ensure_ascii=False),
        encoding="utf-8",
    )


def test_cli_score_produces_json_and_markdown_reports(tmp_path: Path) -> None:
    _seed_work_dir(tmp_path)

    result = runner.invoke(
        app,
        [
            "score",
            "--work-dir",
            str(tmp_path),
            "--paper-protocol",
            "--metric",
            "recall",
            "--metric",
            "mrr",
            "--metric",
            "hit",
        ],
    )
    assert result.exit_code == 0, result.output
    cli_out = json.loads(result.stdout)
    assert cli_out["schema"] == REPORT_SCHEMA
    assert cli_out["configs_scored"] == 1

    json_path = tmp_path / "report.json"
    md_path = tmp_path / "report.md"
    assert json_path.is_file()
    assert md_path.is_file()

    raw_json_text = json_path.read_text(encoding="utf-8")
    # UTF-8 Chinese characters must be written literally, not Unicode-escaped.
    assert "知识库默认采用什么分片参数？" in raw_json_text
    assert "\\u" not in raw_json_text

    payload = json.loads(raw_json_text)
    assert payload["schema"] == REPORT_SCHEMA
    assert payload["manifest"]["ir_measures_version"]
    assert payload["manifest"]["ir_provider"]
    assert payload["ingest_summary"]["failed_documents"] == 1
    assert payload["ingest_summary"]["affected_query_ids"] == ["q3_fail"]

    cfg_entry = payload["metrics_by_config"][0]
    assert cfg_entry["config_key"] == "hybrid@k=5"
    assert cfg_entry["num_queries"] == 3
    assert cfg_entry["metrics"]["R@5"] == pytest.approx(2.0 / 3.0)
    assert cfg_entry["metrics_excluding_ingest_failures"]["R@5"] == pytest.approx(1.0)
    assert cfg_entry["empty_result_queries"]["query_ids"] == ["q3_fail"]

    assert payload["unanswerable_slice"]["hybrid@k=5"]["total_queries"] == 1
    assert payload["evidence_diagnostics"]["hybrid@k=5"]["exact_count"] == 1
    assert payload["evidence_diagnostics"]["hybrid@k=5"]["doc_recalled_missing_query_ids"] == ["q2"]
    assert "hybrid@k=5" in payload["paper_protocol"]

    bad_cases = payload["bad_cases"]["hybrid@k=5"]
    bad_by_id = {case["query_id"]: case for case in bad_cases}
    assert "empty_result" in bad_by_id["q3_fail"]["reasons"]
    assert "doc_recalled_evidence_missing" in bad_by_id["q2"]["reasons"]

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Document-Level IR Metrics" in md_text
    assert "## Breakdown by `question_type`" in md_text
    assert "## Paper Protocol Reference" in md_text
    assert "## Appendix A: Ingest Summary & Failures" in md_text
    assert "## Appendix B: Empty Result Queries" in md_text
    assert "## Appendix C: Unanswerable Slice" in md_text
    assert "## Appendix D: Evidence-Sentence Diagnostics" in md_text
    assert "## Appendix E: Bad Case Samples" in md_text
    assert "知识库默认采用什么分片参数？" in md_text


def test_cli_validate_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "valid.yaml"
    cfg_path.write_text(
        "dataset:\n  adapter: multihop_rag\nserver:\n  base_url: http://127.0.0.1:8123\n",
        encoding="utf-8",
    )
    ok = runner.invoke(app, ["validate-config", "--config", str(cfg_path)])
    assert ok.exit_code == 0, ok.output
    parsed = json.loads(ok.stdout)
    assert parsed["dataset"]["adapter"] == "multihop_rag"

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        "dataset:\n  adapter: multihop_rag\nserver:\n  base_url: http://127.0.0.1:8123\n  api_key: secret\n",
        encoding="utf-8",
    )
    fail = runner.invoke(app, ["validate-config", "--config", str(bad_cfg)])
    assert fail.exit_code == 1
