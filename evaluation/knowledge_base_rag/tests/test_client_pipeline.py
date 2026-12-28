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

"""Offline end-to-end tests for KnowledgeBaseClient and prepare -> run -> score pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("ir_measures")
pytest.importorskip("rapidfuzz")

from powercontext_eval_knowledge_base_rag.client import KnowledgeBaseAPIError, KnowledgeBaseClient
from powercontext_eval_knowledge_base_rag.config import (
    ChunkingConfig,
    DatasetConfig,
    EvalConfig,
    KnowledgeBaseConfig,
    RetrievalConfig,
    ServerConfig,
)
from powercontext_eval_knowledge_base_rag.models import (
    REPORT_SCHEMA,
    load_doc_id_map_json,
    load_ingest_failures_json,
    load_manifest_json,
    load_questions_jsonl,
    load_traces_jsonl,
)
from powercontext_eval_knowledge_base_rag.pipeline import (
    assemble_delivered_contexts,
    prepare_dataset,
    run_evaluation,
)
from powercontext_eval_knowledge_base_rag.reporting import build_report, write_report_artifacts


class _FakeKBServer:
    """In-memory mock of ``/v1/plugins/knowledge-base/api`` matching production contracts."""

    def __init__(self, *, fail_relative_paths: set[str] | None = None, fail_first_default_space: bool = False) -> None:
        self.fail_relative_paths = fail_relative_paths or set()
        self.fail_first_default_space = fail_first_default_space
        self.default_space_calls = 0
        self.settings_version = 1
        self.chunking: dict[str, Any] = {
            "max_chars": 360,
            "overlap": 40,
            "table_row_mode": "packed",
            "max_chunks_per_doc": 2000,
        }
        self.docs_by_id: dict[str, dict[str, Any]] = {}
        self.poll_counts: dict[str, int] = {}
        self.requests_by_id: dict[str, dict[str, Any]] = {}
        self.seen_auth_headers: list[str | None] = []
        self.patch_calls: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.seen_auth_headers.append(request.headers.get("Authorization"))
        prefix = "/v1/plugins/knowledge-base/api"
        path = request.url.path
        assert path.startswith(prefix), f"Unexpected path {path}"
        rel = path[len(prefix) :]

        if request.method == "GET" and rel == "/me/default-space":
            self.default_space_calls += 1
            if self.fail_first_default_space and self.default_space_calls == 1:
                return httpx.Response(503, text="temporarily unavailable")
            return httpx.Response(200, json={"space_scope_id": "space_eval", "available": True, "version": 1})

        if request.method == "POST" and rel == "/knowledge-bases":
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "scope_id": "kb_scope_1",
                    "space_scope_id": body["space_scope_id"],
                    "version": self.settings_version,
                    "value": {
                        "title": body["title"],
                        "chunking": self.chunking,
                        "embedding_profile": {
                            "model": "BAAI/bge-small-zh-v1.5",
                            "revision": "46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59",
                        },
                    },
                },
            )

        if request.method == "GET" and rel == "/scopes/kb_scope_1/settings":
            return httpx.Response(
                200,
                json={
                    "scope_id": "kb_scope_1",
                    "space_scope_id": "space_eval",
                    "version": self.settings_version,
                    "value": {
                        "chunking": self.chunking,
                        "embedding_profile": {
                            "model": "BAAI/bge-small-zh-v1.5",
                            "revision": "46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59",
                        },
                    },
                },
            )

        if request.method == "PATCH" and rel == "/scopes/kb_scope_1/settings":
            body = json.loads(request.content)
            self.patch_calls.append(body)
            if body["version"] != self.settings_version:
                return httpx.Response(409, text="Settings version mismatch")
            self.settings_version += 1
            self.chunking = dict(body["chunking"])
            return httpx.Response(
                200,
                json={
                    "scope_id": "kb_scope_1",
                    "space_scope_id": "space_eval",
                    "version": self.settings_version,
                    "value": {
                        "chunking": self.chunking,
                        "embedding_profile": {
                            "model": "BAAI/bge-small-zh-v1.5",
                            "revision": "46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59",
                        },
                    },
                },
            )

        if request.method == "POST" and rel == "/scopes/kb_scope_1/uploads":
            relative_path = request.url.params["relative_path"]
            idem_key = request.url.params["idempotency_key"]
            assert request.headers.get("Content-Type") == "application/octet-stream"
            text = request.content.decode("utf-8")
            doc_num = len(self.docs_by_id) + 1
            srv_doc_id = f"srv_doc_{doc_num}"
            req_id = f"req_{idem_key[:12]}"
            max_chars = int(self.chunking["max_chars"])
            chunks = [
                {"chunk_id": f"{srv_doc_id}_c{i}", "text": text[i : i + max_chars]}
                for i in range(0, max(len(text), 1), max_chars)
            ]
            self.docs_by_id[srv_doc_id] = {
                "document_id": srv_doc_id,
                "relative_path": relative_path,
                "text": text,
                "chunks": chunks,
                "failed": relative_path in self.fail_relative_paths,
            }
            self.requests_by_id[req_id] = {"document_id": srv_doc_id, "relative_path": relative_path}
            self.poll_counts[req_id] = 0
            return httpx.Response(
                200,
                json={"request_id": req_id, "document_id": srv_doc_id, "accepted": True},
            )

        if request.method == "GET" and rel.startswith("/scopes/kb_scope_1/imports/"):
            req_id = rel.rsplit("/", 1)[-1]
            self.poll_counts[req_id] += 1
            meta = self.requests_by_id[req_id]
            doc = self.docs_by_id[meta["document_id"]]
            if self.poll_counts[req_id] == 1:
                return httpx.Response(
                    200,
                    json={
                        "request_id": req_id,
                        "document_id": meta["document_id"],
                        "relative_path": meta["relative_path"],
                        "published_revision": None,
                        "state": "processing",
                        "error": None,
                    },
                )
            if doc["failed"]:
                return httpx.Response(
                    200,
                    json={
                        "request_id": req_id,
                        "document_id": meta["document_id"],
                        "relative_path": meta["relative_path"],
                        "published_revision": None,
                        "state": "failed",
                        "error": "simulated parse failure",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "request_id": req_id,
                    "document_id": meta["document_id"],
                    "relative_path": meta["relative_path"],
                    "published_revision": 1,
                    "state": "completed",
                    "error": None,
                },
            )

        if request.method == "GET" and rel.endswith("/chunks"):
            srv_doc_id = rel.split("/")[4]
            doc = self.docs_by_id[srv_doc_id]
            items = [{"chunk_id": c["chunk_id"]} for c in doc["chunks"]]
            return httpx.Response(200, json={"items": items, "total": len(items), "next_offset": None})

        if request.method == "POST" and rel.endswith("/chunks/batch-get"):
            srv_doc_id = rel.split("/")[4]
            body = json.loads(request.content)
            wanted = set(body["chunk_ids"])
            doc = self.docs_by_id[srv_doc_id]
            items = [c for c in doc["chunks"] if c["chunk_id"] in wanted]
            return httpx.Response(200, json={"items": items})

        if request.method == "POST" and rel == "/scopes/kb_scope_1/retrieve":
            body = json.loads(request.content)
            query = str(body["query"]).lower()
            limit = int(body["limit"])
            expand_document = bool(body.get("expand_document", True))

            hits: list[dict[str, Any]] = []
            for doc in self.docs_by_id.values():
                if doc["failed"]:
                    continue
                first_chunk = doc["chunks"][0]
                score = 0.0
                for token in query.split():
                    if len(token) >= 3 and token in doc["text"].lower():
                        score += 1.0
                if score > 0:
                    hit: dict[str, Any] = {
                        "scope_id": "kb_scope_1",
                        "document": {"artifact_id": doc["document_id"], "revision": 1},
                        "relative_path": doc["relative_path"],
                        "chunk_id": first_chunk["chunk_id"],
                        "text": first_chunk["text"],
                        "score": score,
                        "heading_path": ["Headline"],
                        "section_key": "sec_1",
                        "match_reasons": [body["mode"]],
                    }
                    if expand_document and len(doc["chunks"]) > 1:
                        hit["document_matches"] = [
                            {"chunk_id": c["chunk_id"], "text": c["text"]} for c in doc["chunks"][1:3]
                        ]
                    hits.append(hit)
            hits.sort(key=lambda item: (-item["score"], item["chunk_id"]))
            return httpx.Response(
                200,
                json={"space_scope_id": "space_eval", "scope_ids": ["kb_scope_1"], "hits": hits[:limit]},
            )

        return httpx.Response(404, text=f"Unhandled route: {request.method} {rel}")


def _write_small_multihop_raw(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    corpus = [
        {
            "title": "Alpha Deal",
            "body": "Intro text.\n\n" + ("Background padding. " * 12) + "\n\nAlpha acquired Gamma in 2024.",
            "url": "https://example.com/alpha",
            "source": "Reuters",
            "published_at": "2024-03-01",
        },
        {
            "title": "Beta Deal",
            "body": "Beta partnered with Delta in 2024.",
            "url": "https://example.com/beta",
            "source": "Bloomberg",
            "published_at": "2024-03-02",
        },
        {
            "title": "Corrupt Article",
            "body": "Epsilon failed ingestion during upload.",
            "url": "https://example.com/corrupt",
            "source": "TechNews",
            "published_at": "2024-03-03",
        },
    ]
    queries = [
        {
            "query": "Did Alpha acquire Gamma and did Beta partner with Delta?",
            "answer": "Yes",
            "question_type": "comparison_query",
            "evidence_list": [
                {"url": "https://example.com/alpha", "fact": "Alpha acquired Gamma in 2024."},
                {"url": "https://example.com/beta", "fact": "Beta partnered with Delta in 2024."},
            ],
        },
        {
            "query": "What happened to Epsilon?",
            "answer": "Failed",
            "question_type": "inference_query",
            "evidence_list": [
                {"url": "https://example.com/corrupt", "fact": "Epsilon failed ingestion during upload."}
            ],
        },
        {
            "query": "What did Zeta announce?",
            "answer": "Insufficient information.",
            "question_type": "null_query",
            "evidence_list": [],
        },
    ]
    (root / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
    (root / "MultiHopRAG.json").write_text(json.dumps(queries), encoding="utf-8")
    return root


def test_end_to_end_prepare_run_score_against_mock_kb_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KB_TOKEN", "secret-eval-token")
    raw_dir = _write_small_multihop_raw(tmp_path / "raw")
    work_dir = tmp_path / "work"

    cfg = EvalConfig(
        dataset=DatasetConfig(adapter="multihop_rag", seed=42),
        server=ServerConfig(base_url="http://mock.local:8123", api_key_env="TEST_KB_TOKEN"),
        knowledge_base=KnowledgeBaseConfig(chunking=ChunkingConfig(max_chars=240, overlap=20)),
        retrieval=RetrievalConfig(modes=["fts", "hybrid"], top_k=[3], expand_document=True),
    )

    prepared = prepare_dataset(cfg, work_dir, source_dir=raw_dir)
    corrupt_rel_path = next(doc.relative_path for doc in prepared.documents if doc.title == "Corrupt Article")

    fake_server = _FakeKBServer(fail_relative_paths={corrupt_rel_path}, fail_first_default_space=True)
    transport = httpx.MockTransport(fake_server.handler)

    with KnowledgeBaseClient(cfg.server, transport=transport, max_retries=2, retry_backoff_seconds=0.0) as client:
        summary = run_evaluation(
            cfg,
            work_dir,
            client=client,
            inspect_chunks_sample=10,
            poll_interval_seconds=0.01,
            import_timeout_seconds=10.0,
        )

    # Verify auth header injection and transient 503 retry worked.
    assert fake_server.default_space_calls == 2
    assert all(h == "Bearer secret-eval-token" for h in fake_server.seen_auth_headers)
    assert len(fake_server.patch_calls) == 1
    assert fake_server.patch_calls[0]["chunking"]["max_chars"] == 240

    assert summary.scope_id == "kb_scope_1"
    assert summary.total_documents == 3
    assert summary.ingested_documents == 2
    assert summary.failed_documents == 1
    assert summary.total_traces == 6  # 2 modes * 1 top_k * 3 questions
    assert summary.chunk_stats["docs_inspected"] == 2
    assert summary.chunk_stats["total_chunks"] >= 3
    assert (work_dir / "chunk_stats.json").is_file()

    # Now run completely offline scoring on the generated artifacts.
    questions = load_questions_jsonl(work_dir / "questions.jsonl")
    traces = load_traces_jsonl(work_dir / "retrieval_trace.jsonl")
    manifest = load_manifest_json(work_dir / "manifest.json")
    failures = load_ingest_failures_json(work_dir / "ingest_failures.json")
    doc_map = load_doc_id_map_json(work_dir / "doc_id_map.json")

    assert manifest.embedding_model == "BAAI/bge-small-zh-v1.5"
    assert manifest.chunking["max_chars"] == 240
    assert manifest.published_revisions == [1]

    report = build_report(
        questions,
        traces,
        manifest=manifest,
        ingest_failures=failures,
        doc_id_map=doc_map,
        paper_protocol_enabled=True,
    )
    json_path, md_path = write_report_artifacts(report, work_dir)
    assert json_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema"] == REPORT_SCHEMA
    assert payload["ingest_summary"]["failed_documents"] == 1
    assert len(payload["metrics_by_config"]) == 2
    # For hybrid@k=3: q0 recalls both Alpha and Beta (R@3=1.0), q1 failed ingestion (R@3=0.0) -> mean 0.5,
    # while metrics_excluding_ingest_failures recovers 1.0!
    hybrid_entry = next(e for e in payload["metrics_by_config"] if e["config_key"] == "hybrid@k=3")
    assert hybrid_entry["metrics"]["R@3"] == pytest.approx(0.5)
    assert hybrid_entry["metrics_excluding_ingest_failures"]["R@3"] == pytest.approx(1.0)
    # expand_document=True pulled Alpha's second chunk into delivered_contexts -> exact evidence match!
    assert payload["evidence_diagnostics"]["hybrid@k=3"]["exact_count"] == 2
    assert payload["unanswerable_slice"]["hybrid@k=3"]["total_queries"] == 1


def test_assemble_delivered_contexts_respects_context_max_chars_and_expansion() -> None:
    raw_hits = [
        {
            "document": {"artifact_id": "srv_1", "revision": 1},
            "relative_path": "news/a.md",
            "chunk_id": "c1",
            "text": "Primary chunk text.",
            "score": 0.9,
            "document_matches": [{"chunk_id": "c2", "text": "Expanded doc match."}],
        },
        {
            "document": {"artifact_id": "srv_1", "revision": 1},
            "relative_path": "news/a.md",
            "chunk_id": "c3",
            "text": "Second hit from same doc.",
            "score": 0.8,
        },
    ]
    parsed, doc_ids, contexts = assemble_delivered_contexts(
        raw_hits,
        doc_id_map={"srv_1": "mh_doc_1"},
        context_max_chars=25,
    )
    assert doc_ids == ["mh_doc_1"]
    assert len(parsed) == 2
    assert len(contexts) == 1
    assert len(contexts[0]) == 25
    assert contexts[0].startswith("Primary chunk text.")


def test_client_raises_on_422_without_retrying() -> None:
    calls = 0

    def _reject(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(422, text="invalid payload")

    cfg = ServerConfig(base_url="http://mock.local:8123")
    with (
        KnowledgeBaseClient(cfg, transport=httpx.MockTransport(_reject), max_retries=3) as client,
        pytest.raises(KnowledgeBaseAPIError) as exc_info,
    ):
        client.get_default_space()
    assert exc_info.value.status_code == 422
    assert calls == 1
