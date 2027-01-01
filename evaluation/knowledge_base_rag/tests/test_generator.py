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

"""Offline unit tests for Phase 2 fixed external LLM generation (``generator.py``)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from powercontext_eval_knowledge_base_rag.config import EvalConfig
from powercontext_eval_knowledge_base_rag.generator import generate_answers
from powercontext_eval_knowledge_base_rag.models import (
    EvalQuestion,
    RetrievalHit,
    RetrievalTrace,
    RunManifest,
    load_generation_traces_jsonl,
    load_manifest_json,
    write_manifest_json,
    write_questions_jsonl,
    write_traces_jsonl,
)


def _make_config(model: str = "gpt-4o-mini", prompt_version: str = "kb-rag-gen-v1") -> EvalConfig:
    return EvalConfig.model_validate(
        {
            "dataset": {"adapter": "multihop_rag"},
            "server": {"base_url": "http://127.0.0.1:8123"},
            "retrieval": {"modes": ["hybrid"], "top_k": [10]},
            "generation": {
                "enabled": True,
                "prompt_version": prompt_version,
                "concurrency": 2,
                "llm": {
                    "provider": "openai_compatible",
                    "model": model,
                    "api_key_env": "TEST_GEN_API_KEY",
                    "temperature": 0.0,
                    "max_tokens": 256,
                },
            },
        }
    )


def _seed_retrieval_dir(work_dir: Path) -> None:
    questions = [
        EvalQuestion(
            query_id="q1",
            question="Who acquired Beta Labs?",
            reference_doc_ids=["d1"],
            reference_contexts=["Acme acquired Beta Labs in 2024."],
            reference_answer="Acme",
            question_type="inference_query",
        ),
        EvalQuestion(
            query_id="q_empty",
            question="Missing context query",
            reference_doc_ids=["d2"],
            reference_answer="Unknown",
            question_type="temporal_query",
        ),
        EvalQuestion(
            query_id="q_null",
            question="Unanswerable question",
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
            top_k=10,
            hits=[
                RetrievalHit(doc_id="d1", score=0.9, text="Acme acquired Beta Labs in 2024."),
                RetrievalHit(doc_id="d9", score=0.2, text="Distractor chunk."),
            ],
            retrieved_context_ids=["d1", "d9"],
            retrieved_contexts=["Acme acquired Beta Labs in 2024.", "Distractor chunk."],
        ),
        RetrievalTrace(
            query_id="q_empty",
            mode="hybrid",
            top_k=10,
            hits=[],
            retrieved_context_ids=[],
            retrieved_contexts=[],
        ),
        RetrievalTrace(
            query_id="q_null",
            mode="hybrid",
            top_k=10,
            hits=[RetrievalHit(doc_id="d9", score=0.3, text="Irrelevant news snippet.")],
            retrieved_context_ids=["d9"],
            retrieved_contexts=["Irrelevant news snippet."],
        ),
    ]
    write_traces_jsonl(traces, work_dir / "retrieval_trace.jsonl")
    write_manifest_json(RunManifest(dataset_name="MultiHop-RAG", total_documents=2), work_dir / "manifest.json")


def test_generate_answers_short_circuits_empty_context_and_slices_cutoffs(tmp_path: Path) -> None:
    _seed_retrieval_dir(tmp_path)
    cfg = _make_config()

    calls: list[tuple[str, str]] = []

    async def fake_complete(system_prompt: str, user_message: str) -> tuple[str, Mapping[str, int | None]]:
        calls.append((system_prompt, user_message))
        if "Who acquired Beta Labs?" in user_message:
            return (
                "Based on Context 1, Acme acquired Beta Labs in 2024. Final answer: Acme.",
                {"prompt_tokens": 50, "completion_tokens": 18, "total_tokens": 68},
            )
        return (
            "Insufficient information.",
            {"prompt_tokens": 40, "completion_tokens": 4, "total_tokens": 44},
        )

    summary = generate_answers(cfg, tmp_path, cutoffs=[1], completion_fn=fake_complete)
    assert summary.total_tasks == 3
    assert summary.generated_count == 3
    assert summary.reused_count == 0
    assert summary.empty_context_short_circuit_count == 1
    assert summary.failed_count == 0
    assert summary.total_tokens == 112
    # q_empty must short-circuit without calling the LLM.
    assert len(calls) == 2
    # Cutoff K=1 sliced away the second distractor chunk from q1's prompt.
    q1_prompt = next(msg for _, msg in calls if "Who acquired Beta Labs?" in msg)
    assert "Acme acquired Beta Labs in 2024." in q1_prompt
    assert "Distractor chunk." not in q1_prompt

    loaded = load_generation_traces_jsonl(tmp_path / "generation_trace.jsonl")
    by_qid = {row.query_id: row for row in loaded}
    assert by_qid["q1"].top_k == 1
    assert by_qid["q1"].source_top_k == 10
    assert by_qid["q_empty"].empty_context_short_circuit is True
    assert by_qid["q_empty"].response == "Insufficient information."
    assert by_qid["q_empty"].total_tokens == 0

    manifest = load_manifest_json(tmp_path / "manifest.json")
    assert manifest.generation["model"] == "gpt-4o-mini"
    assert manifest.generation["prompt_version"] == "kb-rag-gen-v1"
    assert manifest.generation["api_key_env"] == "TEST_GEN_API_KEY"
    assert "api_key" not in json.dumps(manifest.model_dump(mode="json")).replace("api_key_env", "")


def test_generate_answers_resume_retries_failures_and_validates_identity(tmp_path: Path) -> None:
    _seed_retrieval_dir(tmp_path)
    cfg = _make_config()

    attempt = {"q_null": 0}
    seen_questions: list[str] = []

    async def flaky_complete(system_prompt: str, user_message: str) -> tuple[str, Mapping[str, int | None]]:
        seen_questions.append(user_message)
        if "Unanswerable question" in user_message:
            attempt["q_null"] += 1
            if attempt["q_null"] == 1:
                raise RuntimeError("transient 429")
            return "Insufficient information.", {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35}
        return "Evidence: Context 1. Answer: Acme.", {"prompt_tokens": 45, "completion_tokens": 10, "total_tokens": 55}

    first = generate_answers(cfg, tmp_path, completion_fn=flaky_complete)
    assert first.failed_count == 1
    assert first.generated_count == 3

    # Second run with --resume skips q1 and q_empty, retrying only failed q_null.
    seen_questions.clear()
    second = generate_answers(cfg, tmp_path, resume=True, completion_fn=flaky_complete)
    assert second.reused_count == 2
    assert second.generated_count == 1
    assert second.failed_count == 0
    assert len(seen_questions) == 1
    assert "Unanswerable question" in seen_questions[0]

    # Changing model must reject --resume.
    other_cfg = _make_config(model="gpt-4.1-mini")
    with pytest.raises(ValueError, match="Cannot --resume generation"):
        generate_answers(other_cfg, tmp_path, resume=True, completion_fn=flaky_complete)
