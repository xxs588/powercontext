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

"""Phase 2 fixed external LLM answer generation over saved ``retrieval_trace.jsonl`` (RFC 3449 §5.3)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from powercontext_eval_knowledge_base_rag.config import (
    DEFAULT_GENERATION_PROMPT_VERSION,
    DEFAULT_UNANSWERABLE_RESPONSE,
    EmbeddingClientConfig,
    EvalConfig,
    GenerationConfig,
    LLMClientConfig,
    _validate_http_endpoint_url,
)
from powercontext_eval_knowledge_base_rag.ir_eval import _slice_trace_to_cutoff, plan_trace_cutoffs
from powercontext_eval_knowledge_base_rag.models import (
    EvalQuestion,
    GenerationTrace,
    RetrievalMode,
    RetrievalTrace,
    RunManifest,
    load_manifest_json,
    load_questions_jsonl,
    load_traces_jsonl,
    recover_generation_traces_jsonl,
    write_manifest_json,
)

GENERATION_PROMPTS: dict[str, str] = {
    DEFAULT_GENERATION_PROMPT_VERSION: (
        "You are a grounded question-answering assistant for RAG evaluation. "
        "Answer the user's question strictly and exclusively using the provided retrieved contexts. "
        "First provide brief supporting evidence grounded in the contexts, then state a clear final answer. "
        "Do not rely on outside knowledge or speculate beyond the contexts. "
        "If the provided contexts do not contain sufficient evidence to answer the question, respond with: "
        f"{DEFAULT_UNANSWERABLE_RESPONSE}"
    ),
}

CompletionFn = Callable[[str, str], Awaitable[tuple[str, Mapping[str, int | None]]]]


class GenerationRunSummary(BaseModel):
    """Concise summary returned by ``generate_answers``."""

    model_config = ConfigDict(extra="forbid")

    total_tasks: int
    generated_count: int
    reused_count: int
    empty_context_short_circuit_count: int
    failed_count: int
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    generation_trace_path: str
    manifest_path: str


def resolve_endpoint_base_url(cfg: LLMClientConfig | EmbeddingClientConfig) -> str | None:
    """Resolve optional OpenAI-compatible base URL from config or environment."""
    if cfg.base_url:
        return cfg.base_url
    env_name = cfg.base_url_env or "OPENAI_BASE_URL"
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    return _validate_http_endpoint_url(raw, field_label=f"env:{env_name}")


def create_async_openai_client(cfg: LLMClientConfig | EmbeddingClientConfig) -> Any:
    """Construct an ``openai.AsyncOpenAI`` client using environment-sourced credentials."""
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "openai is required for Phase 2 LLM generation and Ragas evaluation. Install the extra with: "
            "uv sync --project evaluation --extra knowledge-base-rag-llm"
        ) from exc

    api_key = os.environ.get(cfg.api_key_env, "").strip()
    if not api_key:
        raise ValueError(
            f"Missing API key in environment variable {cfg.api_key_env!r}. "
            "Export the key before running Phase 2 generation or Ragas evaluation."
        )
    base_url = resolve_endpoint_base_url(cfg)
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "timeout": cfg.timeout_seconds,
        "max_retries": cfg.max_retries,
    }
    if base_url is not None:
        kwargs["base_url"] = base_url
    return AsyncOpenAI(**kwargs)


def get_generation_system_prompt(prompt_version: str) -> str:
    """Return the versioned system prompt for fixed external answer generation."""
    prompt = GENERATION_PROMPTS.get(prompt_version)
    if prompt is None:
        supported = ", ".join(sorted(GENERATION_PROMPTS))
        raise ValueError(f"Unknown generation prompt_version {prompt_version!r}. Supported: {supported}")
    return prompt


def format_generation_user_message(question: str, retrieved_contexts: Sequence[str]) -> str:
    """Format retrieved contexts and question into the deterministic user message."""
    blocks = [f"[Context {idx}]\n{ctx}" for idx, ctx in enumerate(retrieved_contexts, start=1)]
    context_section = "\n\n".join(blocks)
    return f"Retrieved Contexts:\n\n{context_section}\n\nQuestion:\n{question}"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _generation_manifest_metadata(
    gen_cfg: GenerationConfig,
    llm_cfg: LLMClientConfig,
    *,
    resolved_base_url: str | None,
    cutoffs: Sequence[int] | None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "enabled": True,
        "provider": llm_cfg.provider,
        "model": llm_cfg.model,
        "api_key_env": llm_cfg.api_key_env,
        "temperature": llm_cfg.temperature,
        "max_tokens": llm_cfg.max_tokens,
        "prompt_version": gen_cfg.prompt_version,
        "empty_context_response": gen_cfg.empty_context_response,
    }
    if llm_cfg.extra_body:
        meta["extra_body"] = dict(llm_cfg.extra_body)
    if resolved_base_url is not None:
        meta["base_url"] = resolved_base_url
    if cutoffs is not None:
        meta["cutoffs"] = list(cutoffs)
    return meta


def _build_generation_resume_identity(
    *,
    questions_sha256: str,
    retrieval_traces_sha256: str,
    gen_cfg: GenerationConfig,
    llm_cfg: LLMClientConfig,
    resolved_base_url: str | None,
    eval_plan: Sequence[tuple[RetrievalMode, int, int]],
) -> dict[str, Any]:
    return {
        "questions_sha256": questions_sha256,
        "retrieval_traces_sha256": retrieval_traces_sha256,
        "provider": llm_cfg.provider,
        "model": llm_cfg.model,
        "base_url": resolved_base_url,
        "temperature": llm_cfg.temperature,
        "max_tokens": llm_cfg.max_tokens,
        "extra_body": dict(llm_cfg.extra_body),
        "prompt_version": gen_cfg.prompt_version,
        "empty_context_response": gen_cfg.empty_context_response,
        "eval_plan": [[mode, top_k, source_top_k] for mode, top_k, source_top_k in eval_plan],
    }


def _validate_generation_resume(manifest: RunManifest | None, expected_identity: Mapping[str, Any]) -> None:
    if manifest is None:
        raise ValueError(
            "Cannot --resume generation because manifest.json is missing; existing generation_trace.jsonl "
            "cannot be verified against the current generation configuration."
        )
    recorded = manifest.extra.get("generation_resume_identity")
    if recorded is None:
        raise ValueError(
            "Cannot --resume generation because manifest.json lacks generation_resume_identity. "
            "Re-run without --resume or use a fresh --work-dir."
        )
    if not isinstance(recorded, Mapping):
        raise TypeError("manifest.extra['generation_resume_identity'] must be a mapping")
    mismatches: list[str] = []
    for key in sorted(set(recorded.keys()) | set(expected_identity.keys()), key=str):
        if recorded.get(key) != expected_identity.get(key):
            mismatches.append(f"{key} (previous={recorded.get(key)!r}, current={expected_identity.get(key)!r})")
    if mismatches:
        raise ValueError(
            "Cannot --resume generation because existing generation traces do not match the current configuration "
            f"({'; '.join(mismatches)}). Re-run without --resume or use a fresh --work-dir."
        )


def _make_openai_completion_fn(client: Any, llm_cfg: LLMClientConfig) -> CompletionFn:
    async def _complete(system_prompt: str, user_message: str) -> tuple[str, Mapping[str, int | None]]:
        params: dict[str, Any] = {
            "model": llm_cfg.model,
            "temperature": llm_cfg.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        }
        if llm_cfg.max_tokens is not None:
            params["max_tokens"] = llm_cfg.max_tokens
        if llm_cfg.extra_body:
            params["extra_body"] = dict(llm_cfg.extra_body)
        response = await client.chat.completions.create(**params)
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise ValueError("Generator LLM returned no choices")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generator LLM returned non-string message content")
        stripped = content.strip()
        if not stripped:
            raise ValueError(
                "Generator LLM returned empty content (increase max_tokens or disable thinking via extra_body)"
            )
        usage_obj = getattr(response, "usage", None)
        usage: dict[str, int | None] = {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", None) if usage_obj is not None else None,
            "completion_tokens": getattr(usage_obj, "completion_tokens", None) if usage_obj is not None else None,
            "total_tokens": getattr(usage_obj, "total_tokens", None) if usage_obj is not None else None,
        }
        return stripped, usage

    return _complete


async def generate_answers_async(
    config: EvalConfig,
    work_dir: Path,
    *,
    questions_path: Path | None = None,
    traces_path: Path | None = None,
    output_path: Path | None = None,
    cutoffs: Sequence[int] | None = None,
    concurrency: int | None = None,
    resume: bool = False,
    client: Any | None = None,
    completion_fn: CompletionFn | None = None,
) -> GenerationRunSummary:
    """Generate grounded answers for every ``(mode, top_k, question)`` in ``retrieval_trace.jsonl``."""
    gen_cfg = config.generation
    llm_cfg = gen_cfg.llm
    if llm_cfg is None:
        raise ValueError("generation.llm must be configured before running `kb-rag-eval generate`.")

    system_prompt = get_generation_system_prompt(gen_cfg.prompt_version)

    q_path = questions_path or (work_dir / "questions.jsonl")
    t_path = traces_path or (work_dir / "retrieval_trace.jsonl")
    manifest_path = work_dir / "manifest.json"
    gen_trace_path = output_path or (work_dir / "generation_trace.jsonl")
    if not q_path.is_file():
        raise FileNotFoundError(f"Questions file not found: {q_path}")
    if not t_path.is_file():
        raise FileNotFoundError(f"Retrieval trace file not found: {t_path}")

    questions = load_questions_jsonl(q_path)
    traces = load_traces_jsonl(t_path)
    existing_manifest = load_manifest_json(manifest_path) if manifest_path.is_file() else None

    question_by_id: dict[str, EvalQuestion] = {}
    for question in questions:
        if question.query_id in question_by_id:
            raise ValueError(f"Duplicate question query_id: {question.query_id!r}")
        question_by_id[question.query_id] = question

    grouped_traces: dict[tuple[RetrievalMode, int], dict[str, RetrievalTrace]] = {}
    for trace in traces:
        if trace.query_id not in question_by_id:
            raise ValueError(f"Retrieval trace references unknown query_id: {trace.query_id!r}")
        group = grouped_traces.setdefault((trace.mode, trace.top_k), {})
        if trace.query_id in group:
            raise ValueError(
                f"Duplicate retrieval trace for query_id={trace.query_id!r}, mode={trace.mode!r}, top_k={trace.top_k}"
            )
        group[trace.query_id] = trace

    effective_cutoffs = (
        list(cutoffs)
        if cutoffs is not None
        else (
            list(config.ragas.cutoffs)
            if config.ragas.cutoffs is not None
            else (list(config.ir.cutoffs) if config.ir.cutoffs is not None else None)
        )
    )
    eval_plan = plan_trace_cutoffs(grouped_traces, cutoffs=effective_cutoffs)

    resolved_base_url = (
        resolve_endpoint_base_url(llm_cfg) if completion_fn is None and client is None else llm_cfg.base_url
    )
    resume_identity = _build_generation_resume_identity(
        questions_sha256=_file_sha256(q_path),
        retrieval_traces_sha256=_file_sha256(t_path),
        gen_cfg=gen_cfg,
        llm_cfg=llm_cfg,
        resolved_base_url=resolved_base_url,
        eval_plan=eval_plan,
    )

    completed_by_key: dict[tuple[str, RetrievalMode, int], GenerationTrace] = {}
    has_existing = gen_trace_path.is_file() and gen_trace_path.stat().st_size > 0
    if resume and has_existing:
        _validate_generation_resume(existing_manifest, resume_identity)
        recovered, _ = recover_generation_traces_jsonl(gen_trace_path)
        for item in recovered:
            if item.error is None:
                completed_by_key[(item.query_id, item.mode, item.top_k)] = item

    # Persist verified generation identity before streaming traces so mid-run crashes stay resumable.
    manifest = (
        existing_manifest.model_copy(deep=True)
        if existing_manifest is not None
        else RunManifest(dataset_name=config.dataset.adapter)
    )
    manifest.generation = _generation_manifest_metadata(
        gen_cfg,
        llm_cfg,
        resolved_base_url=resolved_base_url,
        cutoffs=effective_cutoffs,
    )
    manifest.extra["generation_resume_identity"] = resume_identity
    write_manifest_json(manifest, manifest_path)

    tasks: list[tuple[RetrievalMode, int, int, EvalQuestion, list[str]]] = []
    for mode, top_k, source_top_k in eval_plan:
        raw_group = grouped_traces[(mode, source_top_k)]
        for question in questions:
            raw_trace = raw_group.get(question.query_id)
            sliced = (
                _slice_trace_to_cutoff(raw_trace, top_k)
                if raw_trace is not None and source_top_k != top_k
                else raw_trace
            )
            contexts = list(sliced.retrieved_contexts) if sliced is not None else []
            tasks.append((mode, top_k, source_top_k, question, contexts))

    pending = [task for task in tasks if (task[3].query_id, task[0], task[1]) not in completed_by_key]

    owns_client = False
    active_client = client
    active_completion = completion_fn
    needs_llm_call = any(bool(task[4]) for task in pending)
    if active_completion is None and needs_llm_call:
        if active_client is None:
            active_client = create_async_openai_client(llm_cfg)
            owns_client = True
        active_completion = _make_openai_completion_fn(active_client, llm_cfg)

    effective_concurrency = max(1, concurrency if concurrency is not None else gen_cfg.concurrency)
    semaphore = asyncio.Semaphore(effective_concurrency)
    write_lock = asyncio.Lock()

    gen_trace_path.parent.mkdir(parents=True, exist_ok=True)
    append_mode = bool(resume and completed_by_key)
    file_mode = "a" if append_mode else "w"

    generated_records: list[GenerationTrace] = []
    try:
        with gen_trace_path.open(file_mode, encoding="utf-8") as handle:

            async def _run_one(task: tuple[RetrievalMode, int, int, EvalQuestion, list[str]]) -> GenerationTrace:
                mode, top_k, source_top_k, question, contexts = task
                src_k = source_top_k if source_top_k != top_k else None

                if not contexts:
                    record = GenerationTrace(
                        query_id=question.query_id,
                        mode=mode,
                        top_k=top_k,
                        source_top_k=src_k,
                        response=gen_cfg.empty_context_response,
                        prompt_version=gen_cfg.prompt_version,
                        model=llm_cfg.model,
                        latency_ms=0.0,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        empty_context_short_circuit=True,
                    )
                else:
                    assert active_completion is not None
                    user_msg = format_generation_user_message(question.question, contexts)
                    async with semaphore:
                        t0 = time.perf_counter()
                        try:
                            text, usage = await active_completion(system_prompt, user_msg)
                            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                            record = GenerationTrace(
                                query_id=question.query_id,
                                mode=mode,
                                top_k=top_k,
                                source_top_k=src_k,
                                response=text,
                                prompt_version=gen_cfg.prompt_version,
                                model=llm_cfg.model,
                                latency_ms=latency_ms,
                                prompt_tokens=usage.get("prompt_tokens"),
                                completion_tokens=usage.get("completion_tokens"),
                                total_tokens=usage.get("total_tokens"),
                                empty_context_short_circuit=False,
                            )
                        except Exception as exc:  # noqa: BLE001 - capture per-query LLM failures without aborting batch
                            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                            record = GenerationTrace(
                                query_id=question.query_id,
                                mode=mode,
                                top_k=top_k,
                                source_top_k=src_k,
                                response="",
                                prompt_version=gen_cfg.prompt_version,
                                model=llm_cfg.model,
                                latency_ms=latency_ms,
                                empty_context_short_circuit=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )

                line = f"{json.dumps(record.model_dump(mode='json'), ensure_ascii=False)}\n"
                async with write_lock:
                    handle.write(line)
                    handle.flush()
                return record

            if pending:
                generated_records = list(await asyncio.gather(*(_run_one(task) for task in pending)))
    finally:
        if owns_client and active_client is not None and hasattr(active_client, "close"):
            close_result = active_client.close()
            if asyncio.iscoroutine(close_result):
                await close_result

    all_records = list(completed_by_key.values()) + generated_records
    short_circuit_count = sum(1 for item in all_records if item.empty_context_short_circuit)
    failed_count = sum(1 for item in all_records if item.error is not None)
    prompt_tokens = sum(item.prompt_tokens or 0 for item in all_records)
    completion_tokens = sum(item.completion_tokens or 0 for item in all_records)
    total_tokens = sum(item.total_tokens or 0 for item in all_records)

    return GenerationRunSummary(
        total_tasks=len(tasks),
        generated_count=len(generated_records),
        reused_count=len(completed_by_key),
        empty_context_short_circuit_count=short_circuit_count,
        failed_count=failed_count,
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        generation_trace_path=str(gen_trace_path),
        manifest_path=str(manifest_path),
    )


def generate_answers(
    config: EvalConfig,
    work_dir: Path,
    *,
    questions_path: Path | None = None,
    traces_path: Path | None = None,
    output_path: Path | None = None,
    cutoffs: Sequence[int] | None = None,
    concurrency: int | None = None,
    resume: bool = False,
    client: Any | None = None,
    completion_fn: CompletionFn | None = None,
) -> GenerationRunSummary:
    """Synchronous entry point for Phase 2 fixed external LLM answer generation."""
    return asyncio.run(
        generate_answers_async(
            config,
            work_dir,
            questions_path=questions_path,
            traces_path=traces_path,
            output_path=output_path,
            cutoffs=cutoffs,
            concurrency=concurrency,
            resume=resume,
            client=client,
            completion_fn=completion_fn,
        )
    )
