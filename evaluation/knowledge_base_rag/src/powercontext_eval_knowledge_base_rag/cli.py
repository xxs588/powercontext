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

"""Typer CLI for Knowledge Base RAG evaluation (``kb-rag-eval``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from powercontext_eval_knowledge_base_rag.adapters import get_adapter, get_adapter_capabilities, list_adapters
from powercontext_eval_knowledge_base_rag.config import (
    DEFAULT_IR_METRICS,
    EvalConfig,
    IRConfig,
    IRMetricName,
    RagasConfig,
    RagasMetricName,
    load_config,
)
from powercontext_eval_knowledge_base_rag.generator import generate_answers
from powercontext_eval_knowledge_base_rag.models import (
    GenerationTrace,
    IngestFailure,
    RagasSampleTrace,
    RunManifest,
    load_doc_id_map_json,
    load_generation_traces_jsonl,
    load_ingest_failures_json,
    load_manifest_json,
    load_questions_jsonl,
    load_ragas_traces_jsonl,
    load_traces_jsonl,
)
from powercontext_eval_knowledge_base_rag.pipeline import prepare_dataset, run_evaluation
from powercontext_eval_knowledge_base_rag.ragas_eval import run_ragas_evaluation
from powercontext_eval_knowledge_base_rag.reporting import build_report, write_report_artifacts

app = typer.Typer(
    no_args_is_help=True,
    help="Knowledge Base RAG evaluation CLI (Phase 1 IR + Phase 2 Ragas).",
)


@app.command("list-adapters")
def list_adapters_cmd() -> None:
    """List registered dataset adapters and their declarative capabilities."""
    items = []
    for name in list_adapters():
        adapter = get_adapter(name)
        items.append({"name": adapter.name, "capabilities": get_adapter_capabilities(adapter).model_dump(mode="json")})
    typer.echo(json.dumps(items, ensure_ascii=False, indent=2))


@app.command("validate-config")
def validate_config_cmd(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="YAML config path.")],
) -> None:
    """Validate an evaluation YAML config and print normalized defaults as JSON."""
    try:
        parsed = load_config(config)
    except (ValidationError, ValueError, TypeError, RuntimeError, OSError) as error:
        typer.echo(f"Config validation failed: {error}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(json.dumps(parsed.model_dump(mode="json"), ensure_ascii=False, indent=2))


@app.command("prepare")
def prepare_cmd(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="YAML config path.")],
    work_dir: Annotated[Path, typer.Option("--work-dir", help="Target directory for prepared corpus and questions.")],
    source_dir: Annotated[
        Path | None,
        typer.Option("--source-dir", exists=True, file_okay=False, help="Optional local raw dataset directory."),
    ] = None,
) -> None:
    """Download/load, validate, normalize, and sample a public dataset into ``--work-dir``."""
    try:
        parsed = load_config(config)
        prepared = prepare_dataset(parsed, work_dir, source_dir=source_dir)
    except (ValidationError, ValueError, TypeError, RuntimeError, OSError) as error:
        typer.echo(f"Dataset preparation failed: {error}", err=True)
        raise typer.Exit(code=1) from None

    summary = {
        "dataset_name": prepared.dataset_name,
        "dataset_version": prepared.dataset_version,
        "dataset_license": prepared.dataset_license,
        "documents": len(prepared.documents),
        "questions": len(prepared.questions),
        "sampling": prepared.sampling,
        "work_dir": str(work_dir),
    }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command("run")
def run_cmd(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="YAML config path.")],
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", exists=True, file_okay=False, help="Directory with prepared corpus and questions."),
    ],
    scope_id: Annotated[
        str | None,
        typer.Option("--scope-id", help="Optional existing Knowledge Base scope_id to reuse."),
    ] = None,
    kb_title: Annotated[
        str | None,
        typer.Option("--kb-title", help="Optional title when creating an isolated Knowledge Base scope."),
    ] = None,
    inspect_chunks: Annotated[
        int,
        typer.Option("--inspect-chunks", min=0, help="Number of ingested documents to inspect for chunk statistics."),
    ] = 20,
    upload_batch_size: Annotated[
        int,
        typer.Option("--upload-batch-size", min=1, help="Number of documents uploaded per batch before polling."),
    ] = 20,
    poll_interval: Annotated[
        float,
        typer.Option("--poll-interval", min=0.01, help="Polling interval (seconds) for async import completion."),
    ] = 0.5,
    import_timeout: Annotated[
        float,
        typer.Option("--import-timeout", min=1.0, help="Per-document import timeout in seconds."),
    ] = 180.0,
    retrieve_workers: Annotated[
        int,
        typer.Option("--retrieve-workers", min=1, help="Concurrent worker threads for POST /retrieve calls."),
    ] = 1,
    retrieve_urls: Annotated[
        list[str] | None,
        typer.Option(
            "--retrieve-url",
            help="Repeatable read-only server base URLs to fan out concurrent retrieval requests across shards.",
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume retrieval from an existing retrieval_trace.jsonl."),
    ] = False,
) -> None:
    """Ingest prepared corpus via production Knowledge Base HTTP API and save ``retrieval_trace.jsonl``."""
    try:
        parsed = load_config(config)
        summary = run_evaluation(
            parsed,
            work_dir,
            scope_id=scope_id,
            kb_title=kb_title,
            inspect_chunks_sample=inspect_chunks,
            upload_batch_size=upload_batch_size,
            poll_interval_seconds=poll_interval,
            import_timeout_seconds=import_timeout,
            retrieve_workers=retrieve_workers,
            retrieve_base_urls=retrieve_urls,
            resume=resume,
        )
    except (ValidationError, ValueError, TypeError, RuntimeError, TimeoutError, OSError) as error:
        typer.echo(f"Evaluation run failed: {error}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))


@app.command("score")
def score_cmd(
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", exists=True, file_okay=False, help="Directory holding questions & retrieval trace."),
    ],
    config: Annotated[
        Path | None,
        typer.Option("--config", exists=True, dir_okay=False, help="Optional YAML config for scoring defaults."),
    ] = None,
    questions_path: Annotated[
        Path | None,
        typer.Option("--questions", exists=True, dir_okay=False, help="Override path to questions.jsonl."),
    ] = None,
    traces_path: Annotated[
        Path | None,
        typer.Option("--traces", exists=True, dir_okay=False, help="Override path to retrieval_trace.jsonl."),
    ] = None,
    manifest_path: Annotated[
        Path | None,
        typer.Option("--manifest", exists=True, dir_okay=False, help="Override path to manifest.json."),
    ] = None,
    ingest_failures_path: Annotated[
        Path | None,
        typer.Option("--ingest-failures", exists=True, dir_okay=False, help="Override path to ingest_failures.json."),
    ] = None,
    doc_map_path: Annotated[
        Path | None,
        typer.Option("--doc-map", exists=True, dir_okay=False, help="Override path to doc_id_map.json."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", file_okay=False, help="Directory for report.json and report.md."),
    ] = None,
    metrics: Annotated[
        list[str] | None,
        typer.Option("--metric", help="Repeatable IR metric name (recall, precision, mrr, map, hit, ndcg)."),
    ] = None,
    cutoffs: Annotated[
        list[int] | None,
        typer.Option("--cutoff", help="Repeatable IR cutoff K (slices from trace top_k >= K when needed)."),
    ] = None,
    evidence_threshold: Annotated[
        float | None,
        typer.Option("--evidence-threshold", min=0.01, max=1.0, help="Fuzzy threshold for evidence diagnostics."),
    ] = None,
    no_evidence: Annotated[
        bool,
        typer.Option("--no-evidence", help="Disable internal evidence-sentence diagnostics."),
    ] = False,
    paper_protocol: Annotated[
        bool | None,
        typer.Option("--paper-protocol/--no-paper-protocol", help="Enable MultiHop-RAG paper protocol column."),
    ] = None,
    bad_case_limit: Annotated[
        int,
        typer.Option("--bad-case-limit", min=0, help="Max bad-case samples included per config."),
    ] = 20,
    generation_traces_path: Annotated[
        Path | None,
        typer.Option(
            "--generation-traces", exists=True, dir_okay=False, help="Override path to generation_trace.jsonl."
        ),
    ] = None,
    ragas_traces_path: Annotated[
        Path | None,
        typer.Option("--ragas-traces", exists=True, dir_okay=False, help="Override path to ragas_trace.jsonl."),
    ] = None,
    no_ragas: Annotated[
        bool,
        typer.Option("--no-ragas", help="Skip merging saved ragas_trace.jsonl into offline reports."),
    ] = False,
) -> None:
    """Score a saved ``retrieval_trace.jsonl`` offline (merging saved ``ragas_trace.jsonl`` if present)."""
    try:
        parsed_config: EvalConfig | None = load_config(config) if config is not None else None

        q_path = questions_path or (work_dir / "questions.jsonl")
        t_path = traces_path or (work_dir / "retrieval_trace.jsonl")
        if not q_path.is_file():
            raise FileNotFoundError(f"Questions file not found: {q_path}")
        if not t_path.is_file():
            raise FileNotFoundError(f"Retrieval trace file not found: {t_path}")

        questions = load_questions_jsonl(q_path)
        traces = load_traces_jsonl(t_path)

        resolved_manifest_path = manifest_path or (work_dir / "manifest.json")
        manifest: RunManifest | None = (
            load_manifest_json(resolved_manifest_path) if resolved_manifest_path.is_file() else None
        )

        resolved_failures_path = ingest_failures_path or (work_dir / "ingest_failures.json")
        ingest_failures: list[IngestFailure] = (
            load_ingest_failures_json(resolved_failures_path) if resolved_failures_path.is_file() else []
        )

        resolved_doc_map_path = doc_map_path or (work_dir / "doc_id_map.json")
        doc_id_map: dict[str, str] | None = (
            load_doc_id_map_json(resolved_doc_map_path) if resolved_doc_map_path.is_file() else None
        )

        resolved_gen_path = generation_traces_path or (work_dir / "generation_trace.jsonl")
        generation_traces: list[GenerationTrace] = (
            load_generation_traces_jsonl(resolved_gen_path) if (not no_ragas and resolved_gen_path.is_file()) else []
        )

        resolved_ragas_path = ragas_traces_path or (work_dir / "ragas_trace.jsonl")
        ragas_samples: list[RagasSampleTrace] = (
            load_ragas_traces_jsonl(resolved_ragas_path) if (not no_ragas and resolved_ragas_path.is_file()) else []
        )

        effective_metrics: list[IRMetricName]
        if metrics:
            effective_metrics = IRConfig.model_validate({"metrics": list(dict.fromkeys(metrics))}).metrics
        elif parsed_config is not None:
            effective_metrics = list(parsed_config.ir.metrics)
        else:
            effective_metrics = list(DEFAULT_IR_METRICS)

        ev_enabled = (not no_evidence) and (
            parsed_config.evidence_diagnostics.enabled if parsed_config is not None else True
        )
        ev_threshold = (
            evidence_threshold
            if evidence_threshold is not None
            else (parsed_config.evidence_diagnostics.threshold if parsed_config is not None else 0.85)
        )
        ev_algorithm = (
            parsed_config.evidence_diagnostics.algorithm
            if parsed_config is not None
            else "whitespace_normalized_partial_ratio"
        )
        use_paper = (
            paper_protocol
            if paper_protocol is not None
            else (parsed_config.ir.paper_protocol if parsed_config is not None else False)
        )

        effective_cutoffs: list[int] | None = (
            list(dict.fromkeys(cutoffs))
            if cutoffs
            else (list(parsed_config.ir.cutoffs) if parsed_config is not None and parsed_config.ir.cutoffs else None)
        )

        report = build_report(
            questions,
            traces,
            manifest=manifest,
            metric_names=effective_metrics,
            cutoffs=effective_cutoffs,
            ingest_failures=ingest_failures,
            doc_id_map=doc_id_map,
            evidence_diagnostics_enabled=ev_enabled,
            evidence_threshold=ev_threshold,
            evidence_algorithm=ev_algorithm,
            paper_protocol_enabled=use_paper,
            bad_case_limit=bad_case_limit,
            ragas_samples=ragas_samples,
            generation_traces=generation_traces,
        )
        json_path, md_path = write_report_artifacts(report, output_dir or work_dir)
    except (ValidationError, ValueError, TypeError, RuntimeError, OSError) as error:
        typer.echo(f"Scoring failed: {error}", err=True)
        raise typer.Exit(code=1) from None

    summary = {
        "schema": report.schema_version,
        "dataset": report.manifest.dataset_name,
        "configs_scored": len(report.metrics_by_config),
        "ragas_configs_scored": len(report.ragas_by_config),
        "report_json": str(json_path),
        "report_md": str(md_path),
    }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command("generate")
def generate_cmd(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="YAML config path.")],
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", exists=True, file_okay=False, help="Directory holding questions & retrieval trace."),
    ],
    questions_path: Annotated[
        Path | None,
        typer.Option("--questions", exists=True, dir_okay=False, help="Override path to questions.jsonl."),
    ] = None,
    traces_path: Annotated[
        Path | None,
        typer.Option("--traces", exists=True, dir_okay=False, help="Override path to retrieval_trace.jsonl."),
    ] = None,
    output_path: Annotated[
        Path | None,
        typer.Option("--output", dir_okay=False, help="Override output path for generation_trace.jsonl."),
    ] = None,
    cutoffs: Annotated[
        list[int] | None,
        typer.Option("--cutoff", help="Repeatable cutoff K (slices from trace top_k >= K when needed)."),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option("--concurrency", min=1, help="Concurrent async LLM generation requests."),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume generation from an existing generation_trace.jsonl."),
    ] = False,
) -> None:
    """Phase 2: generate grounded answers over saved ``retrieval_trace.jsonl`` via a fixed external LLM."""
    try:
        parsed = load_config(config)
        summary = generate_answers(
            parsed,
            work_dir,
            questions_path=questions_path,
            traces_path=traces_path,
            output_path=output_path,
            cutoffs=list(dict.fromkeys(cutoffs)) if cutoffs else None,
            concurrency=concurrency,
            resume=resume,
        )
    except (ValidationError, ValueError, TypeError, RuntimeError, TimeoutError, OSError) as error:
        typer.echo(f"Generation failed: {error}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))


@app.command("score-ragas")
def score_ragas_cmd(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="YAML config path.")],
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", exists=True, file_okay=False, help="Directory holding questions & retrieval trace."),
    ],
    questions_path: Annotated[
        Path | None,
        typer.Option("--questions", exists=True, dir_okay=False, help="Override path to questions.jsonl."),
    ] = None,
    traces_path: Annotated[
        Path | None,
        typer.Option("--traces", exists=True, dir_okay=False, help="Override path to retrieval_trace.jsonl."),
    ] = None,
    generation_traces_path: Annotated[
        Path | None,
        typer.Option(
            "--generation-traces", exists=True, dir_okay=False, help="Override path to generation_trace.jsonl."
        ),
    ] = None,
    ragas_traces_path: Annotated[
        Path | None,
        typer.Option("--ragas-traces", dir_okay=False, help="Override output path for ragas_trace.jsonl."),
    ] = None,
    ingest_failures_path: Annotated[
        Path | None,
        typer.Option("--ingest-failures", exists=True, dir_okay=False, help="Override path to ingest_failures.json."),
    ] = None,
    doc_map_path: Annotated[
        Path | None,
        typer.Option("--doc-map", exists=True, dir_okay=False, help="Override path to doc_id_map.json."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", file_okay=False, help="Directory for report.json and report.md."),
    ] = None,
    metrics: Annotated[
        list[str] | None,
        typer.Option(
            "--metric",
            help=(
                "Repeatable Ragas metric name (answer_accuracy, faithfulness, answer_relevancy, "
                "noise_sensitivity, context_relevance, context_precision, context_recall)."
            ),
        ),
    ] = None,
    cutoffs: Annotated[
        list[int] | None,
        typer.Option("--cutoff", help="Repeatable cutoff K (slices from trace top_k >= K when needed)."),
    ] = None,
    repeats: Annotated[
        int | None,
        typer.Option("--repeats", min=1, max=20, help="Number of judge repeats per query to measure variance."),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option("--concurrency", min=1, help="Concurrent async Ragas judge calls."),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume Ragas scoring from an existing ragas_trace.jsonl."),
    ] = False,
    no_evidence: Annotated[
        bool,
        typer.Option("--no-evidence", help="Disable internal evidence-sentence diagnostics in the merged report."),
    ] = False,
    paper_protocol: Annotated[
        bool | None,
        typer.Option("--paper-protocol/--no-paper-protocol", help="Enable MultiHop-RAG paper protocol column."),
    ] = None,
    bad_case_limit: Annotated[
        int,
        typer.Option("--bad-case-limit", min=0, help="Max bad-case samples included per config."),
    ] = 20,
) -> None:
    """Phase 2: score traces with Ragas 0.4.x collections, persist ``ragas_trace.jsonl``, and render reports."""
    try:
        parsed = load_config(config)
        effective_ragas_metrics: list[RagasMetricName] | None = None
        if metrics:
            effective_ragas_metrics = RagasConfig.model_validate({"metrics": list(dict.fromkeys(metrics))}).metrics

        effective_cutoffs: list[int] | None = (
            list(dict.fromkeys(cutoffs))
            if cutoffs
            else (
                list(parsed.ragas.cutoffs)
                if parsed.ragas.cutoffs is not None
                else (list(parsed.ir.cutoffs) if parsed.ir.cutoffs is not None else None)
            )
        )

        out_ragas_path = ragas_traces_path or (work_dir / "ragas_trace.jsonl")
        samples, ragas_evals, runtime_info, updated_manifest = run_ragas_evaluation(
            parsed,
            work_dir,
            questions_path=questions_path,
            traces_path=traces_path,
            generation_traces_path=generation_traces_path,
            ragas_trace_path=out_ragas_path,
            ingest_failures_path=ingest_failures_path,
            metric_names=effective_ragas_metrics,
            cutoffs=effective_cutoffs,
            repeats=repeats,
            concurrency=concurrency,
            resume=resume,
        )

        q_path = questions_path or (work_dir / "questions.jsonl")
        t_path = traces_path or (work_dir / "retrieval_trace.jsonl")
        g_path = generation_traces_path or (work_dir / "generation_trace.jsonl")
        f_path = ingest_failures_path or (work_dir / "ingest_failures.json")
        d_path = doc_map_path or (work_dir / "doc_id_map.json")

        questions = load_questions_jsonl(q_path)
        traces = load_traces_jsonl(t_path)
        generation_traces = load_generation_traces_jsonl(g_path) if g_path.is_file() else []
        ingest_failures = load_ingest_failures_json(f_path) if f_path.is_file() else []
        doc_id_map = load_doc_id_map_json(d_path) if d_path.is_file() else None

        ev_enabled = (not no_evidence) and parsed.evidence_diagnostics.enabled
        use_paper = paper_protocol if paper_protocol is not None else parsed.ir.paper_protocol

        report = build_report(
            questions,
            traces,
            manifest=updated_manifest,
            metric_names=parsed.ir.metrics,
            cutoffs=effective_cutoffs,
            ingest_failures=ingest_failures,
            doc_id_map=doc_id_map,
            evidence_diagnostics_enabled=ev_enabled,
            evidence_threshold=parsed.evidence_diagnostics.threshold,
            evidence_algorithm=parsed.evidence_diagnostics.algorithm,
            paper_protocol_enabled=use_paper,
            bad_case_limit=bad_case_limit,
            ragas_evaluations=ragas_evals,
            ragas_runtime_info=runtime_info,
            generation_traces=generation_traces,
        )
        json_path, md_path = write_report_artifacts(report, output_dir or work_dir)
    except (ValidationError, ValueError, TypeError, RuntimeError, TimeoutError, OSError) as error:
        typer.echo(f"Ragas scoring failed: {error}", err=True)
        raise typer.Exit(code=1) from None

    failed_samples = sum(len(entry.failed_samples) for entry in report.ragas_by_config)
    summary = {
        "schema": report.schema_version,
        "dataset": report.manifest.dataset_name,
        "ragas_version": runtime_info.ragas_version,
        "configs_scored": len(report.metrics_by_config),
        "ragas_configs_scored": len(report.ragas_by_config),
        "ragas_samples": len(samples),
        "ragas_failed_samples": failed_samples,
        "ragas_trace_path": str(out_ragas_path),
        "report_json": str(json_path),
        "report_md": str(md_path),
    }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command("run-all")
def run_all_cmd(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, help="YAML config path.")],
    work_dir: Annotated[Path, typer.Option("--work-dir", help="Working directory for corpus, traces, and reports.")],
    source_dir: Annotated[
        Path | None,
        typer.Option("--source-dir", exists=True, file_okay=False, help="Optional local raw dataset directory."),
    ] = None,
    scope_id: Annotated[
        str | None,
        typer.Option("--scope-id", help="Optional existing Knowledge Base scope_id to reuse."),
    ] = None,
    inspect_chunks: Annotated[
        int,
        typer.Option("--inspect-chunks", min=0, help="Number of ingested documents to inspect for chunk statistics."),
    ] = 20,
    upload_batch_size: Annotated[
        int,
        typer.Option("--upload-batch-size", min=1, help="Number of documents uploaded per batch before polling."),
    ] = 20,
    retrieve_workers: Annotated[
        int,
        typer.Option("--retrieve-workers", min=1, help="Concurrent worker threads for POST /retrieve calls."),
    ] = 1,
    retrieve_urls: Annotated[
        list[str] | None,
        typer.Option(
            "--retrieve-url",
            help="Repeatable read-only server base URLs to fan out concurrent retrieval requests across shards.",
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume retrieval from an existing retrieval_trace.jsonl."),
    ] = False,
    bad_case_limit: Annotated[
        int,
        typer.Option("--bad-case-limit", min=0, help="Max bad-case samples included per config."),
    ] = 20,
) -> None:
    """Convenience command: run ``prepare`` -> ``run`` -> ``score`` end to end."""
    try:
        parsed = load_config(config)
        prepare_dataset(parsed, work_dir, source_dir=source_dir)
        run_summary = run_evaluation(
            parsed,
            work_dir,
            scope_id=scope_id,
            inspect_chunks_sample=inspect_chunks,
            upload_batch_size=upload_batch_size,
            retrieve_workers=retrieve_workers,
            retrieve_base_urls=retrieve_urls,
            resume=resume,
        )
        questions = load_questions_jsonl(work_dir / "questions.jsonl")
        traces = load_traces_jsonl(work_dir / "retrieval_trace.jsonl")
        manifest = load_manifest_json(work_dir / "manifest.json")
        failures_path = work_dir / "ingest_failures.json"
        ingest_failures = load_ingest_failures_json(failures_path) if failures_path.is_file() else []
        doc_map_path = work_dir / "doc_id_map.json"
        doc_id_map = load_doc_id_map_json(doc_map_path) if doc_map_path.is_file() else None

        report = build_report(
            questions,
            traces,
            manifest=manifest,
            metric_names=parsed.ir.metrics,
            cutoffs=parsed.ir.cutoffs,
            ingest_failures=ingest_failures,
            doc_id_map=doc_id_map,
            evidence_diagnostics_enabled=parsed.evidence_diagnostics.enabled,
            evidence_threshold=parsed.evidence_diagnostics.threshold,
            evidence_algorithm=parsed.evidence_diagnostics.algorithm,
            paper_protocol_enabled=parsed.ir.paper_protocol,
            bad_case_limit=bad_case_limit,
        )
        json_path, md_path = write_report_artifacts(report, work_dir)
    except (ValidationError, ValueError, TypeError, RuntimeError, TimeoutError, OSError) as error:
        typer.echo(f"End-to-end evaluation failed: {error}", err=True)
        raise typer.Exit(code=1) from None

    summary = {
        "schema": report.schema_version,
        "dataset": report.manifest.dataset_name,
        "scope_id": run_summary.scope_id,
        "ingested_documents": run_summary.ingested_documents,
        "failed_documents": run_summary.failed_documents,
        "configs_scored": len(report.metrics_by_config),
        "report_json": str(json_path),
        "report_md": str(md_path),
    }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    """Entry point for the ``kb-rag-eval`` CLI."""
    app()


if __name__ == "__main__":
    main()
