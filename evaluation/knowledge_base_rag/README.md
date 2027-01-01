# Knowledge Base RAG Evaluation Suite

Offline-recomputable Phase 1 (non-LLM retrieval) evaluation suite for the PowerContext Knowledge Base plugin
(see [Issue #3423](https://github.com/oceanbase/powercontext/issues/3423)).

## Scope (Phase 1 — Non-LLM Retrieval Evaluation)

- **Dataset adapters (`prepare`)**:
  - `multihop_rag` ([MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG), `ODC-BY`): validates URL uniqueness,
    evidence URL alignment, and verbatim `fact` substring alignment; renders Markdown preserving `title`, `Source`,
    `Published`, and verbatim `body`; supports deterministic `sample_docs` + `seed` sampling.
  - `dureader_retrieval` ([MTEB DuRetrieval](https://huggingface.co/datasets/mteb/DuRetrieval)): pins the `dev`
    revision, validates corpus/query/relevance IDs, maps binary `score == 1` qrels, and supports deterministic
    query sampling with a background negative pool. With no sampling values in the dataset config, the adapter uses
    defaults of 200 queries and 1,000 background negatives; the seed is recorded in the manifest.
    Non-empty titles become a Markdown level-one heading, while empty titles add no heading and passage text remains
    verbatim in the UTF-8 Markdown bytes (the current production parser does not accept standalone TXT).
- **Production HTTP runner (`run`)**:
  - Drives the live Knowledge Base plugin strictly through `/v1/plugins/knowledge-base/api` (`GET /me/default-space` →
    `POST /knowledge-bases` → optional `PATCH /scopes/{scope_id}/settings` → `POST /scopes/{scope_id}/uploads` →
    poll `GET /scopes/{scope_id}/imports/{request_id}` → `POST /scopes/{scope_id}/retrieve`).
  - Inspects server-side chunking distribution via read-only `GET .../chunks` + `POST .../chunks/batch-get`
    (`chunk_stats.json`).
  - Saves `retrieval_trace.jsonl`, `doc_id_map.json`, `ingest_failures.json`, and `manifest.json`.
- **Document-level IR metrics (`score`, primary)**:
  - Computed with [`ir-measures`](https://github.com/terrierteam/ir_measures) backed by `pytrec_eval-terrier`
    (`R@K`, `P@K`, `RR@K`, `AP@K`, `Success@K`, optional `nDCG@K`).
  - Document deduplication by first occurrence order.
  - `has_answer == False` queries (`null_query`) are physically isolated into `unanswerable_slice`.
  - `has_answer == True` queries with empty hits remain in the primary denominator with score `0.0` and are listed in
    `empty_result_queries`.
  - Queries with failed gold-document ingestion remain in the primary denominator, with a parallel
    `metrics_excluding_ingest_failures` diagnostic view.
- **Evidence-sentence diagnostics (internal only)**:
  - Zero-LLM three-class matching (`exact` / `fuzzy` / `missing`) on delivered `retrieved_contexts` without
    concatenating chunks, plus an optional MultiHop-RAG paper protocol comparison column.
- **Reproducible reporting**:
  - Emits `report.json` (`schema: powercontext.kb-rag-eval-report/v1`) and `report.md` grouped by `(mode, top_k)`
    without combining metrics or datasets into a single total score.

## Installation

Install the shared `evaluation` environment with the `knowledge-base-rag` extra from the repository root:

```bash
uv sync --project evaluation --extra knowledge-base-rag --locked
```

## Usage

```bash
# 1. Prepare MultiHop-RAG smoke sample (30 articles, deterministic seed=42)
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval prepare \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke

# 2. Ingest into a running PowerContext Server and collect retrieval_trace.jsonl + chunk_stats.json
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval run \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke

# 3. Score offline and generate report.json + report.md
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval score \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke
```

Or run all three steps together with `kb-rag-eval run-all`:

```bash
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval run-all \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke
```

Use `--source-dir <path>` on `prepare` or `run-all` if raw dataset files are already downloaded locally. For
DuReader, the directory must contain `corpus/`, `queries/`, and `data/` Parquet files. Without `--source-dir`, the
adapter downloads its pinned revision into the run work directory.

If an ingestion run is interrupted, restart `run` with `--resume` and the same `--work-dir`. The runner records the
resume identity before ingestion starts and checks the dataset, corpus, questions, scope, effective chunking,
embedding metadata, and retrieval configuration before reusing any prior state. If the previous manifest recorded a
scope, it is reused automatically; pass `--scope-id` when resuming a run whose scope cannot be recovered from the
manifest.

Completed mappings are checkpointed atomically as each import reaches a published revision and are reused only when
their request ID, document ID, relative path, and published revision are present. Failed or incomplete documents are
retried with the same deterministic idempotency key. Older flat `doc_id_map.json` files remain readable for scoring,
but contain no published revision and are never reused for ingestion resume. A changed identity requires a fresh
work directory or an explicit non-resume run.

## Development & Tests

```bash
uv run --project evaluation --extra knowledge-base-rag pytest evaluation/knowledge_base_rag/tests -m "not live"
uv run --project evaluation ruff check evaluation/knowledge_base_rag
uv run --project evaluation ruff format --check evaluation/knowledge_base_rag
uv run --directory evaluation ty check knowledge_base_rag/src
```
