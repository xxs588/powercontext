# Knowledge Base RAG Evaluation Suite

Offline-recomputable Phase 1 (non-LLM retrieval) evaluation suite for the PowerContext Knowledge Base plugin
(see [Issue #3423](https://github.com/oceanbase/powercontext/issues/3423)).

## Scope (Phase 1 — Non-LLM Retrieval Evaluation)

- **Dataset adapters (`prepare`)**:
  - Extensible adapter registry (`register_adapter` / `list_adapters` / `kb-rag-eval list-adapters`) with shared
    deterministic samplers (`sample_docs` and unbiased `sample_queries` + `background_pool_size`).
  - `multihop_rag` ([MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG), `ODC-BY`): validates URL uniqueness,
    evidence URL alignment, and verbatim `fact` substring alignment; renders Markdown preserving `title`, `Source`,
    `Published`, and verbatim `body`.
- **Production HTTP runner (`run`)**:
  - Drives the live Knowledge Base plugin strictly through `/v1/plugins/knowledge-base/api` (`GET /me/default-space` →
    `POST /knowledge-bases` → optional `PATCH /scopes/{scope_id}/settings` → batched `POST /scopes/{scope_id}/uploads`
    + unified polling of `GET /scopes/{scope_id}/imports/{request_id}` → `POST /scopes/{scope_id}/retrieve`).
  - Supports batched ingestion (`--upload-batch-size`), concurrent / multi-endpoint retrieval (`--retrieve-workers`,
    repeatable `--retrieve-url`), streaming `retrieval_trace.jsonl` persistence with `--resume`, and server-side
    chunking distribution inspection (`chunk_stats.json`).
- **Document-level IR metrics (`score`, primary)**:
  - Computed with [`ir-measures`](https://github.com/terrierteam/ir_measures) backed by `pytrec_eval-terrier`
    (`R@K`, `P@K`, `RR@K`, `AP@K`, `Success@K`, optional `nDCG@K`), supporting multi-cutoff offline evaluation via
    `ir.cutoffs` (e.g., retrieve once at `top_k=10` and score at `K = 1, 3, 5, 10`).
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
# Or run all three steps with batched upload and concurrent retrieval
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval run-all \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke \
  --upload-batch-size 20 \
  --retrieve-workers 4
```

Use `--source-dir <path>` on `prepare` or `run-all` if raw dataset files are already downloaded locally, `--resume` on
`run` to continue an interrupted trace run, repeatable `--retrieve-url <url>` to fan out concurrent retrieval across
read-only server shards, and `kb-rag-eval list-adapters` to inspect registered adapters.

For detailed instructions on using built-in datasets or onboarding a new dataset adapter, see
[DATASETS.md](DATASETS.md).

## Development & Tests

```bash
uv run --project evaluation --extra knowledge-base-rag pytest evaluation/knowledge_base_rag/tests -m "not live"
uv run --project evaluation ruff check evaluation/knowledge_base_rag
uv run --project evaluation ruff format --check evaluation/knowledge_base_rag
uv run --directory evaluation ty check knowledge_base_rag/src
```
