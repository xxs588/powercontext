# Knowledge Base RAG Evaluation Suite

Offline-recomputable Phase 1 (non-LLM retrieval) and Phase 2 (fixed external generation + Ragas 0.4.x judge)
evaluation suite for the PowerContext Knowledge Base plugin
(see [Issue #3423](https://github.com/oceanbase/powercontext/issues/3423)).

## Scope

### Phase 1 — Non-LLM Retrieval Evaluation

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

### Phase 2 — Fixed External Generation & Ragas 0.4.x Judge

- **Decoupled from retrieval**: Reuses saved `retrieval_trace.jsonl` without re-ingesting documents or repeating
  `/retrieve` calls.
- **Fixed external answer generation (`generate`)**:
  - Reads delivered `retrieved_contexts` and generates grounded answers (brief supporting evidence + final conclusion,
    or `"Insufficient information."` when evidence is insufficient) into `generation_trace.jsonl`.
  - Short-circuits empty contexts without invoking the generator LLM and supports streaming JSONL + `--resume`.
- **Ragas 0.4.x scoring (`score-ragas`)**:
  - Built exclusively on `ragas.metrics.collections` async `.ascore(...)` + `ragas.llms.llm_factory` (never legacy
    `evaluate()`), supporting `AnswerAccuracy`, `Faithfulness`, optional `AnswerRelevancy` / `NoiseSensitivity`, and
    retrieval-only semantic diagnostics (`ContextRelevance`, `ContextPrecisionWithReference`, `ContextRecall`).
  - Preserves zero-`NaN` invariants (empty contexts score `0.0` in the denominator), physically isolates `null_query`
    refusal accuracy, supports `--repeats N` variance reporting, and streams `ragas_trace.jsonl` for `--resume` and
    pure-offline re-aggregation via `kb-rag-eval score`.
- **Reproducible reporting**:
  - Emits `report.json` (`schema: powercontext.kb-rag-eval-report/v1`) and `report.md` grouped by `(mode, top_k)`
    displaying Phase 1 IR and Phase 2 Ragas tables side-by-side without combining metrics or datasets into a single
    total score.

## Installation

Install the shared `evaluation` environment from the repository root:

```bash
# Phase 1 only (zero LLM / Ragas dependencies)
uv sync --project evaluation --extra knowledge-base-rag --locked

# Phase 1 + Phase 2 (adds ragas>=0.4,<0.5 and openai)
uv sync --project evaluation --extra knowledge-base-rag-llm --locked
```

## Usage

### Phase 1 (Non-LLM Retrieval)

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

### Phase 2 (External Generation + Ragas 0.4.x)

Credentials are read strictly from environment variables (never written to YAML or artifacts):

```bash
export OPENAI_API_KEY="your-api-key"
# Optional for OpenAI-compatible gateways:
# export OPENAI_BASE_URL="https://your-gateway/v1"

# 4. Generate grounded answers over saved retrieval_trace.jsonl (skip if running retrieval-only Ragas metrics)
uv run --project evaluation --extra knowledge-base-rag-llm kb-rag-eval generate \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke_ragas.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke \
  --resume

# 5. Run Ragas 0.4.x scoring, persist ragas_trace.jsonl, and write merged Phase 1 + Phase 2 report.json / report.md
uv run --project evaluation --extra knowledge-base-rag-llm kb-rag-eval score-ragas \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke_ragas.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke \
  --repeats 2 \
  --resume

# Re-render merged reports purely offline (zero LLM calls) from saved traces:
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval score \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke_ragas.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke
```

Or run Phase 1 (`prepare` → `run` → `score`) together with `kb-rag-eval run-all`:

```bash
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval run-all \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke \
  --upload-batch-size 20 \
  --retrieve-workers 4
```

Use `--source-dir <path>` on `prepare` or `run-all` if raw dataset files are already downloaded locally, `--resume` on
`run` / `generate` / `score-ragas` to continue interrupted runs, repeatable `--retrieve-url <url>` to fan out
concurrent retrieval across read-only server shards, and `kb-rag-eval list-adapters` to inspect registered adapters.

For detailed instructions on using built-in datasets or onboarding a new dataset adapter, see
[DATASETS.md](DATASETS.md).

## Development & Tests

```bash
# Verify Phase 1 isolation (without Ragas installed)
uv run --project evaluation --extra knowledge-base-rag pytest evaluation/knowledge_base_rag/tests -m "not live"

# Verify full Phase 1 + Phase 2 suite (with Ragas 0.4.x installed)
uv run --project evaluation --extra knowledge-base-rag-llm pytest evaluation/knowledge_base_rag/tests -m "not live"

uv run --project evaluation ruff check evaluation/knowledge_base_rag
uv run --project evaluation ruff format --check evaluation/knowledge_base_rag
uv run --directory evaluation ty check knowledge_base_rag/src
```
