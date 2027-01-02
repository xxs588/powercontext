# 知识库 RAG 评测：数据集使用与新数据集接入指南

本文档面向使用和扩展 `evaluation/knowledge_base_rag/`（Phase 1 无 LLM 检索评测套件）的开发者，说明：

1. 如何运行内置数据集（`multihop_rag`、`dureader_retrieval`、`crud_rag`）；
2. 如何选择抽样口径与多截断参数（避免大语料入库过慢或指标漂移）；
3. 如何为新的公开/自定义数据集编写、注册并验证 `DatasetAdapter`。

---

## 一、查看与运行已有数据集

### 1. 查看已注册的数据集适配器及其能力

```bash
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval list-adapters
```

输出会列出每个适配器的 `capabilities`：

| 适配器名 | 语言 | 典型规模 | 金标粒度 | 句级证据 (`reference_contexts`) | 无答案切片 (`has_answer=False`) | 推荐抽样口径 |
| --- | --- | --- | --- | --- | --- | --- |
| `multihop_rag` | 英文 | 609 篇 / 2,556 题 | 多文档（2–4 篇/题） | 是 | 是（301 题） | 全量或 `sample_docs` |
| `dureader_retrieval` | 中文 | 100,001 段 / 2,000 题 | 段落级（支持分级相关度） | 否 | 否 | `sample_queries` + `background_pool_size` |
| `crud_rag` | 中文 | 约 8 万篇新闻 / 多任务 | 生成参考答案（无稳定文档 qrels） | 否 | 否 | 本地 `source_dir` + Read 子集 `sample_queries` |

### 2. 快速运行示例

```bash
# MultiHop-RAG Smoke（30 篇，seed=42）
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval run-all \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke

# 并发检索 + 批量入库（例如对全量 MultiHop-RAG 提速）
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval run \
  --config evaluation/knowledge_base_rag/configs/multihop_rag.yaml \
  --work-dir .artifacts/kb-eval/multihop_full \
  --upload-batch-size 40 \
  --retrieve-workers 4

# 多只读分片 Server 并行检索（每个分片进程独占 SQLite/ONNX，消除单进程锁争抢）
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval run \
  --config evaluation/knowledge_base_rag/configs/multihop_rag.yaml \
  --work-dir .artifacts/kb-eval/multihop_full \
  --scope-id <已入库scope_id> \
  --retrieve-workers 4 \
  --retrieve-url http://127.0.0.1:18200 \
  --retrieve-url http://127.0.0.1:18201 \
  --retrieve-url http://127.0.0.1:18202 \
  --retrieve-url http://127.0.0.1:18203 \
  --resume
```

### 3. 本地离线数据目录（`--source-dir`）

如果原始数据集已提前下载到本地，可跳过远端拉取（具体文件名以对应 Adapter 声明为准）：

- **`multihop_rag`**：`--source-dir` 下需包含 `corpus.json`、`MultiHopRAG.json`。
- **其他数据集（如 `dureader_retrieval` 等）**：按对应 Adapter 的本地文件布局放入 `--source-dir` 即可。
- **`crud_rag`**：`--source-dir` 下需包含 `crud_split/split_merged.json` 和 `80000_docs/documents_dup_part_*`，也支持仓库根目录。CRUD-RAG 先接入 Read/QA 生成轨道；公开 split 不提供稳定的 corpus-to-question 文档 qrels，报告中的零值文档 IR 指标不可作为检索分数。

```bash
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval prepare \
  --config evaluation/knowledge_base_rag/configs/multihop_rag_smoke.yaml \
  --work-dir .artifacts/kb-eval/multihop_smoke \
  --source-dir /path/to/local/multihop_rag
```

### 4. 大规模运行的实用选项（执行优化与并发）

- **批量入库（`--upload-batch-size`）**：默认 `20`，按批提交 `POST /scopes/{scope_id}/uploads` 后统一轮询，使知识库插件 Worker 的 `max_sources=10` 批处理能力生效，避免逐篇冷启动。
- **并发检索（`--retrieve-workers`）**：默认 `1`（顺序测量单请求无争抢时延）；调大后使用线程池并发调用 `POST /scopes/{scope_id}/retrieve`（每线程独立 `KnowledgeBaseClient` 连接池），提升大题集吞吐。
- **多只读实例分片检索（`--retrieve-url`）**：可重复传入多个同库只读 Server 地址，并发 worker 自动按轮询分发请求，在 SQLite 本地场景下突破单插件进程 GIL / 读争抢瓶颈。
- **单次检索 + 多截断离线打分（`ir.cutoffs`）**：当服务端满足前缀一致时，可在 YAML 中仅配置 `retrieval.top_k: [10]` 并设置 `ir.cutoffs: [1, 3, 5, 10]`（或离线打分时传 `--cutoff 1 --cutoff 3 --cutoff 5 --cutoff 10`），减少重复 `/retrieve` 请求。
- **流式写盘与断点续跑（`--resume`）**：`run` 阶段逐条将结果安全追加写入 `retrieval_trace.jsonl`；若中途中断，传入 `--scope-id <已建库ID> --resume` 即可跳过已完成 `(query_id, mode, top_k)` 继续运行。
- **自定义报告目录（`--output-dir`）**：`kb-rag-eval score` 默认将 `report.json` / `report.md` 写入 `--work-dir`，可通过 `--output-dir` 另行指定输出路径。

---

## 二、如何接入一个新数据集（5 步标准流程）

所有数据集在进入 `ir-measures` 打分引擎之前，只需通过 `DatasetAdapter` 归一为两类数据契约（定义在 `src/powercontext_eval_knowledge_base_rag/models.py`）：

- **`CorpusDocument`**：`doc_id`、`relative_path`、`content_bytes`（UTF-8 Markdown 等）、`title`、`metadata`
- **`EvalQuestion`**：`query_id`、`question`、`reference_doc_ids`、`reference_contexts`（可选）、`reference_answer`（可选）、`has_answer`、`question_type`、`metadata`（分级相关度写入 `metadata["relevance_grades"] = {doc_id: int_grade}`）

### 第 1 步：确定数据集特性与口径

动工前先确认 4 件事：

1. **评估粒度**：跨文档/段落检索（每篇文档或每条 passage 对应一个唯一 `doc_id`）可直接走文档级 `ir-measures`；若数据集是单篇长文档内定位，需把可独立溯源的单元映射为唯一 `doc_id` 或明确标记适用边界。
2. **相关度类型**：二值相关直接填 `reference_doc_ids`；分级相关（0/1/2/3）同时写入 `metadata["relevance_grades"]`，`ir-measures` 会自动用于 `nDCG@K`。
3. **证据句与无答案题**：有逐字证据句填 `reference_contexts`（否则留空 `[]`，报告会自动跳过证据句诊断与 MultiHop-RAG 论文子串口径）；无答案题设 `has_answer=False`（自动物理隔离到 `unanswerable_slice`，不污染主 IR 指标）。
4. **语料规模与抽样口径**：
   - 千篇以内可直接全量或使用 `sample_documents_with_questions()`（`sample_docs`）；
   - 万篇以上（如 10 万级语料）**必须使用** `sample_queries_with_background_pool()`（`sample_queries` + `background_pool_size`），固定正样本查询和互不重叠的背景负样本池规模，避免分数随池子大小漂移。

### 第 2 步：实现 `DatasetAdapter`

在 `evaluation/knowledge_base_rag/src/powercontext_eval_knowledge_base_rag/adapters/` 下新建模块（例如 `my_dataset.py`），并保留仓库要求的 Apache-2.0 文件头：

```python
# Copyright (c) 2026 OceanBase.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# ...

"""MyDataset public dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from powercontext_eval_knowledge_base_rag.adapters.base import (
    AdapterCapabilities,
    PreparedDataset,
    download_file,
    sample_documents_with_questions,
    sample_queries_with_background_pool,
    sha256_file,
)
from powercontext_eval_knowledge_base_rag.config import AdapterName, DatasetConfig
from powercontext_eval_knowledge_base_rag.models import CorpusDocument, EvalQuestion


class MyDatasetAdapter:
    """Adapter for MyDataset."""

    name: AdapterName = "my_dataset"
    capabilities = AdapterCapabilities(
        has_doc_qrels=True,
        has_graded_relevance=False,
        has_evidence_sentences=False,
        has_unanswerable_queries=False,
        supported_paper_protocols=(),
    )

    def prepare(
        self,
        config: DatasetConfig,
        *,
        work_dir: Path,
        source_dir: Path | None = None,
    ) -> PreparedDataset:
        # 1. 解析原始文件（优先支持 --source-dir 离线加载，缺省再用 download_file 拉取固定 revision）
        # 2. 做严格对齐校验：唯一 doc_id、qrels 中所有正样本 doc_id 均存在于语料中
        # 3. 渲染 Markdown（保留原文与影响检索的必要元信息，UTF-8 编码，relative_path 唯一且无 ..）
        documents: list[CorpusDocument] = []
        questions: list[EvalQuestion] = []

        # 4. 复用统一确定性抽样器
        if config.sample_queries is not None or config.background_pool_size is not None:
            documents, questions, sampling_meta = sample_queries_with_background_pool(
                documents,
                questions,
                sample_queries=config.sample_queries,
                background_pool_size=config.background_pool_size,
                seed=config.seed,
            )
        elif config.sample_docs is not None:
            documents, questions, sampling_meta = sample_documents_with_questions(
                documents,
                questions,
                sample_docs=config.sample_docs,
                seed=config.seed,
            )
        else:
            sampling_meta: dict[str, Any] = {
                "mode": "full",
                "seed": config.seed,
                "sample_docs": len(documents),
                "total_corpus_docs": len(documents),
                "selected_questions": len(questions),
            }

        return PreparedDataset(
            dataset_name="MyDataset",
            dataset_version="repo@pinned_commit_or_local",
            dataset_license="Apache-2.0",
            dataset_sha256={},  # 记录所有原始输入文件的 sha256_file(...)
            sampling=sampling_meta,
            documents=documents,
            questions=questions,
        )
```

### 第 3 步：注册 Adapter

- **合入仓库的内置数据集**：
  1. 在 `adapters/base.py` 的 `_ensure_builtin_adapters()` 中注册：
     `_ADAPTER_REGISTRY.setdefault("my_dataset", MyDatasetAdapter)`
  2. 在 `adapters/__init__.py` 与 `__init__.py` 中导出 `MyDatasetAdapter`。
- **外部脚本临时扩展（不改框架代码）**：
  在调用 `load_config()` / `prepare_dataset()` 之前执行一次：
  ```python
  from powercontext_eval_knowledge_base_rag.adapters import register_adapter

  register_adapter("my_dataset", MyDatasetAdapter)
  ```
  `DatasetConfig` 会动态校验已注册列表，无需修改 `config.py`。

### 第 4 步：添加配置文件（YAML）

在 `evaluation/knowledge_base_rag/configs/` 下新增 `<dataset>_smoke.yaml` 与 `<dataset>.yaml`（同样需带 Apache-2.0 文件头）：

```yaml
dataset:
  adapter: my_dataset
  sample_queries: 50
  background_pool_size: 150
  seed: 42
server:
  base_url: http://127.0.0.1:8123
  # 如 Server 开启鉴权，只填环境变量名，严禁写明文 api_key
  # api_key_env: PC_KB_API_KEY
retrieval:
  modes: [fts, vector, hybrid]
  top_k: [10]
  expand_document: true
ir:
  metrics: [recall, precision, mrr, map, hit, ndcg]
  cutoffs: [1, 3, 5, 10]
  paper_protocol: false
evidence_diagnostics:
  enabled: false
```

> 注意：`EvalConfig` 启用了 `extra="forbid"`，禁止在配置中写入明文密钥（如 `api_key`）或未定义字段。Phase 2 的 `generation` 与 `ragas` 分组默认关闭（`enabled: false`），仅在运行 `kb-rag-eval generate` / `kb-rag-eval score-ragas` 时按需启用。

### 第 5 步：补齐测试并验证

1. 在 `evaluation/knowledge_base_rag/tests/test_adapters.py` 中补充离线测试：
   - 最小本地 fixture 构造与 `prepare()` 归一化断言；
   - 对齐破坏用例（重复 ID、悬空 qrels ID 等）必须快速抛 `ValueError`；
   - 相同 `seed` 两次抽样结果完全一致，且所有已选正样本的金标文档 100% 落在抽样语料内；
   - 新增 YAML 配置文件通过 `load_config()` 校验。
2. 在 `evaluation/knowledge_base_rag/tests/test_client_pipeline.py` 中补充一条针对 mock Server 的 `prepare → run → score` 闭环测试。
3. 运行完整本地检查：

```bash
# 1. 校验注册与配置
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval list-adapters
uv run --project evaluation --extra knowledge-base-rag kb-rag-eval validate-config \
  --config evaluation/knowledge_base_rag/configs/<dataset>_smoke.yaml

# 2. 单元测试、代码规范与类型检查
uv run --project evaluation --extra knowledge-base-rag pytest evaluation/knowledge_base_rag/tests -m "not live"
uv run --project evaluation ruff check evaluation/knowledge_base_rag
uv run --project evaluation ruff format --check evaluation/knowledge_base_rag
uv run --directory evaluation ty check knowledge_base_rag/src
```

---

## 三、常见问题与约束提醒

- **不要跨数据集直接合并总分**：不同数据集的语料规模、金标数 $m$、语言和任务形态差异很大，应按数据集并列对照。
- **不要把无答案题混入主 IR 分母**：确保适配器正确标注 `has_answer=False`，让 `ir_eval.py` 自动隔离到 `unanswerable_slice`。
- **禁止提交私有数据、内部链接与评测产物**：原始下载缓存和运行报告请保持在 `.artifacts/kb-eval/<run_name>/`（已被 `.gitignore` 忽略），不要提交到仓库。
- **新增第三方依赖时同步锁文件**：若新数据集格式需要额外读取库，请添加到 `evaluation/pyproject.toml` 的 `[project.optional-dependencies].knowledge-base-rag` 并执行 `uv sync --project evaluation --extra knowledge-base-rag` 更新 `evaluation/uv.lock`。
