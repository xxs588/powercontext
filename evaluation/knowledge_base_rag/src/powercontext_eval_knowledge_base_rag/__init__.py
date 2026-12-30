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

"""Phase 1 (non-LLM) Knowledge Base RAG evaluation suite."""

from __future__ import annotations

from powercontext_eval_knowledge_base_rag.adapters import (
    AdapterCapabilities,
    DatasetAdapter,
    MultiHopRAGAdapter,
    PreparedDataset,
    get_adapter,
    get_adapter_capabilities,
    list_adapters,
    register_adapter,
    sample_documents_with_questions,
    sample_queries_with_background_pool,
)
from powercontext_eval_knowledge_base_rag.client import (
    ImportTimeoutError,
    KnowledgeBaseAPIError,
    KnowledgeBaseClient,
)
from powercontext_eval_knowledge_base_rag.config import EvalConfig, load_config
from powercontext_eval_knowledge_base_rag.evidence_diagnostics import (
    EvidenceDiagnosticsSummary,
    PaperProtocolSummary,
    evaluate_evidence_diagnostics,
    evaluate_paper_protocol,
)
from powercontext_eval_knowledge_base_rag.ir_eval import (
    IRConfigEvaluation,
    IRRuntimeInfo,
    resolve_retrieved_doc_ids,
    score_retrieval_traces,
)
from powercontext_eval_knowledge_base_rag.models import (
    REPORT_SCHEMA,
    TRACE_SCHEMA,
    CorpusDocument,
    EvalQuestion,
    IngestFailure,
    IngestMappingEntry,
    RetrievalHit,
    RetrievalMode,
    RetrievalTrace,
    RunManifest,
)
from powercontext_eval_knowledge_base_rag.pipeline import (
    CorpusIndexEntry,
    RunSummary,
    assemble_delivered_contexts,
    inspect_chunk_distribution,
    prepare_dataset,
    run_evaluation,
)
from powercontext_eval_knowledge_base_rag.reporting import (
    EvaluationReport,
    build_report,
    render_markdown_report,
    write_report_artifacts,
)

__all__ = [
    "REPORT_SCHEMA",
    "TRACE_SCHEMA",
    "AdapterCapabilities",
    "CorpusDocument",
    "CorpusIndexEntry",
    "DatasetAdapter",
    "EvalConfig",
    "EvalQuestion",
    "EvaluationReport",
    "EvidenceDiagnosticsSummary",
    "IRConfigEvaluation",
    "IRRuntimeInfo",
    "ImportTimeoutError",
    "IngestFailure",
    "IngestMappingEntry",
    "KnowledgeBaseAPIError",
    "KnowledgeBaseClient",
    "MultiHopRAGAdapter",
    "PaperProtocolSummary",
    "PreparedDataset",
    "RetrievalHit",
    "RetrievalMode",
    "RetrievalTrace",
    "RunManifest",
    "RunSummary",
    "assemble_delivered_contexts",
    "build_report",
    "evaluate_evidence_diagnostics",
    "evaluate_paper_protocol",
    "get_adapter",
    "get_adapter_capabilities",
    "inspect_chunk_distribution",
    "list_adapters",
    "load_config",
    "prepare_dataset",
    "register_adapter",
    "render_markdown_report",
    "resolve_retrieved_doc_ids",
    "run_evaluation",
    "sample_documents_with_questions",
    "sample_queries_with_background_pool",
    "score_retrieval_traces",
    "write_report_artifacts",
]
