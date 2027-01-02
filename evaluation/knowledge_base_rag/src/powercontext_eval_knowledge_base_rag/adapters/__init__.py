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

"""Dataset adapters for Phase 1 Knowledge Base RAG evaluation."""

from __future__ import annotations

from powercontext_eval_knowledge_base_rag.adapters.base import (
    AdapterCapabilities,
    DatasetAdapter,
    PreparedDataset,
    download_file,
    get_adapter,
    get_adapter_capabilities,
    list_adapters,
    register_adapter,
    sample_documents_with_questions,
    sample_queries_with_background_pool,
    sha256_bytes,
    sha256_file,
)
from powercontext_eval_knowledge_base_rag.adapters.crud_rag import CRUDRAGAdapter
from powercontext_eval_knowledge_base_rag.adapters.multihop_rag import MultiHopRAGAdapter

__all__ = [
    "AdapterCapabilities",
    "CRUDRAGAdapter",
    "DatasetAdapter",
    "MultiHopRAGAdapter",
    "PreparedDataset",
    "download_file",
    "get_adapter",
    "get_adapter_capabilities",
    "list_adapters",
    "register_adapter",
    "sample_documents_with_questions",
    "sample_queries_with_background_pool",
    "sha256_bytes",
    "sha256_file",
]
