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

"""Pydantic configuration contracts and YAML loader for Knowledge Base RAG evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from powercontext_eval_knowledge_base_rag.models import RetrievalMode, _assert_no_secret_keys

AdapterName = str
IRMetricName = Literal["recall", "precision", "mrr", "map", "hit", "ndcg"]
EvidenceAlgorithmName = Literal["whitespace_normalized_partial_ratio"]
LLMProviderName = Literal["openai_compatible"]
RagasMetricName = Literal[
    "answer_accuracy",
    "faithfulness",
    "answer_relevancy",
    "noise_sensitivity",
    "context_relevance",
    "context_precision",
    "context_recall",
]
ContextRecallReferenceSource = Literal["reference_contexts", "reference_answer"]

DEFAULT_RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("fts", "vector", "hybrid")
DEFAULT_TOP_K: tuple[int, ...] = (3, 5, 10)
DEFAULT_IR_METRICS: tuple[IRMetricName, ...] = ("recall", "precision", "mrr", "map", "hit")
DEFAULT_RAGAS_METRICS: tuple[RagasMetricName, ...] = ("answer_accuracy", "faithfulness")
GENERATION_REQUIRED_RAGAS_METRICS: frozenset[RagasMetricName] = frozenset(
    {"answer_accuracy", "faithfulness", "answer_relevancy", "noise_sensitivity"}
)
EMBEDDING_REQUIRED_RAGAS_METRICS: frozenset[RagasMetricName] = frozenset({"answer_relevancy"})
DEFAULT_GENERATION_PROMPT_VERSION = "kb-rag-gen-v1"
DEFAULT_UNANSWERABLE_RESPONSE = "Insufficient information."


def _validate_http_endpoint_url(value: str, *, field_label: str) -> str:
    normalized = value.strip().rstrip("/")
    parsed = urlsplit(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{field_label} must start with 'http://' or 'https://' and include a host")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_label} must not embed credentials in the URL")
    return normalized


class _StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


KNOWN_ADAPTER_NAMES: frozenset[str] = frozenset({"crud_rag", "multihop_rag", "dureader_retrieval"})


class DatasetConfig(_StrictConfig):
    """Dataset selection and deterministic sampling configuration."""

    adapter: AdapterName = Field(min_length=1)
    split: str | None = None
    sample_docs: int | None = Field(default=None, ge=1)
    sample_queries: int | None = Field(default=None, ge=1)
    background_pool_size: int | None = Field(default=None, ge=0)
    seed: int = 42
    cache_dir: str | None = None

    @field_validator("adapter")
    @classmethod
    def _validate_registered_adapter(cls, value: str) -> str:
        from powercontext_eval_knowledge_base_rag.adapters.base import list_adapters

        normalized = value.strip()
        allowed = KNOWN_ADAPTER_NAMES | set(list_adapters())
        if normalized not in allowed:
            supported = ", ".join(repr(name) for name in sorted(allowed))
            raise ValueError(f"Unknown dataset adapter {value!r}. Supported adapters: {supported}")
        return normalized


class ServerConfig(_StrictConfig):
    """Production Knowledge Base HTTP server connection settings.

    Note: ``api_key_env`` names an environment variable for Knowledge Base HTTP
    authentication; plaintext secrets are forbidden.
    """

    base_url: str = Field(min_length=1)
    api_prefix: str = Field(default="/v1/plugins/knowledge-base/api", min_length=1)
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=120.0, gt=0.0)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("server.base_url must start with 'http://' or 'https://'")
        return normalized

    @field_validator("api_prefix")
    @classmethod
    def _validate_api_prefix(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized.startswith("/"):
            raise ValueError("server.api_prefix must start with '/'")
        return normalized.rstrip("/") or "/"


class ChunkingConfig(_StrictConfig):
    """Optional Knowledge Base chunking overrides applied via ``PATCH /settings``."""

    max_chars: int | None = Field(default=None, ge=1)
    overlap: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_overlap_lt_max_chars(self) -> ChunkingConfig:
        if self.max_chars is not None and self.overlap is not None and self.overlap >= self.max_chars:
            raise ValueError("knowledge_base.chunking.overlap must be strictly less than max_chars")
        return self


class KnowledgeBaseConfig(_StrictConfig):
    """Knowledge Base plugin settings for the isolated evaluation scope."""

    chunking: ChunkingConfig | None = None


class RetrievalConfig(_StrictConfig):
    """Retrieval execution grid and production context-assembly toggles."""

    modes: list[RetrievalMode] = Field(default_factory=lambda: list(DEFAULT_RETRIEVAL_MODES))
    top_k: list[int] = Field(default_factory=lambda: list(DEFAULT_TOP_K))
    expand_document: bool = True
    expand_section: bool = False
    expand_links: int = Field(default=0, ge=0)
    include_outline: bool = False
    context_max_chars: int | None = Field(default=None, ge=1)

    @field_validator("modes")
    @classmethod
    def _validate_modes(cls, value: list[RetrievalMode]) -> list[RetrievalMode]:
        if not value:
            raise ValueError("retrieval.modes must contain at least one mode")
        return list(dict.fromkeys(value))

    @field_validator("top_k")
    @classmethod
    def _validate_top_k(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("retrieval.top_k must contain at least one positive cutoff")
        for cutoff in value:
            if cutoff < 1:
                raise ValueError("retrieval.top_k entries must be >= 1")
        return list(dict.fromkeys(value))


class IRConfig(_StrictConfig):
    """Document-level standard IR metric settings (``ir-measures``)."""

    metrics: list[IRMetricName] = Field(default_factory=lambda: list(DEFAULT_IR_METRICS))
    cutoffs: list[int] | None = None
    paper_protocol: bool = False

    @field_validator("metrics")
    @classmethod
    def _validate_metrics(cls, value: list[IRMetricName]) -> list[IRMetricName]:
        if not value:
            raise ValueError("ir.metrics must contain at least one metric")
        return list(dict.fromkeys(value))

    @field_validator("cutoffs")
    @classmethod
    def _validate_cutoffs(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("ir.cutoffs, when provided, must contain at least one positive integer")
        for cutoff in value:
            if cutoff < 1:
                raise ValueError("ir.cutoffs entries must be >= 1")
        return list(dict.fromkeys(value))


class EvidenceDiagnosticsConfig(_StrictConfig):
    """Internal zero-LLM evidence-sentence diagnostic settings."""

    enabled: bool = True
    threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    algorithm: EvidenceAlgorithmName = "whitespace_normalized_partial_ratio"


class LLMClientConfig(_StrictConfig):
    """OpenAI-compatible LLM endpoint settings (secret-free; API key via env var)."""

    provider: LLMProviderName = "openai_compatible"
    model: str = Field(min_length=1)
    base_url: str | None = None
    base_url_env: str | None = None
    api_key_env: str = Field(default="OPENAI_API_KEY", min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_http_endpoint_url(value, field_label="llm.base_url")

    @field_validator("extra_body")
    @classmethod
    def _validate_extra_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        _assert_no_secret_keys(value, path="llm.extra_body")
        return value


class EmbeddingClientConfig(_StrictConfig):
    """OpenAI-compatible embedding endpoint settings (secret-free; API key via env var)."""

    provider: LLMProviderName = "openai_compatible"
    model: str = Field(min_length=1)
    base_url: str | None = None
    base_url_env: str | None = None
    api_key_env: str = Field(default="OPENAI_API_KEY", min_length=1)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_http_endpoint_url(value, field_label="embeddings.base_url")


class GenerationConfig(_StrictConfig):
    """Phase 2 fixed external generation LLM settings (RFC 3449 §5.3)."""

    enabled: bool = False
    llm: LLMClientConfig | None = None
    prompt_version: str = Field(default=DEFAULT_GENERATION_PROMPT_VERSION, min_length=1)
    concurrency: int = Field(default=4, ge=1)
    empty_context_response: str = Field(default=DEFAULT_UNANSWERABLE_RESPONSE, min_length=1)

    @model_validator(mode="after")
    def _validate_enabled_llm(self) -> GenerationConfig:
        if self.enabled and self.llm is None:
            raise ValueError("generation.llm is required when generation.enabled is true")
        return self


class RagasConfig(_StrictConfig):
    """Phase 2 Ragas 0.4.x ``ragas.metrics.collections`` evaluation settings (RFC 3449 §5.3–5.4)."""

    enabled: bool = False
    metrics: list[RagasMetricName] = Field(default_factory=lambda: list(DEFAULT_RAGAS_METRICS))
    llm: LLMClientConfig | None = None
    embeddings: EmbeddingClientConfig | None = None
    cutoffs: list[int] | None = None
    repeats: int = Field(default=1, ge=1, le=20)
    concurrency: int = Field(default=4, ge=1)
    context_recall_reference_source: ContextRecallReferenceSource = "reference_contexts"
    include_unanswerable_refusal: bool = True
    unanswerable_reference_answer: str = Field(default=DEFAULT_UNANSWERABLE_RESPONSE, min_length=1)

    @field_validator("metrics")
    @classmethod
    def _validate_metrics(cls, value: list[RagasMetricName]) -> list[RagasMetricName]:
        if not value:
            raise ValueError("ragas.metrics must contain at least one metric")
        return list(dict.fromkeys(value))

    @field_validator("cutoffs")
    @classmethod
    def _validate_cutoffs(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("ragas.cutoffs, when provided, must contain at least one positive integer")
        for cutoff in value:
            if cutoff < 1:
                raise ValueError("ragas.cutoffs entries must be >= 1")
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def _validate_enabled_dependencies(self) -> RagasConfig:
        if self.enabled and self.llm is None:
            raise ValueError("ragas.llm is required when ragas.enabled is true")
        if (
            self.enabled
            and any(m in EMBEDDING_REQUIRED_RAGAS_METRICS for m in self.metrics)
            and self.embeddings is None
        ):
            raise ValueError("ragas.embeddings is required when 'answer_relevancy' is included in ragas.metrics")
        return self


class EvalConfig(_StrictConfig):
    """Top-level Knowledge Base RAG evaluation configuration (Phase 1 + optional Phase 2)."""

    dataset: DatasetConfig
    server: ServerConfig
    knowledge_base: KnowledgeBaseConfig = Field(default_factory=KnowledgeBaseConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    ir: IRConfig = Field(default_factory=IRConfig)
    evidence_diagnostics: EvidenceDiagnosticsConfig = Field(default_factory=EvidenceDiagnosticsConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    ragas: RagasConfig = Field(default_factory=RagasConfig)

    @model_validator(mode="after")
    def _validate_dataset_ragas_constraints(self) -> EvalConfig:
        if (
            self.ragas.enabled
            and "context_recall" in self.ragas.metrics
            and self.dataset.adapter == "multihop_rag"
            and self.ragas.context_recall_reference_source == "reference_answer"
        ):
            raise ValueError(
                "MultiHop-RAG reference answers are 99.5% <= 3 words and must not be passed directly "
                "to ContextRecall (RFC 3449 §5.4). Set ragas.context_recall_reference_source to "
                "'reference_contexts' instead."
            )
        return self

    def effective_cutoffs(self) -> list[int]:
        """Return the IR evaluation cutoffs, defaulting to ``retrieval.top_k``."""
        return list(self.ir.cutoffs) if self.ir.cutoffs is not None else list(self.retrieval.top_k)

    def effective_ragas_cutoffs(self) -> list[int]:
        """Return the Phase 2 Ragas/generation cutoffs, defaulting to ``effective_cutoffs()``."""
        return list(self.ragas.cutoffs) if self.ragas.cutoffs is not None else self.effective_cutoffs()


def load_config(path: Path) -> EvalConfig:
    """Load and validate a YAML evaluation configuration file."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load YAML configs. Install the extra with: "
            "uv sync --project evaluation --extra knowledge-base-rag"
        ) from exc

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected a YAML mapping at the root of {path}")
    return EvalConfig.model_validate(raw)
