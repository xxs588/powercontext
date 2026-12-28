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

"""Production HTTP client for the PowerContext Knowledge Base plugin API."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from typing import Any, Self

from powercontext_eval_knowledge_base_rag.config import ServerConfig
from powercontext_eval_knowledge_base_rag.models import RetrievalMode

MAX_UPLOAD_BYTES = 16 * 1024 * 1024
_RETRYABLE_STATUS_CODES = frozenset({502, 503, 504})


class KnowledgeBaseAPIError(RuntimeError):
    """Raised when a Knowledge Base HTTP API request returns a non-2xx response."""

    def __init__(self, *, method: str, url: str, status_code: int, detail: str) -> None:
        self.method = method
        self.url = url
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"{method} {url} failed with HTTP {status_code}: {detail}")


class ImportTimeoutError(TimeoutError):
    """Raised when an asynchronous Knowledge Base import does not finish in time."""


def _resolve_auth_headers(server: ServerConfig) -> dict[str, str]:
    if not server.api_key_env:
        return {}
    token = os.environ.get(server.api_key_env, "").strip()
    if not token:
        raise RuntimeError(
            f"Server config requires environment variable {server.api_key_env!r}, which is unset or empty."
        )
    auth_value = token if token.lower().startswith("bearer ") else f"Bearer {token}"
    return {"Authorization": auth_value}


class KnowledgeBaseClient:
    """Thin HTTP client targeting ``/v1/plugins/knowledge-base/api`` routes."""

    def __init__(
        self,
        server: ServerConfig,
        *,
        transport: Any | None = None,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError(
                "httpx is required for KnowledgeBaseClient. Install the extra with: "
                "uv sync --project evaluation --extra knowledge-base-rag"
            ) from exc

        self._httpx = httpx
        self.server = server
        self.api_base = f"{server.base_url}{server.api_prefix}"
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        headers = _resolve_auth_headers(server)
        self._client = httpx.Client(
            base_url=self.api_base,
            timeout=server.timeout_seconds,
            headers=headers,
            transport=transport,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        idempotent: bool = True,
    ) -> dict[str, Any]:
        attempts = (self.max_retries + 1) if idempotent else 1
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                response = self._client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                    content=content,
                    headers=headers,
                )
            except self._httpx.TransportError as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_seconds * (2**attempt))
                    continue
                raise KnowledgeBaseAPIError(
                    method=method,
                    url=f"{self.api_base}{path}",
                    status_code=0,
                    detail=f"transport error: {exc}",
                ) from exc

            if response.is_success:
                data = response.json()
                if not isinstance(data, dict):
                    raise KnowledgeBaseAPIError(
                        method=method,
                        url=str(response.url),
                        status_code=response.status_code,
                        detail=f"expected JSON object response, got {type(data).__name__}",
                    )
                return data

            detail = response.text.strip()[:500]
            if response.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                time.sleep(self.retry_backoff_seconds * (2**attempt))
                continue

            raise KnowledgeBaseAPIError(
                method=method,
                url=str(response.url),
                status_code=response.status_code,
                detail=detail,
            )

        raise RuntimeError(f"Unreachable retry state for {method} {path}: {last_error}")

    def get_default_space(self) -> dict[str, Any]:
        """Fetch the caller's default space via ``GET /me/default-space``."""
        return self._request_json("GET", "/me/default-space")

    def create_space(self, title: str, *, idempotency_key: str) -> dict[str, Any]:
        """Create an isolated space via ``POST /spaces``."""
        return self._request_json(
            "POST",
            "/spaces",
            json_body={"title": title, "idempotency_key": idempotency_key[:128]},
        )

    def create_knowledge_base(
        self,
        title: str,
        *,
        space_scope_id: str,
        idempotency_key: str,
        summary: str = "Knowledge-base RAG evaluation scope",
    ) -> dict[str, Any]:
        """Create (or idempotently retrieve) a Knowledge Base scope via ``POST /knowledge-bases``."""
        return self._request_json(
            "POST",
            "/knowledge-bases",
            json_body={
                "title": title,
                "space_scope_id": space_scope_id,
                "idempotency_key": idempotency_key[:128],
                "summary": summary,
            },
        )

    def get_settings(self, scope_id: str) -> dict[str, Any]:
        """Read effective Knowledge Base settings via ``GET /scopes/{scope_id}/settings``."""
        return self._request_json("GET", f"/scopes/{scope_id}/settings")

    def update_chunking(
        self,
        scope_id: str,
        *,
        max_chars: int | None = None,
        overlap: int | None = None,
    ) -> dict[str, Any]:
        """Apply chunking overrides via CAS ``PATCH /scopes/{scope_id}/settings``."""
        current = self.get_settings(scope_id)
        version = int(current["version"])
        chunking = dict(current.get("value", {}).get("chunking", {}))
        if max_chars is not None:
            chunking["max_chars"] = max_chars
        if overlap is not None:
            chunking["overlap"] = overlap
        return self._request_json(
            "PATCH",
            f"/scopes/{scope_id}/settings",
            json_body={"version": version, "chunking": chunking},
            idempotent=False,
        )

    def upload_document(
        self,
        scope_id: str,
        *,
        relative_path: str,
        content_bytes: bytes,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Upload raw document bytes via ``POST /scopes/{scope_id}/uploads``."""
        if len(content_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Document {relative_path!r} exceeds the 16 MiB upload limit ({len(content_bytes)} bytes)."
            )
        if not idempotency_key or len(idempotency_key) > 128:
            raise ValueError("idempotency_key must be 1..128 characters.")
        return self._request_json(
            "POST",
            f"/scopes/{scope_id}/uploads",
            params={"relative_path": relative_path, "idempotency_key": idempotency_key},
            content=content_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )

    def get_import_status(self, scope_id: str, request_id: str) -> dict[str, Any]:
        """Poll one import request via ``GET /scopes/{scope_id}/imports/{request_id}``."""
        return self._request_json("GET", f"/scopes/{scope_id}/imports/{request_id}")

    def wait_for_import(
        self,
        scope_id: str,
        request_id: str,
        *,
        poll_interval_seconds: float = 0.5,
        timeout_seconds: float = 180.0,
    ) -> dict[str, Any]:
        """Poll ``GET /imports/{request_id}`` until terminal state (``completed`` or ``failed``)."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            status = self.get_import_status(scope_id, request_id)
            state = str(status.get("state") or "")
            if state in {"completed", "failed"}:
                return status
            if time.monotonic() >= deadline:
                raise ImportTimeoutError(
                    f"Import request {request_id!r} in scope {scope_id!r} timed out after "
                    f"{timeout_seconds:.1f}s (last state={state!r})."
                )
            time.sleep(max(0.01, poll_interval_seconds))

    def list_chunks(
        self,
        scope_id: str,
        document_id: str,
        revision: int,
        *,
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        """List chunks for one document revision via read-only ``GET .../chunks``."""
        return self._request_json(
            "GET",
            f"/scopes/{scope_id}/documents/{document_id}/revisions/{revision}/chunks",
            params={"offset": offset, "limit": limit},
        )

    def batch_get_chunks(
        self,
        scope_id: str,
        document_id: str,
        revision: int,
        chunk_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Fetch full chunk text for up to 100 chunk IDs via ``POST .../chunks/batch-get``."""
        items: list[dict[str, Any]] = []
        unique_ids = list(dict.fromkeys(chunk_ids))
        for start in range(0, len(unique_ids), 100):
            batch = unique_ids[start : start + 100]
            response = self._request_json(
                "POST",
                f"/scopes/{scope_id}/documents/{document_id}/revisions/{revision}/chunks/batch-get",
                json_body={"chunk_ids": batch},
            )
            items.extend(response.get("items") or [])
        return items

    def retrieve(
        self,
        scope_id: str,
        *,
        query: str,
        mode: RetrievalMode = "hybrid",
        limit: int = 10,
        expand_document: bool = True,
        expand_section: bool = False,
        expand_links: int = 0,
        include_outline: bool = False,
    ) -> dict[str, Any]:
        """Execute production retrieval via ``POST /scopes/{scope_id}/retrieve``."""
        return self._request_json(
            "POST",
            f"/scopes/{scope_id}/retrieve",
            json_body={
                "query": query,
                "mode": mode,
                "limit": limit,
                "expand_document": expand_document,
                "expand_section": expand_section,
                "expand_links": expand_links,
                "include_outline": include_outline,
            },
        )
