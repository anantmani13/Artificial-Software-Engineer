"""Swappable vector store module (Phase 7): Pinecone skill memory.

All Pinecone-specific code lives in this single file so you can swap to Qdrant,
Chroma, or FAISS later without touching any agent or graph code.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Protocol

from src.config import (
    get_google_api_key,
    get_pinecone_api_key,
    get_pinecone_cloud,
    get_pinecone_index_name,
    get_pinecone_region,
)

DEFAULT_EMBEDDING_DIM = 768
DEFAULT_NAMESPACE = "skills"


@dataclass
class SkillDocument:
    """One verified app or reusable snippet stored in skill memory."""

    id: str
    title: str
    request: str
    snippet: str
    score: float = 0.0
    tags: list[str] | None = None


class SkillStore(Protocol):
    """Minimal interface any vector store backend must implement."""

    def add_skill(self, doc: SkillDocument) -> None: ...

    def search_skills(self, query: str, top_k: int = 3) -> list[SkillDocument]: ...


_EMBEDDINGS_UNAVAILABLE = False
_STORE_SINGLETON: SkillStore | None = None


def _embed_text(text: str, dim: int = DEFAULT_EMBEDDING_DIM) -> list[float]:
    """Embed text using Gemini embeddings; remember failure so searches stay instant."""
    global _EMBEDDINGS_UNAVAILABLE
    if _EMBEDDINGS_UNAVAILABLE:
        return _hash_embed(text, dim=dim)
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        embedder = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=get_google_api_key(),
        )
        return embedder.embed_query(text)
    except Exception:
        _EMBEDDINGS_UNAVAILABLE = True
        return _hash_embed(text, dim=dim)


def _hash_embed(text: str, dim: int = DEFAULT_EMBEDDING_DIM) -> list[float]:
    """Lightweight deterministic bag-of-words hash embedding (no network required)."""
    vec = [0.0] * dim
    tokens = text.lower().split()
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemorySkillStore:
    """Simple local store for unit tests and runs without PINECONE_API_KEY."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[list[float], SkillDocument]] = {}

    def add_skill(self, doc: SkillDocument) -> None:
        text = f"{doc.title}\n{doc.request}\n{doc.snippet}"
        self._items[doc.id] = (_hash_embed(text), doc)

    def search_skills(self, query: str, top_k: int = 3) -> list[SkillDocument]:
        if not self._items:
            return []
        q_vec = _hash_embed(query)
        scored = [
            SkillDocument(
                id=doc.id,
                title=doc.title,
                request=doc.request,
                snippet=doc.snippet,
                score=_cosine(q_vec, vec),
                tags=doc.tags,
            )
            for vec, doc in self._items.values()
        ]
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:top_k]


class PineconeSkillStore:
    """Pinecone Starter-plan serverless backend for verified app skills."""

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        cloud: str | None = None,
        region: str | None = None,
        namespace: str = DEFAULT_NAMESPACE,
        dimension: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        try:
            from pinecone import Pinecone, ServerlessSpec
        except ImportError as exc:
            raise RuntimeError(
                "Pinecone SDK is not installed. Run: pip install pinecone"
            ) from exc

        key = api_key or get_pinecone_api_key()
        if not key:
            raise RuntimeError("PINECONE_API_KEY is not set in .env.")

        self.index_name = index_name or get_pinecone_index_name()
        self.namespace = namespace
        self._pc = Pinecone(api_key=key)

        existing = set(self._pc.list_indexes().names())
        if self.index_name not in existing:
            self._pc.create_index(
                name=self.index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=cloud or get_pinecone_cloud(),
                    region=region or get_pinecone_region(),
                ),
            )

        self._index = self._pc.index(self.index_name)

    def add_skill(self, doc: SkillDocument) -> None:
        text = f"{doc.title}\n{doc.request}\n{doc.snippet}"
        vector = _embed_text(text)
        metadata = {
            "title": doc.title,
            "request": doc.request[:500],
            "snippet": doc.snippet[:4000],
            "tags": doc.tags or [],
        }
        self._index.upsert(
            vectors=[(doc.id, vector, metadata)],
            namespace=self.namespace,
        )

    def search_skills(self, query: str, top_k: int = 3) -> list[SkillDocument]:
        q_vec = _embed_text(query)
        response = self._index.query(
            namespace=self.namespace,
            vector=q_vec,
            top_k=top_k,
            include_metadata=True,
        )
        results: list[SkillDocument] = []
        for match in getattr(response, "matches", []) or []:
            meta = getattr(match, "metadata", {}) or {}
            results.append(
                SkillDocument(
                    id=match.id,
                    title=str(meta.get("title", "")),
                    request=str(meta.get("request", "")),
                    snippet=str(meta.get("snippet", "")),
                    score=float(getattr(match, "score", 0.0)),
                    tags=list(meta.get("tags", []) or []),
                )
            )
        return results


def get_skill_store() -> SkillStore:
    """Return cached PineconeSkillStore when configured, otherwise InMemorySkillStore."""
    global _STORE_SINGLETON
    if _STORE_SINGLETON is not None:
        return _STORE_SINGLETON
    if get_pinecone_api_key():
        try:
            _STORE_SINGLETON = PineconeSkillStore()
            return _STORE_SINGLETON
        except Exception:
            pass
    _STORE_SINGLETON = InMemorySkillStore()
    return _STORE_SINGLETON
