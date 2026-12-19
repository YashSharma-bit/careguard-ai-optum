from __future__ import annotations

import hashlib
import math
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import settings


class LocalHashEmbeddings(Embeddings):
    """Deterministic normalized n-gram + token embeddings for offline FAISS semantic search."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [t.strip(".,:;()[]`\"'/?").lower() for t in text.split() if len(t) > 1]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
            # Add character trigrams for morphological matching (e.g. immunization/immunizations)
            if len(token) >= 4:
                for i in range(len(token) - 2):
                    tri = token[i : i + 3]
                    tri_digest = hashlib.sha256(tri.encode("utf-8")).digest()
                    tri_idx = int.from_bytes(tri_digest[:2], "big") % self.dim
                    tri_sign = 1.0 if tri_digest[2] % 2 == 0 else -1.0
                    vec[tri_idx] += 0.35 * tri_sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class PolicyRAGStore:
    """LangChain + FAISS retriever over healthcare clinical and payer policy documents."""

    def __init__(self, kb_dir: Path | None = None) -> None:
        self.kb_dir = kb_dir or settings.knowledge_base_dir
        self._vector_store: FAISS | None = None

    def _get_embeddings(self) -> Embeddings:
        if settings.openai_api_key:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(api_key=settings.openai_api_key)
        return LocalHashEmbeddings()

    def build_index(self) -> FAISS:
        docs: list[Document] = []
        for md_file in sorted(self.kb_dir.glob("*.md")):
            content = md_file.read_text(encoding="utf-8")
            title = content.splitlines()[0].lstrip("# ").strip()
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": md_file.name, "title": title},
                )
            )
        self._vector_store = FAISS.from_documents(docs, self._get_embeddings())
        return self._vector_store

    def retrieve(self, query: str, k: int = 2) -> list[dict[str, object]]:
        if self._vector_store is None:
            self.build_index()
        assert self._vector_store is not None

        pairs = self._vector_store.similarity_search_with_score(query, k=k)
        results: list[dict[str, object]] = []
        for doc, l2_distance in pairs:
            similarity = round(1.0 / (1.0 + float(l2_distance)), 4)
            results.append(
                {
                    "source": doc.metadata.get("source", "unknown.md"),
                    "title": doc.metadata.get("title", "Policy"),
                    "score": similarity,
                    "content": doc.page_content,
                }
            )
        return results


policy_rag = PolicyRAGStore()
