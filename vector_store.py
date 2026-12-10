"""Sentence Transformer embeddings and FAISS vector search index."""

import os
from typing import Any

# Disable Xet CAS backend and Windows symlink warnings for reliable model downloads.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class FAISSVectorStore:
    """In-memory FAISS vector store using normalized cosine similarity."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedder: SentenceTransformer | None = None,
    ) -> None:
        """Initialize the embedding model and empty index state.

        Args:
            model_name: HuggingFace Sentence Transformer model identifier.
            embedder: Optional pre-loaded SentenceTransformer instance (e.g., from cache).
        """
        self.model_name = model_name
        if embedder is not None:
            self.embedder = embedder
        else:
            # Prefer cached local weights first to avoid slow Hub network checks on startup.
            try:
                self.embedder = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                self.embedder = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self.documents: list[dict[str, Any]] = []

    def build_index(self, documents: list[dict[str, Any]]) -> None:
        """Generate embeddings for documents and store them in a FAISS index.

        Args:
            documents: List of document dictionaries containing 'document_text'.

        Raises:
            ValueError: If documents is empty.
        """
        if not documents:
            raise ValueError("Cannot build FAISS index from an empty document list.")

        self.documents = documents
        texts = [doc["document_text"] for doc in documents]
        embeddings = self.embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve the top-k most semantically similar FAQ records for a query.

        Args:
            query: User question string.
            top_k: Number of records to retrieve.

        Returns:
            List of matched record dictionaries including similarity_score and rank.

        Raises:
            RuntimeError: If the FAISS index has not been built yet.
        """
        if self.index is None or not self.documents:
            raise RuntimeError("Vector index has not been built. Call build_index() first.")

        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        k = min(top_k, len(self.documents))
        query_embedding = self.embedder.encode(
            [cleaned_query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_embedding = np.asarray(query_embedding, dtype=np.float32)

        scores, indices = self.index.search(query_embedding, k)

        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = dict(self.documents[idx])
            doc["rank"] = rank
            doc["similarity_score"] = round(float(score), 4)
            results.append(doc)

        return results
