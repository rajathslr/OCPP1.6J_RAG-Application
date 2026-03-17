"""
retriever.py — Similarity search against ChromaDB using local sentence-transformers.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


class Retriever:
    """Embed a query and fetch top-k chunks from ChromaDB."""

    def __init__(self, config: dict[str, Any]):
        import chromadb
        from sentence_transformers import SentenceTransformer

        self.config = config
        retrieval_cfg = config.get("retrieval", {})
        embeddings_cfg = config.get("embeddings", {})

        self.top_k = retrieval_cfg.get("top_k", 5)
        self.score_threshold = retrieval_cfg.get("score_threshold", 0.3)
        self.collection_name = retrieval_cfg.get("collection_name", "ocpp_spec")
        model_name = embeddings_cfg.get("model", "all-MiniLM-L6-v2")

        logger.info(f"Loading retriever (model={model_name}, collection={self.collection_name})")

        self.embedder = SentenceTransformer(model_name)

        vectordb_dir = str(ROOT / "vectordb")
        self.client = chromadb.PersistentClient(path=vectordb_dir)
        self.collection = self.client.get_collection(self.collection_name)

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """
        Embed the query and return top-k filtered results.

        Returns:
            List of dicts: {text, metadata, score}
            Ordered by relevance (best first).
            Score is 1 - cosine_distance (higher = more relevant).
        """
        query_embedding = self.embedder.encode([query], convert_to_numpy=True)

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        output = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score: 1 - (dist / 2) maps to [0, 1]
            score = 1.0 - (dist / 2.0)
            if score >= self.score_threshold:
                output.append(
                    {
                        "text": doc,
                        "metadata": meta,
                        "score": round(score, 4),
                    }
                )

        return output

    def count(self) -> int:
        """Return total number of chunks in the collection."""
        try:
            return self.collection.count()
        except Exception:
            return 0


def load_retriever(config_path: str = "config.yaml") -> Retriever:
    with open(ROOT / config_path) as f:
        config = yaml.safe_load(f)
    return Retriever(config)
