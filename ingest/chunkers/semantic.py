"""
semantic.py — Strategy 3: Semantic chunking via sentence-level cosine similarity.

Groups adjacent sentences into chunks; starts a new chunk when similarity
between consecutive sentences drops below a threshold.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _split_into_sentences(text: str) -> list[str]:
    """Naïve sentence splitter — good enough for technical specs."""
    # Split on ". ", "! ", "? " and newlines
    raw = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [s.strip() for s in raw if s.strip()]


class SemanticChunker:
    """
    Embeds each sentence and groups them by cosine similarity.
    A new chunk begins when similarity to the next sentence drops below threshold.
    """

    SIMILARITY_THRESHOLD = 0.75

    def __init__(self, config: dict[str, Any]):
        from sentence_transformers import SentenceTransformer

        model_name = config.get("embeddings", {}).get(
            "model", "all-MiniLM-L6-v2"
        )
        self.model = SentenceTransformer(model_name)
        chunking_cfg = config.get("chunking", {})
        self.max_chunk_size = chunking_cfg.get("chunk_size", 600)

    def chunk(self, pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Semantically chunk pages by sentence-level similarity.

        Returns list of dicts:
            - text: chunk text
            - metadata: {source, page, section, strategy, chunk_index}
        """
        chunks = []
        chunk_index = 0
        source = "ocpp_1.6j.pdf"

        for page in pages:
            text = page.get("text", "").strip()
            if not text:
                continue

            sentences = _split_into_sentences(text)
            if not sentences:
                continue

            # Embed all sentences at once (batch is more efficient)
            embeddings = self.model.encode(sentences, show_progress_bar=False)

            current_group: list[str] = [sentences[0]]

            for i in range(1, len(sentences)):
                sim = _cosine_similarity(embeddings[i - 1], embeddings[i])

                # Check character budget as a hard cap
                current_text = " ".join(current_group)
                next_text = current_text + " " + sentences[i]

                if sim < self.SIMILARITY_THRESHOLD or len(next_text) > self.max_chunk_size:
                    # Flush current group as a chunk
                    chunk_text = " ".join(current_group).strip()
                    if chunk_text:
                        chunks.append(
                            {
                                "text": chunk_text,
                                "metadata": {
                                    "source": source,
                                    "page": page["page_num"],
                                    "section": "",
                                    "strategy": "semantic",
                                    "chunk_index": chunk_index,
                                },
                            }
                        )
                        chunk_index += 1
                    current_group = [sentences[i]]
                else:
                    current_group.append(sentences[i])

            # Flush last group
            chunk_text = " ".join(current_group).strip()
            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "metadata": {
                            "source": source,
                            "page": page["page_num"],
                            "section": "",
                            "strategy": "semantic",
                            "chunk_index": chunk_index,
                        },
                    }
                )
                chunk_index += 1

        return chunks
