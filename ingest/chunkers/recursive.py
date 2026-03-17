"""
recursive.py — Strategy 2: Recursive character text splitting via LangChain.
"""

from __future__ import annotations

from typing import Any

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore


class RecursiveChunker:
    """Splits text recursively on paragraph/sentence/word boundaries."""

    def __init__(self, config: dict[str, Any]):
        chunking_cfg = config.get("chunking", {})
        self.chunk_size = chunking_cfg.get("chunk_size", 600)
        self.chunk_overlap = chunking_cfg.get("chunk_overlap", 60)

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )

    def chunk(self, pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Recursively split pages into chunks.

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

            splits = self.splitter.split_text(text)
            for split in splits:
                if split.strip():
                    chunks.append(
                        {
                            "text": split.strip(),
                            "metadata": {
                                "source": source,
                                "page": page["page_num"],
                                "section": "",
                                "strategy": "recursive",
                                "chunk_index": chunk_index,
                            },
                        }
                    )
                    chunk_index += 1

        return chunks
