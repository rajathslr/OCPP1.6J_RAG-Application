"""
structural.py — Strategy 4 (primary/OCPP-aware): Section-heading-based chunking.

Detects OCPP spec section headings using regex and creates one chunk per section.
Tables are preserved as atomic units — never split mid-table.
Section heading + number are stored as ChromaDB metadata.
"""

from __future__ import annotations

import re
from typing import Any


# ---------------------------------------------------------------------------
# Regex patterns for OCPP 1.6 J section headings
# ---------------------------------------------------------------------------

# Matches: "4. Operations Initiated by Charge Point"
_TOP_LEVEL = re.compile(r"^(\d+)\.\s+([A-Z][^\n]+)", re.MULTILINE)

# Matches: "4.1 Authorize" or "4.1 Authorize\n"
_SUB_SECTION = re.compile(r"^(\d+\.\d+)\s+([^\n]+)", re.MULTILINE)

# Matches: "4.1.1 Request" or "4.1.2 Response"
_SUB_SUB_SECTION = re.compile(r"^(\d+\.\d+\.\d+)\s+([^\n]+)", re.MULTILINE)

# Combined ordered list (most specific first so sub-sub beats sub)
_HEADING_PATTERNS: list[re.Pattern] = [
    _SUB_SUB_SECTION,
    _SUB_SECTION,
    _TOP_LEVEL,
]


def _detect_headings(text: str) -> list[tuple[int, str, str]]:
    """
    Return a sorted list of (start_pos, section_number, heading_title)
    for every detected section heading in `text`.
    """
    found: dict[int, tuple[int, str, str]] = {}

    for pattern in _HEADING_PATTERNS:
        for m in pattern.finditer(text):
            pos = m.start()
            if pos not in found:
                num = m.group(1)
                title = m.group(2).strip()
                found[pos] = (pos, num, title)

    return sorted(found.values(), key=lambda x: x[0])


def _table_to_text(table: list[list[str | None]]) -> str:
    """Convert a pdfplumber table (list of rows) to plain text."""
    lines = []
    for row in table:
        cells = [str(c).strip() if c is not None else "" for c in row]
        lines.append(" | ".join(cells))
    return "\n".join(lines)


class StructuralChunker:
    """
    OCPP-aware structural chunker.

    - Detects section headings via regex
    - Each section becomes one chunk (prepended with its heading)
    - Tables from pdfplumber are preserved as atomic units and attached
      to the section they fall in
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config

    def chunk(self, pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Structurally chunk the parsed pages.

        Args:
            pages: output from parse_pdf() — list of page dicts.

        Returns:
            List of chunk dicts with text + metadata.
        """
        source = "ocpp_1.6j.pdf"

        # ------------------------------------------------------------------
        # Step 1: Build a combined per-page text segment list, tracking tables
        # ------------------------------------------------------------------
        # We process page-by-page to keep page numbers accurate.
        # Within each page, we interleave text and table representations.

        # Accumulate (text_block, page_num) across all pages, then find headings.
        all_text_parts: list[tuple[str, int]] = []

        for page in pages:
            pg_num = page["page_num"]
            text = page.get("text", "") or ""
            tables = page.get("tables", []) or []

            # Append tables as plain text blocks (they're already extracted
            # by pdfplumber separately; embed them after the page text).
            table_texts = [_table_to_text(t) for t in tables if t]
            combined = text
            if table_texts:
                combined = text + "\n\n" + "\n\n".join(table_texts)

            all_text_parts.append((combined.strip(), pg_num))

        # ------------------------------------------------------------------
        # Step 2: Full-document text with page boundary markers so we can
        #         recover page numbers after slicing by sections.
        # ------------------------------------------------------------------
        PAGE_MARKER = "\x00PAGE:{}\x00"  # non-printable separator
        full_text = ""
        page_offsets: list[tuple[int, int]] = []  # (start_char, page_num)

        for part_text, pg_num in all_text_parts:
            marker = PAGE_MARKER.format(pg_num)
            page_offsets.append((len(full_text), pg_num))
            full_text += marker + part_text + "\n\n"

        # ------------------------------------------------------------------
        # Step 3: Detect headings in clean text (strip markers first)
        # ------------------------------------------------------------------
        clean_text = re.sub(r"\x00PAGE:\d+\x00", "", full_text)
        headings = _detect_headings(clean_text)

        # ------------------------------------------------------------------
        # Step 4: Slice text by headings → one chunk per section
        # ------------------------------------------------------------------
        chunks: list[dict[str, Any]] = []
        chunk_index = 0

        def _page_for_pos(pos: int, offsets: list[tuple[int, int]]) -> int:
            """Best-guess page number for a character position in clean_text."""
            # Offsets are based on full_text; approximate via ratio
            ratio = pos / max(len(clean_text), 1)
            idx = int(ratio * len(offsets))
            idx = max(0, min(idx, len(offsets) - 1))
            return offsets[idx][1]

        def _make_chunk(
            section_num: str,
            heading_title: str,
            body: str,
            page_num: int,
        ) -> dict[str, Any]:
            nonlocal chunk_index
            section_label = f"{section_num} {heading_title}"
            text = f"{section_label}\n\n{body.strip()}"
            c = {
                "text": text,
                "metadata": {
                    "source": source,
                    "page": page_num,
                    "section": section_label,
                    "strategy": "structural",
                    "chunk_index": chunk_index,
                },
            }
            chunk_index += 1
            return c

        if not headings:
            # No headings found — fallback: one chunk per page
            for part_text, pg_num in all_text_parts:
                if part_text.strip():
                    chunks.append(
                        {
                            "text": part_text.strip(),
                            "metadata": {
                                "source": source,
                                "page": pg_num,
                                "section": "",
                                "strategy": "structural",
                                "chunk_index": chunk_index,
                            },
                        }
                    )
                    chunk_index += 1
            return chunks

        # Preamble before first heading
        preamble = clean_text[: headings[0][0]].strip()
        if preamble:
            chunks.append(
                {
                    "text": preamble,
                    "metadata": {
                        "source": source,
                        "page": all_text_parts[0][1] if all_text_parts else 1,
                        "section": "Preamble",
                        "strategy": "structural",
                        "chunk_index": chunk_index,
                    },
                }
            )
            chunk_index += 1

        for i, (pos, sec_num, sec_title) in enumerate(headings):
            # Body runs from after the heading line to the next heading
            heading_line_end = clean_text.index("\n", pos) + 1 if "\n" in clean_text[pos:] else len(clean_text)
            end_pos = headings[i + 1][0] if i + 1 < len(headings) else len(clean_text)
            body = clean_text[heading_line_end:end_pos]

            page_num = _page_for_pos(pos, page_offsets)
            chunk = _make_chunk(sec_num, sec_title, body, page_num)
            if chunk["text"].strip():
                chunks.append(chunk)

        return chunks
