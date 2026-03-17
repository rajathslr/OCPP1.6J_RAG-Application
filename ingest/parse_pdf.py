"""
parse_pdf.py — PDF parsing using pdfplumber (primary) + fitz/PyMuPDF (fallback).
Returns a list of page dicts: {page_num, text, tables}.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _parse_with_pdfplumber(pdf_path: str) -> list[dict[str, Any]]:
    """Primary parser: pdfplumber — excellent for tables and structured text."""
    import pdfplumber

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            tables = page.extract_tables() or []
            pages.append(
                {
                    "page_num": i + 1,
                    "total_pages": total,
                    "text": text,
                    "tables": tables,
                }
            )
    return pages


def _parse_with_fitz(pdf_path: str) -> list[dict[str, Any]]:
    """Fallback parser: PyMuPDF — works even on encrypted/scanned PDFs."""
    import fitz  # PyMuPDF

    pages = []
    doc = fitz.open(pdf_path)
    total = len(doc)
    for i, page in enumerate(doc):
        text = page.get_text("text") or ""
        pages.append(
            {
                "page_num": i + 1,
                "total_pages": total,
                "text": text,
                "tables": [],  # fitz doesn't extract tables natively
            }
        )
    doc.close()
    return pages


def parse_pdf(pdf_path: str) -> list[dict[str, Any]]:
    """
    Parse a PDF and return a list of page dictionaries.

    Each dict contains:
        - page_num (int): 1-indexed page number
        - total_pages (int): total pages in document
        - text (str): extracted text
        - tables (list): list of tables (list of rows) from pdfplumber

    Falls back to PyMuPDF if pdfplumber fails.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info(f"Parsing PDF: {path.name}")

    try:
        pages = _parse_with_pdfplumber(str(path))
        logger.info(
            f"pdfplumber parsed {len(pages)} pages from '{path.name}'"
        )
        return pages
    except Exception as e:
        logger.warning(
            f"pdfplumber failed ({e}), falling back to PyMuPDF…"
        )
        pages = _parse_with_fitz(str(path))
        logger.info(
            f"PyMuPDF parsed {len(pages)} pages from '{path.name}'"
        )
        return pages
