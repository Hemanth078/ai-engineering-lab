"""Safe document parsing for PDF, DOCX, TXT, and Markdown files."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass
class ParsedPage:
    page_number: int
    text: str


@dataclass
class ParsedDocument:
    filename: str
    file_type: str
    pages: List[ParsedPage]
    metadata: Dict[str, Any]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


def parse_document_bytes(filename: str, content: bytes) -> ParsedDocument:
    ext = Path(filename).suffix.lower()
    pages: List[ParsedPage] = []
    meta: Dict[str, Any] = {}

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(ParsedPage(page_number=idx, text=text))
        if reader.metadata:
            meta["pdf_title"] = str(reader.metadata.get("/Title") or "")
            meta["pdf_author"] = str(reader.metadata.get("/Author") or "")
        if not pages:
            pages.append(ParsedPage(page_number=1, text=""))

    elif ext == ".docx":
        doc = DocxDocument(io.BytesIO(content))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        # Approximate logical pages (~2500 chars each) for DOCX page references
        current_buf: List[str] = []
        current_len = 0
        page_num = 1
        for para in paragraphs:
            current_buf.append(para)
            current_len += len(para)
            if current_len >= 2500:
                pages.append(ParsedPage(page_number=page_num, text="\n\n".join(current_buf)))
                page_num += 1
                current_buf = []
                current_len = 0
        if current_buf or not pages:
            pages.append(ParsedPage(page_number=page_num, text="\n\n".join(current_buf)))
        meta["paragraph_count"] = len(paragraphs)

    elif ext in {".txt", ".md"}:
        decoded = content.decode("utf-8", errors="replace").strip()
        # Split Markdown/TXT into logical sections/pages of ~3000 chars for page-level referencing
        if not decoded:
            pages.append(ParsedPage(page_number=1, text=""))
        else:
            lines = decoded.splitlines()
            buf: List[str] = []
            char_acc = 0
            page_num = 1
            for line in lines:
                buf.append(line)
                char_acc += len(line) + 1
                if char_acc >= 3000:
                    pages.append(ParsedPage(page_number=page_num, text="\n".join(buf)))
                    page_num += 1
                    buf = []
                    char_acc = 0
            if buf:
                pages.append(ParsedPage(page_number=page_num, text="\n".join(buf)))
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    full = "\n\n".join(p.text for p in pages)
    meta["char_count"] = len(full)
    meta["word_count"] = len(full.split())
    meta["page_count"] = len(pages)

    return ParsedDocument(
        filename=filename,
        file_type=ext.lstrip("."),
        pages=pages,
        metadata=meta,
    )
