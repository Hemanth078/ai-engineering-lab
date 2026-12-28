"""Configurable fixed-size and recursive text chunking with page attribution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.modules.trustlens.parser import ParsedPage


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    content: str
    token_count: int


def _fixed_split(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    step = max(1, chunk_size - chunk_overlap)
    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        start += step
    return chunks


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int, separators: List[str]) -> List[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    if not separators:
        return _fixed_split(clean, chunk_size, chunk_overlap)

    sep = separators[0]
    rest_seps = separators[1:]
    parts = clean.split(sep) if sep else list(clean)

    if len(parts) == 1:
        return _recursive_split(clean, chunk_size, chunk_overlap, rest_seps)

    chunks: List[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        candidate = f"{current}{sep}{part}".strip() if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > chunk_size:
                subchunks = _recursive_split(part, chunk_size, chunk_overlap, rest_seps)
                chunks.extend(subchunks)
                current = ""
            else:
                # Carry overlap tail from previous chunk if available
                if chunk_overlap > 0 and chunks:
                    tail = chunks[-1][-chunk_overlap:]
                    merged = f"{tail} {part}".strip()
                    current = merged if len(merged) <= chunk_size else part
                else:
                    current = part
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(
    pages: List[ParsedPage],
    *,
    strategy: str = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> List[TextChunk]:
    """Chunk parsed document pages while preserving page numbers."""
    chunk_size = max(100, min(chunk_size, 4000))
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))

    result: List[TextChunk] = []
    idx = 0
    for page in pages:
        if not page.text.strip():
            continue
        if strategy == "fixed":
            pieces = _fixed_split(page.text, chunk_size, chunk_overlap)
        else:
            pieces = _recursive_split(
                page.text,
                chunk_size,
                chunk_overlap,
                separators=["\n\n", "\n", ". ", " "],
            )
        for piece in pieces:
            result.append(
                TextChunk(
                    chunk_index=idx,
                    page_number=page.page_number,
                    content=piece,
                    token_count=len(piece.split()),
                )
            )
            idx += 1
    return result
