from __future__ import annotations

from dataclasses import dataclass

from .pdf_loader import PageText
from utils.progress import progress_iter


@dataclass
class TextChunk:
    chunk_id: str
    page: int
    text: str


def split_pages(pages: list[PageText], chunk_size: int = 900, chunk_overlap: int = 120) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for page in progress_iter(pages, desc="RAG split pages", total=len(pages)):
        text = page.text.strip()
        if not text:
            continue
        start = 0
        local_idx = 0
        step = max(1, chunk_size - chunk_overlap)
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(TextChunk(chunk_id=f"p{page.page}_{local_idx}", page=page.page, text=piece))
            local_idx += 1
            start += step
    return chunks
