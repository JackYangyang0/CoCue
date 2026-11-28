from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils.progress import progress_iter


@dataclass
class PageText:
    page: int
    text: str


def load_pdf_pages(pdf_path: str | Path) -> list[PageText]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Missing dependency: pip install pypdf") from exc

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Standard PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[PageText] = []
    for index, page in enumerate(progress_iter(reader.pages, desc="RAG load PDF pages", total=len(reader.pages)), 1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if text:
            pages.append(PageText(page=index, text=text))
    return pages
