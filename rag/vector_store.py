from __future__ import annotations

from hashlib import sha256
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .embedding_model import QwenEmbeddingModel
from .pdf_loader import load_pdf_pages
from .text_splitter import TextChunk, split_pages
from utils.progress import progress_iter


class RAGVectorStore:
    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        self.embedding_path = self.index_dir / "standard_embeddings.npz"
        self.chunk_path = self.index_dir / "standard_chunks.jsonl"
        self.meta_path = self.index_dir / "standard_meta.json"
        self.embeddings: np.ndarray | None = None
        self.chunks: list[dict[str, Any]] = []

    def exists(self) -> bool:
        return self.embedding_path.exists() and self.chunk_path.exists()

    def build(
        self,
        pdf_path: str | Path,
        embedding_model: QwenEmbeddingModel,
        batch_size: int,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        logging.info("RAG build: loading PDF pages")
        pages = load_pdf_pages(pdf_path)
        logging.info("RAG build: loaded %d non-empty pages", len(pages))
        logging.info("RAG build: splitting pages into chunks")
        chunks = split_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise ValueError("No text chunks extracted from standard PDF.")
        logging.info("RAG build: created %d chunks", len(chunks))

        texts = [chunk.text for chunk in chunks]
        logging.info("RAG build: encoding chunk embeddings")
        embeddings = embedding_model.encode(texts, batch_size=batch_size)
        logging.info("RAG build: saving embeddings to %s", self.embedding_path)
        np.savez_compressed(self.embedding_path, embeddings=embeddings)
        with self.chunk_path.open("w", encoding="utf-8", newline="\n") as f:
            for chunk in progress_iter(chunks, desc="RAG write chunks", total=len(chunks)):
                f.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")
        self.meta_path.write_text(
            json.dumps(
                {
                    "pdf_path": str(pdf_path),
                    "chunk_count": len(chunks),
                    "embedding_shape": list(embeddings.shape),
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logging.info("Built RAG index at %s with %d chunks", self.index_dir, len(chunks))
        self.embeddings = embeddings
        self.chunks = [chunk.__dict__ for chunk in chunks]

    def build_from_jsonl(
        self,
        jsonl_path: str | Path,
        embedding_model: QwenEmbeddingModel,
        batch_size: int,
    ) -> None:
        """Build a RAG index from structured classification/grading JSONL records."""

        jsonl_path = Path(jsonl_path)
        if not jsonl_path.exists():
            raise FileNotFoundError(f"RAG JSONL source not found: {jsonl_path}")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        chunks: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for index, line in enumerate(f, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("granularity") == "template_page" or "OCR\u9875" in str(record.get("path", "")):
                    logging.warning(
                        "RAG build: skip non-leaf classification record id=%s path=%s",
                        record.get("id"),
                        record.get("path"),
                    )
                    continue
                chunk = self._classification_record_to_chunk(record, index)
                chunks.append(chunk)
        if not chunks:
            raise ValueError(f"No RAG chunks loaded from JSONL source: {jsonl_path}")

        texts = [chunk["text"] for chunk in chunks]
        logging.info("RAG build: encoding %d structured classification chunks", len(chunks))
        embeddings = embedding_model.encode(texts, batch_size=batch_size)
        np.savez_compressed(self.embedding_path, embeddings=embeddings)
        with self.chunk_path.open("w", encoding="utf-8", newline="\n") as f:
            for chunk in progress_iter(chunks, desc="RAG write JSONL chunks", total=len(chunks)):
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        self.meta_path.write_text(
            json.dumps(
                {
                    "source_type": "classification_jsonl",
                    "jsonl_path": jsonl_path.name,
                    "catalog_sha256": sha256(jsonl_path.read_bytes()).hexdigest(),
                    "chunk_count": len(chunks),
                    "embedding_shape": list(embeddings.shape),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logging.info("Built structured RAG index at %s with %d chunks", self.index_dir, len(chunks))
        self.embeddings = embeddings
        self.chunks = chunks

    def is_built_from_jsonl(self, jsonl_path: str | Path) -> bool:
        if not self.exists() or not self.meta_path.exists():
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        return (
            meta.get("source_type") == "classification_jsonl"
            and meta.get("catalog_sha256") == sha256(Path(jsonl_path).read_bytes()).hexdigest()
        )

    @staticmethod
    def _classification_record_to_chunk(record: dict[str, Any], index: int) -> dict[str, Any]:
        source_pages = record.get("source_pages") or record.get("page_refs") or []
        if isinstance(source_pages, list):
            page = source_pages[0] if source_pages else None
        else:
            page = source_pages
            source_pages = [source_pages]
        chunk_id = record.get("id") or f"classification_rag_{index:04d}"
        path = record.get("path") or "-".join(
            str(value)
            for value in [
                record.get("business_line"),
                record.get("business_management"),
                record.get("data_primary_category"),
                record.get("data_secondary_category"),
            ]
            if value
        )
        level = record.get("level")
        level_name = record.get("level_name")
        text = record.get("retrieval_text") or (
            f"{path}. {record.get('description', '')}. "
            f"Minimum reference level: {level} ({level_name})."
        )
        return {
            "chunk_id": chunk_id,
            "text": text,
            "page": page,
            "source_pages": source_pages,
            "source": record.get("source", ""),
            "score": None,
            "classification_path": path,
            "business_line": record.get("business_line", ""),
            "business_management": record.get("business_management", ""),
            "data_primary_category": record.get("data_primary_category", ""),
            "data_secondary_category": record.get("data_secondary_category", ""),
            "description": record.get("description", ""),
            "level": level,
            "level_name": level_name,
            "institution_type": record.get("institution_type", ""),
            "granularity": record.get("granularity", ""),
            "raw_record": record,
        }

    def load(self) -> None:
        if not self.exists():
            raise FileNotFoundError(f"RAG index not found under {self.index_dir}")
        self.embeddings = np.load(self.embedding_path)["embeddings"]
        self.chunks = []
        with self.chunk_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))
        logging.info("Loaded RAG index: %d chunks", len(self.chunks))

    def retrieve(self, query: str, embedding_model: QwenEmbeddingModel, top_k: int = 6) -> list[dict[str, Any]]:
        if self.embeddings is None or not self.chunks:
            self.load()
        assert self.embeddings is not None
        logging.info("RAG retrieve: encoding query")
        query_vec = embedding_model.encode([query], batch_size=1)[0]
        logging.info("RAG retrieve: scoring %d chunks", len(self.chunks))
        scores = self.embeddings @ query_vec
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in progress_iter(top_indices, desc="RAG collect top chunks", total=len(top_indices)):
            chunk = dict(self.chunks[int(idx)])
            chunk["score"] = round(float(scores[int(idx)]), 6)
            results.append(chunk)
        logging.info("RAG retrieve: collected %d top chunks", len(results))
        return results


def _clean_build_from_jsonl(
    self: RAGVectorStore,
    jsonl_path: str | Path,
    embedding_model: QwenEmbeddingModel,
    batch_size: int,
) -> None:
    """Build a structured JSONL RAG index with leaf-only records."""

    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"RAG JSONL source not found: {jsonl_path}")
    self.index_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for index, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            path = str(record.get("path", ""))
            if record.get("granularity") == "template_page" or "OCR" in path or "\u9875" in path:
                logging.warning(
                    "RAG build: skip non-leaf classification record id=%s path=%s",
                    record.get("id"),
                    record.get("path"),
                )
                continue
            chunks.append(_clean_classification_record_to_chunk(record, index))
    if not chunks:
        raise ValueError(f"No RAG chunks loaded from JSONL source: {jsonl_path}")

    texts = [chunk["text"] for chunk in chunks]
    logging.info("RAG build: encoding %d structured classification chunks", len(chunks))
    embeddings = embedding_model.encode(texts, batch_size=batch_size)
    np.savez_compressed(self.embedding_path, embeddings=embeddings)
    with self.chunk_path.open("w", encoding="utf-8", newline="\n") as f:
        for chunk in progress_iter(chunks, desc="RAG write JSONL chunks", total=len(chunks)):
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    self.meta_path.write_text(
        json.dumps(
            {
                "source_type": "classification_jsonl",
                "jsonl_path": jsonl_path.name,
            "catalog_sha256": sha256(jsonl_path.read_bytes()).hexdigest(),
                "chunk_count": len(chunks),
                "embedding_shape": list(embeddings.shape),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logging.info("Built structured RAG index at %s with %d chunks", self.index_dir, len(chunks))
    self.embeddings = embeddings
    self.chunks = chunks


def _clean_classification_record_to_chunk(record: dict[str, Any], index: int) -> dict[str, Any]:
    source_pages = record.get("source_pages") or record.get("page_refs") or []
    if isinstance(source_pages, list):
        page = source_pages[0] if source_pages else None
    else:
        page = source_pages
        source_pages = [source_pages]
    chunk_id = record.get("id") or f"classification_rag_{index:04d}"
    path = record.get("path") or "-".join(
        str(value)
        for value in [
            record.get("business_line"),
            record.get("business_management"),
            record.get("data_primary_category"),
            record.get("data_secondary_category"),
        ]
        if value
    )
    level = record.get("level")
    level_name = record.get("level_name")
    text = record.get("retrieval_text") or (
        f"{path}. {record.get('description', '')}. "
        f"Minimum reference level: {level} ({level_name})."
    )
    return {
        "chunk_id": chunk_id,
        "text": text,
        "page": page,
        "source_pages": source_pages,
        "source": record.get("source", ""),
        "score": None,
        "classification_path": path,
        "business_line": record.get("business_line", ""),
        "business_management": record.get("business_management", ""),
        "data_primary_category": record.get("data_primary_category", ""),
        "data_secondary_category": record.get("data_secondary_category", ""),
        "description": record.get("description", ""),
        "level": level,
        "level_name": level_name,
        "institution_type": record.get("institution_type", ""),
        "granularity": record.get("granularity", ""),
        "raw_record": record,
    }


def _clean_retrieve(
    self: RAGVectorStore,
    query: str,
    embedding_model: QwenEmbeddingModel,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    if self.embeddings is None or not self.chunks:
        self.load()
    assert self.embeddings is not None
    logging.info("RAG retrieve: encoding query")
    query_vec = embedding_model.encode([query], batch_size=1)[0]
    logging.info("RAG retrieve: scoring %d chunks", len(self.chunks))
    vector_scores = self.embeddings @ query_vec
    lexical_scores = np.array([lexical_match_score(query, chunk) for chunk in self.chunks], dtype=np.float32)
    if np.max(lexical_scores) > 0:
        lexical_scores = lexical_scores / np.max(lexical_scores)
    scores = vector_scores + 0.25 * lexical_scores
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in progress_iter(top_indices, desc="RAG collect top chunks", total=len(top_indices)):
        chunk = dict(self.chunks[int(idx)])
        chunk["score"] = round(float(scores[int(idx)]), 6)
        chunk["vector_score"] = round(float(vector_scores[int(idx)]), 6)
        chunk["lexical_score"] = round(float(lexical_scores[int(idx)]), 6)
        results.append(chunk)
    logging.info("RAG retrieve: collected %d top chunks", len(results))
    return results


def lexical_match_score(query: str, chunk: dict[str, Any]) -> float:
    query_tokens = tokenize_for_retrieval(query)
    if not query_tokens:
        return 0.0
    text = record_chunk_to_search_text(chunk)
    text_tokens = tokenize_for_retrieval(text)
    if not text_tokens:
        return 0.0
    query_counter = Counter(query_tokens)
    text_counter = Counter(text_tokens)
    score = 0.0
    norm = math.sqrt(max(len(text_tokens), 1))
    for token, query_count in query_counter.items():
        text_count = text_counter.get(token, 0)
        if text_count:
            score += (1.0 + math.log1p(text_count)) * (1.0 + math.log1p(query_count))
    return score / norm + phrase_match_bonus(query, chunk)


def record_chunk_to_search_text(chunk: dict[str, Any]) -> str:
    raw_record = chunk.get("raw_record") if isinstance(chunk.get("raw_record"), dict) else {}
    values = [
        chunk.get("classification_path", ""),
        chunk.get("business_line", ""),
        chunk.get("business_management", ""),
        chunk.get("data_primary_category", ""),
        chunk.get("data_secondary_category", ""),
        chunk.get("description", ""),
        chunk.get("text", ""),
        raw_record.get("retrieval_text", ""),
        " ".join(str(tag) for tag in raw_record.get("tags", []) if tag),
    ]
    return " ".join(str(value) for value in values if value)


def tokenize_for_retrieval(text: str) -> list[str]:
    text = text.lower()
    english_tokens = re.findall(r"[a-z0-9]+", text)
    chinese_tokens = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    chinese_ngrams = []
    for token in chinese_tokens:
        chinese_ngrams.append(token)
        chinese_ngrams.extend(token[i : i + 2] for i in range(max(0, len(token) - 1)))
        chinese_ngrams.extend(token[i : i + 3] for i in range(max(0, len(token) - 2)))
    return english_tokens + chinese_ngrams


def phrase_match_bonus(query: str, chunk: dict[str, Any]) -> float:
    text = record_chunk_to_search_text(chunk).lower()
    query = query.lower()
    bonus = 0.0
    for field in ["classification_path", "description", "text"]:
        value = str(chunk.get(field, ""))
        if value and value.lower() in query:
            bonus += 2.0
    for phrase in [
        "execution amount",
        "cash account",
        "securities account",
        "position",
        "client",
        "investor",
        "risk",
        "credit limit",
        "contract",
        "option",
        "future",
        "bond",
        "repo",
        "margin financing",
    ]:
        if phrase in query and phrase in text:
            bonus += 1.5
    return bonus


RAGVectorStore.build_from_jsonl = _clean_build_from_jsonl
RAGVectorStore._classification_record_to_chunk = staticmethod(_clean_classification_record_to_chunk)
RAGVectorStore.retrieve = _clean_retrieve
