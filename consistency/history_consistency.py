from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from consistency.base import ConsistencyModule, ConsistencyResult, LabelingInput
from consistency.batch_scoring import valid_score
from consistency.classification_paths import UNFINISHED_LABELS, canonical_path, security_level


class HistoryLabelStore:
    """Store and retrieve historical labeling records.

    Similarity models are only used to retrieve historical records. The HCS
    decision still comes from comparing the current label with labels stored in
    retrieved historical labeling content.
    """

    def __init__(
        self,
        history_path: str | Path | None = None,
        records: list[dict[str, Any]] | None = None,
        retriever: "HistoryRetriever | None" = None,
    ):
        self.history_path = Path(history_path) if history_path else None
        self.records = records or []
        self.retriever = retriever or TFIDFHistoryRetriever()

    def load(self) -> None:
        if not self.history_path or not self.history_path.exists():
            logging.info("HCS: history file is not configured or does not exist: %s", self.history_path)
            return
        logging.info("HCS: loading history records from %s", self.history_path)
        if self.history_path.suffix.lower() == ".jsonl":
            self.records = []
            with self.history_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.records.append(json.loads(line))
            logging.info("HCS: loaded %d history records", len(self.records))
            return
        if self.history_path.suffix.lower() == ".csv":
            with self.history_path.open("r", encoding="utf-8-sig", newline="") as f:
                self.records = list(csv.DictReader(f))
            logging.info("HCS: loaded %d history records", len(self.records))
            return
        raise ValueError(f"Unsupported history file format: {self.history_path}")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        exclude_table: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.records:
            self.load()
        normalized_excluded_table = str(exclude_table or "").strip().lower()
        eligible_records = self.records
        if normalized_excluded_table:
            eligible_records = [
                record
                for record in self.records
                if str(record.get("table_name") or "").strip().lower()
                != normalized_excluded_table
            ]
        logging.info(
            "HCS: retrieving top_k=%d from %d eligible history records using %s",
            top_k,
            len(eligible_records),
            self.retriever.name,
        )
        return self.retriever.retrieve(
            query=query,
            records=eligible_records,
            top_k=top_k,
        )


class HistoryRetriever:
    name = "base"

    def retrieve(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        raise NotImplementedError


class TFIDFHistoryRetriever(HistoryRetriever):
    """Retrieve similar historical records with TF-IDF cosine similarity."""

    name = "tfidf"

    def retrieve(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if not records:
            return []
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
        except ImportError as exc:
            raise RuntimeError("Missing dependency: pip install scikit-learn") from exc

        corpus = [build_history_text(record) for record in records]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        matrix = vectorizer.fit_transform(corpus + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        ranked_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            item = dict(records[int(idx)])
            item["retrieval_score"] = round(float(scores[int(idx)]), 6)
            item["retrieval_method"] = self.name
            results.append(item)
        return results


class BERTHistoryRetriever(HistoryRetriever):
    """Retrieve similar historical records with Sentence-BERT embeddings."""

    name = "bert"

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self._model = None

    def retrieve(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if not records:
            return []
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Missing dependency: pip install numpy") from exc

        model = self._load_model()
        corpus = [build_history_text(record) for record in records]
        embeddings = model.encode(corpus + [query], normalize_embeddings=True)
        query_vec = embeddings[-1]
        corpus_vecs = embeddings[:-1]
        scores = np.asarray(corpus_vecs @ query_vec).ravel()
        ranked_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            item = dict(records[int(idx)])
            item["retrieval_score"] = round(float(scores[int(idx)]), 6)
            item["retrieval_method"] = self.name
            results.append(item)
        return results

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Missing dependency: pip install sentence-transformers") from exc
            logging.info("HCS: loading BERT history retriever model=%s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model


def build_history_retriever(method: str = "tfidf", bert_model_name: str | None = None) -> HistoryRetriever:
    normalized = (method or "tfidf").lower()
    if normalized in ("tfidf", "tf-idf"):
        return TFIDFHistoryRetriever()
    if normalized in ("bert", "sbert", "sentence-bert", "sentence_transformer"):
        return BERTHistoryRetriever(model_name=bert_model_name or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    raise ValueError(f"Unsupported history similarity method: {method}")


class HistoryConsistency(ConsistencyModule):
    """HCS: retrieve historical labeling content and compare stored labels."""

    name = "HCS"

    def __init__(
        self,
        history_store: HistoryLabelStore,
        top_k: int = 5,
        min_retrieval_score: float = 0.05,
        exclude_current_table: bool = True,
        min_history_count: int | None = None,
        min_label_consensus: float | None = None,
    ):
        # Accept legacy callers without reinstating obsolete evidence gates.
        if min_history_count is not None or min_label_consensus is not None:
            logging.warning("HCS: min_history_count/min_label_consensus are deprecated and ignored")
        self.history_store = history_store
        self.top_k = top_k
        self.min_retrieval_score = min_retrieval_score
        self.exclude_current_table = exclude_current_table

    def compute(self, labeling_input: LabelingInput, context: dict[str, Any]) -> ConsistencyResult:
        logging.info("HCS: checking historical label consistency")
        candidate_label = context.get("candidate_label", {})
        current_signature = label_signature(candidate_label)
        current_table = str(labeling_input.metadata.get("table_name") or "").strip().lower()
        excluded_table = current_table if self.exclude_current_table else None
        if not self.history_store.records:
            self.history_store.load()
        history_exists = bool(self.history_store.records) or (
            self.history_store.history_path is not None and self.history_store.history_path.exists()
        )
        if not history_exists:
            details = {
                "available": True, "evidence_available": False,
                "score_semantics": "consistency_one_is_neutral_penalty_only",
                "defaulted": True, "deviation": 0.0,
                "current_label_signature": current_signature,
                "current_table": current_table or None,
                "excluded_current_table": bool(excluded_table),
                "retrieved_history": [], "retrieved_count": 0,
                "reason": "No history file is available. HCS defaults to 1 and applies no penalty.",
            }
            context["history_result"] = details
            return ConsistencyResult(name=self.name, score=1.0, details=details)
        if not current_signature:
            details = {
                "available": False,
                "evidence_available": False,
                "score_semantics": "consistency_one_is_neutral_penalty_only",
                "defaulted": False,
                "deviation": None,
                "current_label_signature": current_signature,
                "retrieved_history": [],
                "reason": "HCS is unavailable because the candidate lacks a comparable path or level.",
            }
            context["history_result"] = details
            return ConsistencyResult(name=self.name, score=None, details=details)
        retrieved = [
            item
            for item in self.history_store.retrieve(
                labeling_input.data_description,
                top_k=self.top_k,
                exclude_table=excluded_table,
            )
            if valid_score(item.get("retrieval_score"))
            and item["retrieval_score"] > 0
            and item["retrieval_score"] >= self.min_retrieval_score
            and history_label_signatures(item)
        ]
        if not retrieved:
            details = {
                "available": False,
                "evidence_available": False,
                "score_semantics": "consistency_one_is_neutral_penalty_only",
                "defaulted": False,
                "deviation": None,
                "current_label_signature": current_signature,
                "current_table": current_table or None,
                "excluded_current_table": bool(excluded_table),
                "retrieved_history": [],
                "retrieved_count": len(retrieved),
                "reason": "The history file has no eligible neighbors. HCS is unavailable.",
            }
            context["history_result"] = details
            logging.info("HCS: history exists but no valid neighbors; score unavailable")
            return ConsistencyResult(name=self.name, score=None, details=details)

        total_weight = 0.0
        support_weight = 0.0
        comparisons = []
        for item in retrieved:
            history_signatures = history_label_signatures(item)
            weight = max(float(item.get("retrieval_score", 0.0)), 0.0)
            is_consistent = any(
                labels_compatible(current_signature, history_signature)
                for history_signature in history_signatures
            )
            total_weight += weight
            if is_consistent:
                support_weight += weight
            comparisons.append(
                {
                    "history_label_signatures": history_signatures,
                    "retrieval_score": item.get("retrieval_score"),
                    "retrieval_method": item.get("retrieval_method"),
                    "consistent": is_consistent,
                    "history_record": item,
                }
            )
        score = support_weight / total_weight
        details = {
            "available": True,
            "evidence_available": True,
            "defaulted": False,
            "score_semantics": "consistency_one_is_neutral_penalty_only",
            "deviation": round(1.0 - score, 6),
            "current_label_signature": current_signature,
            "current_table": current_table or None,
            "excluded_current_table": bool(excluded_table),
            "retrieved_count": len(retrieved),
            "label_support": history_label_support(retrieved),
            "retrieved_history": comparisons,
            "reason": "HCS is the fraction of eligible similarity weight supporting the candidate. A score of 1 applies no penalty. The deviation is 1 minus HCS.",
        }
        context["history_result"] = details
        logging.info(
            "HCS: retrieved=%d support_weight=%.4f total_weight=%.4f score=%.4f",
            len(retrieved),
            support_weight,
            total_weight,
            score,
        )
        return ConsistencyResult(name=self.name, score=round(score, 6), details=details)


def history_label_support(retrieved: list[dict[str, Any]]) -> dict[str, float]:
    """Return weighted cross-table consensus for each historical label."""

    total_weight = sum(max(float(item.get("retrieval_score", 0.0)), 0.0) for item in retrieved)
    if total_weight <= 0:
        return {}
    support: dict[str, float] = {}
    for item in retrieved:
        weight = max(float(item.get("retrieval_score", 0.0)), 0.0)
        for signature in set(history_label_signatures(item)):
            support[signature] = support.get(signature, 0.0) + weight
    return {
        signature: round(weight / total_weight, 6)
        for signature, weight in support.items()
    }


def build_history_text(record: dict[str, Any]) -> str:
    allowed_labels = record.get("allowed_labels")
    allowed_text = " ".join(
        str(item.get("label") or item.get("security_label") or "")
        for item in allowed_labels
        if isinstance(item, dict)
    ) if isinstance(allowed_labels, list) else ""
    parts = [
        record.get("table_name"),
        record.get("data_description"),
        record.get("field_name"),
        record.get("field_description"),
        record.get("business_scenario"),
        record.get("sample_value"),
        record.get("data_source"),
        record.get("reason"),
        allowed_text,
    ]
    return " ".join(str(part) for part in parts if part)


def label_signature(label_like: dict[str, Any]) -> str:
    if not isinstance(label_like, dict):
        return ""
    classification = label_like.get("classification", label_like)
    grading = label_like.get("grading", label_like)
    path = (
        label_like.get("label")
        or label_like.get("security_label")
        or label_like.get("data_category")
    )
    if not path and isinstance(classification, dict):
        path = classification.get("classification_path")
    if not path and isinstance(classification, dict):
        path = "-".join(
            str(classification.get(key) or "").strip()
            for key in (
                "business_level_1",
                "business_level_2",
                "data_level_1",
                "data_level_2",
                "data_level_3",
            )
            if classification.get(key)
        )
    level = grading.get("level") if isinstance(grading, dict) else None
    if level in (None, ""):
        level = label_like.get("security_level", label_like.get("level"))
    normalized_path = canonical_path(path)
    normalized_level = security_level(level)
    if normalized_path in UNFINISHED_LABELS or normalized_level not in (1, 2, 3, 4):
        return ""
    return f"{normalized_path}|{normalized_level}"


def history_label_signatures(history_record: dict[str, Any]) -> list[str]:
    allowed_labels = history_record.get("allowed_labels")
    if isinstance(allowed_labels, list):
        signatures = [
            label_signature(item) for item in allowed_labels if isinstance(item, dict)
        ]
        signatures = [signature for signature in signatures if signature]
        if signatures:
            return signatures
    signature = label_signature(history_record)
    return [signature] if signature else []


def labels_compatible(current_signature: str, history_signature: str) -> bool:
    if not current_signature or not history_signature:
        return False
    return current_signature == history_signature
