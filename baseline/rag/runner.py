from __future__ import annotations

from typing import Any

from baseline.base import BaselineResult, BaselineRunner
from baseline.common import clamp_score
from consistency.base import LabelingInput
from consistency.record_retrieval import build_retrieval_query
from rag.embedding_model import QwenEmbeddingModel
from rag.vector_store import RAGVectorStore


LEVEL_NAMES = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}


class RAGBaselineRunner(BaselineRunner):
    """Pure retrieval baseline: rank standard labels without a generative LLM."""

    name = "rag"

    def __init__(
        self,
        vector_store: RAGVectorStore,
        embedding_model: QwenEmbeddingModel,
        top_k: int = 5,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.top_k = max(1, int(top_k))

    def run(
        self,
        data_description: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        labeling_input = LabelingInput(
            data_description=data_description,
            metadata=metadata or {},
        )
        retrieval_query = build_retrieval_query(labeling_input)
        retrieved = self.vector_store.retrieve(
            retrieval_query,
            self.embedding_model,
            top_k=max(self.top_k * 3, self.top_k),
        )
        candidates = normalize_retrieved_candidates(retrieved, self.top_k)
        prediction = build_prediction(candidates)
        top_score = candidates[0]["retrieval_score"] if candidates else 0.0

        result = BaselineResult(
            baseline=self.name,
            input={"data_description": data_description},
            prediction=prediction,
            evidence=[
                {
                    "chunk_id": item.get("chunk_id"),
                    "classification_path": item.get("classification_path"),
                    "security_level": item.get("security_level"),
                    "retrieval_score": item.get("retrieval_score"),
                    "source_pages": item.get("source_pages", []),
                }
                for item in candidates
            ],
            confidence=clamp_score(top_score),
            raw_output={
                "retrieval_query": retrieval_query,
                "top_k": candidates,
                "uses_llm": False,
                "uses_embedding": True,
            },
            metadata=metadata or {},
        ).to_dict()
        result["topk_summary"] = [candidate_to_summary(item) for item in candidates]
        result["abstained"] = not bool(candidates)
        return result


def normalize_retrieved_candidates(
    retrieved: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    candidates = []
    seen_paths: set[str] = set()
    for item in retrieved:
        path = str(item.get("classification_path") or "").strip()
        level = safe_level(item.get("level"))
        if not path or path in seen_paths or level is None:
            continue
        seen_paths.add(path)
        candidates.append(
            {
                "rank": len(candidates) + 1,
                "classification_path": path,
                "security_level": level,
                "level_name": str(item.get("level_name") or LEVEL_NAMES[level]),
                "retrieval_score": round(float(item.get("score") or 0.0), 6),
                "chunk_id": item.get("chunk_id"),
                "source_pages": item.get("source_pages") or [],
            }
        )
        if len(candidates) >= top_k:
            break
    return candidates


def build_prediction(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        return {
            "classification": {"classification_path": "unknown"},
            "grading": {"level": "unknown", "level_name": "unknown", "importance": "unknown"},
            "top_k": [],
        }
    selected = candidates[0]
    path = str(selected["classification_path"])
    parts = path.split("-")
    parts += [""] * max(0, 5 - len(parts))
    return {
        "classification": {
            "classification_path": path,
            "business_level_1": parts[0],
            "business_level_2": parts[1],
            "data_level_1": parts[2],
            "data_level_2": parts[3],
            "data_level_3": "-".join(parts[4:]).strip("-"),
            "data_form": "Masked row",
        },
        "grading": {
            "level": selected["security_level"],
            "level_name": selected["level_name"],
            "importance": selected["level_name"],
        },
        "top_k": candidates,
    }


def candidate_to_summary(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "mcc_rank": candidate["rank"],
        "label": candidate["classification_path"],
        "level": candidate["security_level"],
        "level_name": candidate["level_name"],
        "rag_score": candidate["retrieval_score"],
    }


def safe_level(value: Any) -> int | None:
    try:
        level = int(value)
    except (TypeError, ValueError):
        return None
    return level if level in LEVEL_NAMES else None
