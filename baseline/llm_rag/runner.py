from __future__ import annotations

from typing import Any

from baseline.base import BaselineResult, BaselineRunner
from baseline.common import extract_prediction
from consistency.base import LabelingInput
from consistency.evidence_consistency import RAGEvidenceConsistency


class LLMRAGBaselineRunner(BaselineRunner):
    name = "llm_rag"

    def __init__(self, ecs_module: RAGEvidenceConsistency):
        self.ecs_module = ecs_module

    def run(self, data_description: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        context: dict[str, Any] = {}
        result = self.ecs_module.compute(LabelingInput(data_description=data_description, metadata=metadata or {}), context)
        labeling_result = result.details.get("labeling_result", {})
        rag_context = result.details.get("rag_context", [])
        return BaselineResult(
            baseline=self.name,
            input={"data_description": data_description},
            prediction=extract_prediction(labeling_result),
            evidence=rag_context,
            confidence=result.score,
            raw_output=labeling_result,
            metadata={
                **(metadata or {}),
                "score_detail": result.details.get("score_detail", {}),
            },
        ).to_dict()
