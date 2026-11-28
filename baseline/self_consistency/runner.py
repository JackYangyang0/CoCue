from __future__ import annotations

from pathlib import Path
from typing import Any

from baseline.base import BaselineResult, BaselineRunner
from baseline.common import majority_vote
from baseline.llm_direct import LLMDirectBaselineRunner
from llm.qwen_client import QwenOpenAIClient


class SelfConsistencyBaselineRunner(BaselineRunner):
    """Sample catalog-constrained classifications and vote on label and level."""

    name = "self_consistency"

    def __init__(
        self,
        qwen_config: dict[str, Any],
        n: int = 5,
        temperature: float = 0.7,
        classification_jsonl_path: str | Path | None = None,
        top_k: int = 5,
    ) -> None:
        if n < 1:
            raise ValueError("self_consistency.n must be at least 1")
        self.n = n
        config = {**qwen_config, "temperature": temperature}
        config["max_tokens"] = int(config.get("direct_max_tokens", 1024))
        self.runner = LLMDirectBaselineRunner(
            llm_client=QwenOpenAIClient(config),
            classification_jsonl_path=classification_jsonl_path,
            top_k=top_k,
        )
        self.recovery_version = (
            f"self-consistency-catalog-v1:{self.runner.recovery_version}"
            f":n={n}:temperature={temperature}:top_k={top_k}"
        )

    def run(self, data_description: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        samples = [self.runner.run(data_description, metadata) for _ in range(self.n)]
        prediction, confidence, vote_detail = majority_vote(
            [sample["prediction"] for sample in samples]
        )
        return BaselineResult(
            baseline=self.name,
            input={"data_description": data_description},
            prediction=prediction,
            confidence=confidence,
            raw_output={"n": self.n, "samples": samples, "vote_detail": vote_detail},
            metadata=metadata or {},
        ).to_dict()
