from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BaselineResult:
    baseline: str
    input: dict[str, Any]
    prediction: dict[str, Any]
    evidence: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    raw_output: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "input": self.input,
            "prediction": self.prediction,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "raw_output": self.raw_output,
            "metadata": self.metadata,
        }


class BaselineRunner(ABC):
    name: str

    @abstractmethod
    def run(self, data_description: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one baseline on one data description."""
