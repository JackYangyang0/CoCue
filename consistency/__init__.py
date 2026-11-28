from importlib import import_module
from typing import Any

from consistency.base import ConsistencyModule, ConsistencyResult, LabelingInput


_LAZY_IMPORTS = {
    "CounterfactualConsistency": ("consistency.counterfactual_consistency", "CounterfactualConsistency"),
    "RAGEvidenceConsistency": ("consistency.evidence_consistency", "RAGEvidenceConsistency"),
    "HistoryConsistency": ("consistency.history_consistency", "HistoryConsistency"),
    "HistoryLabelStore": ("consistency.history_consistency", "HistoryLabelStore"),
    "SecuritiesMultiViewConsistency": ("consistency.multiview_consistency", "SecuritiesMultiViewConsistency"),
    "MultiCueConsistencyPipeline": ("consistency.pipeline", "MultiCueConsistencyPipeline"),
    "RuleConsistency": ("consistency.rule_consistency", "RuleConsistency"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attribute_name = target
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value

__all__ = [
    "ConsistencyModule",
    "ConsistencyResult",
    "CounterfactualConsistency",
    "HistoryConsistency",
    "HistoryLabelStore",
    "LabelingInput",
    "MultiCueConsistencyPipeline",
    "RAGEvidenceConsistency",
    "RuleConsistency",
    "SecuritiesMultiViewConsistency",
]
