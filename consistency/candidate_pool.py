"""Candidate generation when ECS is completely absent (no index or embedding)."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

from baseline.rule_based.runner import RuleBasedBaselineRunner
from consistency.base import LabelingInput
from consistency.evidence_consistency import build_label_candidates, fuse_rag_and_rule_candidates
from consistency.retrieval_audit import candidate_snapshots, start_retrieval_audit, finish_retrieval_audit
from rag.vector_store import RAGVectorStore


class CatalogCandidateProvider:
    def __init__(self, catalog: str | Path, rule_enabled: bool = True,
                 rule_top_k: int = 3, rule_min_score: float = 4.0, pool_size: int = 8):
        self.rule_top_k = rule_top_k
        self.rule_min_score = rule_min_score
        self.pool_size = pool_size
        self.chunks: list[dict[str, Any]] = []
        with Path(catalog).open(encoding="utf-8") as reader:
            for index, line in enumerate(reader, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("granularity") == "leaf":
                    self.chunks.append(RAGVectorStore._classification_record_to_chunk(row, index))
        if not self.chunks:
            raise ValueError("Candidate catalog has no leaf labels")
        self.rule_runner = RuleBasedBaselineRunner(classification_jsonl_path=catalog, top_k=max(12, rule_top_k * 3)) if rule_enabled else None

    def retrieve_label_candidates(self, labeling_input: LabelingInput) -> list[dict[str, Any]]:
        trace = start_retrieval_audit(labeling_input, self.chunks, {
            "ecs_top_k": 0, "rcs_raw_top_k": max(12, self.rule_top_k * 3),
            "rcs_top_k": self.rule_top_k, "rule_min_score": self.rule_min_score,
            "pool_size": self.pool_size,
        }, {"ECS": False, "RCS": self.rule_runner is not None})
        ranked = []
        if self.rule_runner is not None:
            started = perf_counter()
            result = self.rule_runner.run(labeling_input.data_description, labeling_input.metadata)
            trace["stage_seconds"]["RCS"] = perf_counter() - started
            trace["rcs_candidates"] = candidate_snapshots(result.get("topk_summary", []), self.chunks)
            trace["rcs_completed"] = True
            ranked = [row for row in result.get("topk_summary", [])[:self.rule_top_k]
                      if float(row.get("score") or 0) >= self.rule_min_score]
            if ranked:
                fused = fuse_rag_and_rule_candidates([], self.chunks, ranked, self.pool_size)
                union = fuse_rag_and_rule_candidates([], self.chunks, ranked, len(ranked))
                finish_retrieval_audit(trace, ranked, union, fused, self.chunks)
                return build_label_candidates(fused)
        # Strict end-to-end ablation: an absent recall channel must not be
        # replaced by a full-catalog oracle. No hits means no candidates.
        finish_retrieval_audit(trace, ranked, [], [], self.chunks, fallback="no_candidates")
        return []
