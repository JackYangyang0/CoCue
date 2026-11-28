from __future__ import annotations

import logging
import math
from copy import deepcopy
from typing import Any

from consistency.base import ConsistencyModule, ConsistencyResult, LabelingInput, compact_candidate_for_scoring
from consistency.batch_scoring import valid_score


DEFAULT_WEIGHTS = {
    "ECS": 0.17,
    "MVCS": 0.28,
    "RCS": 0.30,
    "HCS": 0.10,
    "CCS": 0.15,
}
DEFAULT_OUTPUT_TOP_K = 5
CONSISTENCY_MODULE_NAMES = frozenset(DEFAULT_WEIGHTS)
PENALTY_MODULE_NAMES = frozenset({"MVCS", "CCS"})
DEFAULT_HCS_TIE_MARGIN = 0.03
DEFAULT_HCS_MAX_ADJUSTMENT = 0.02
AUTO_ACCEPT_THRESHOLD = 0.80
SECOND_CHECK_THRESHOLD = 0.60


class MultiCueConsistencyPipeline:
    """Run consistency modules in order and compute the final GCS."""

    def __init__(
        self,
        modules: list[ConsistencyModule],
        weights: dict[str, float] | None = None,
        output_top_k: int = DEFAULT_OUTPUT_TOP_K,
        disabled_modules: set[str] | None = None,
        hcs_tie_margin: float = DEFAULT_HCS_TIE_MARGIN,
        hcs_max_adjustment: float = DEFAULT_HCS_MAX_ADJUSTMENT,
        candidate_provider: Any | None = None,
        secondary_reviewer: Any | None = None,
    ):
        if output_top_k <= 0:
            raise ValueError("output_top_k must be greater than 0")
        if not 0.0 <= hcs_tie_margin <= 1.0:
            raise ValueError("hcs_tie_margin must be between 0 and 1")
        if not 0.0 <= hcs_max_adjustment <= 1.0:
            raise ValueError("hcs_max_adjustment must be between 0 and 1")
        self.modules = modules
        self.candidate_provider = candidate_provider
        self.secondary_reviewer = secondary_reviewer
        self.weights = weights or DEFAULT_WEIGHTS
        self.output_top_k = output_top_k
        self.disabled_modules = {str(name).upper() for name in (disabled_modules or set())}
        self.hcs_tie_margin = hcs_tie_margin
        self.hcs_max_adjustment = hcs_max_adjustment
        unknown_modules = self.disabled_modules - CONSISTENCY_MODULE_NAMES
        if unknown_modules:
            raise ValueError(f"Unknown consistency modules: {sorted(unknown_modules)}")

    def run(self, data_description: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        logging.info("Start multi-cue labeling pipeline")
        labeling_input = LabelingInput(data_description=data_description, metadata=metadata or {})
        try:
            topk_result = self._run_topk_if_available(labeling_input)
            result = topk_result if topk_result else self._run_single_pass(labeling_input)
            result = self._apply_secondary_review(labeling_input, result)
        except Exception as exc:
            # Preserve recall evidence even when a later scorer fails. The trace
            # belongs to this request, not to a shared module instance.
            exc.candidate_generation_audit = deepcopy(labeling_input.candidate_generation_audit)
            raise
        result["candidate_generation_audit"] = deepcopy(labeling_input.candidate_generation_audit)
        return result

    def _apply_secondary_review(self, labeling_input: LabelingInput, result: dict[str, Any]) -> dict[str, Any]:
        initial_decision = result.get("final_decision", {})
        if initial_decision.get("action") != "second_check":
            return result
        candidates = []
        for item in result.get("topk_labelings", []):
            compact = compact_candidate_for_scoring(item.get("candidate_label") or {})
            summary = item.get("candidate_summary", {})
            compact.update(label=summary.get("classification_path") or compact["label"],
                           security_level=summary.get("level") or compact.get("security_level"))
            candidates.append(compact)
        if not candidates:
            candidates = [compact_candidate_for_scoring(result.get("candidate_label") or result.get("initial_labeling") or {})]
        logging.info("Secondary review: GCS=%.6f, submitting %d candidates", result["GCS"]["score"], len(candidates))
        try:
            review = self.secondary_reviewer.review(labeling_input, candidates) if self.secondary_reviewer is not None else {
                "performed": False, "action": "manual_review", "reason": "The LLM reviewer is unavailable. Send for manual review.",
            }
        except Exception as exc:
            review = {"performed": True, "action": "manual_review", "reason": "The secondary check failed. Send for manual review.",
                      "error": f"{type(exc).__name__}: {exc}"}
        if not isinstance(review, dict) or review.get("action") not in {"accept", "manual_review"}:
            review = {"performed": True, "action": "manual_review", "reason": "The secondary check returned an invalid result. Send for manual review."}
        result["secondary_review"] = {**review, "initial_action": "second_check"}
        decision = {"action": review["action"], "reason": review.get("reason", "LLM secondary review result.")}
        result["final_decision"] = decision
        if result.get("topk_summary"):
            result["topk_summary"][0]["decision"] = decision["action"]
        if result.get("topk_labelings"):
            result["topk_labelings"][0]["final_decision"] = dict(decision)
        logging.info("Secondary review finished: action=%s", decision["action"])
        return result

    def _run_single_pass(self, labeling_input: LabelingInput) -> dict[str, Any]:
        context: dict[str, Any] = {}
        module_results = [ablated_module_result(name) for name in sorted(self.disabled_modules)]
        for module in self.modules:
            if module.name in self.disabled_modules:
                logging.info("Skip ablated consistency module: %s", module.name)
                continue
            logging.info("Start consistency module: %s", module.name)
            result = module.compute(labeling_input, context)
            logging.info("Finished consistency module: %s score=%.4f", result.name, result.score)
            score = None if module.name in self.disabled_modules else available_score(result)
            details = dict(result.details)
            if module.name in self.disabled_modules:
                details["ablated"] = True
                details["available"] = False
            module_results.append(
                {
                    "name": result.name,
                    "score": score,
                    "details": details,
                }
            )
            context[f"{result.name}_score"] = score

        gcs = compute_gcs({item["name"]: item["score"] for item in module_results}, self.weights, self.disabled_modules)
        final_decision = decide_by_gcs(gcs)
        logging.info("Finished pipeline: GCS=%.4f action=%s", gcs, final_decision["action"])
        output = {
            "input": {
                "data_description": labeling_input.data_description,
                "metadata": labeling_input.metadata,
            },
            "initial_labeling": context.get("initial_labeling"),
            "candidate_label": context.get("candidate_label"),
            "consistency_results": module_results,
            "GCS": {
                "score": gcs,
                "weights": self.weights,
                "formula_version": "catalog_batch_v2",
                "contributions": gcs_contributions(
                    {item["name"]: item["score"] for item in module_results}, self.weights, self.disabled_modules
                ),
                "module_directions": module_directions(self.weights, self.disabled_modules),
                "effective_weights": compute_effective_weights(
                    {item["name"]: item["score"] for item in module_results},
                    self.weights,
                    self.disabled_modules,
                ),
                "ablated_modules": sorted(self.disabled_modules),
            },
            "final_decision": final_decision,
        }
        # Single-candidate and Top-k flows use the same penalty-only HCS policy.
        scoring_state = {
            "candidate_summary": {"module_scores": {item["name"]: item["score"] for item in module_results}},
            "GCS": output["GCS"],
        }
        apply_guarded_hcs_scoring([scoring_state], self.hcs_tie_margin, self.hcs_max_adjustment)
        output["final_decision"] = scoring_state["final_decision"]
        return output

    def _run_topk_if_available(self, labeling_input: LabelingInput) -> dict[str, Any] | None:
        ecs_module = find_module_by_name(self.modules, "ECS")
        if "ECS" in self.disabled_modules:
            ecs_module = None
        provider = self.candidate_provider or ecs_module
        if provider is None or not hasattr(provider, "retrieve_label_candidates"):
            if "ECS" in self.disabled_modules:
                raise ValueError("ECS ablation requires a rule/catalog candidate provider")
            return None
        # Also protect direct pipeline callers, not just the configured factory.
        if "RCS" in self.disabled_modules and provider is ecs_module and hasattr(provider, "rule_runner"):
            candidates = provider.retrieve_label_candidates(labeling_input, include_rules=False)
        else:
            candidates = provider.retrieve_label_candidates(labeling_input)
        if not candidates:
            if self.disabled_modules & {"ECS", "RCS"}:
                raise ValueError("Active candidate provider returned no candidates; disabled recall must not be restored")
            logging.warning("Pipeline: ECS returned no Top-k candidates; fallback to single-pass flow")
            return None

        logging.info("Pipeline: scoring %d fused RAG + rule candidates", len(candidates))
        states = [
            initialize_candidate_state(
                candidate,
                ecs_enabled="ECS" not in self.disabled_modules,
            )
            for candidate in candidates
        ]
        for state in states:
            for name in sorted(self.disabled_modules - {"ECS"}):
                state["module_results"].append(ablated_module_result(name))
        for module in self.modules:
            if module.name == "ECS":
                continue
            if module.name in self.disabled_modules:
                logging.info("Skip ablated consistency module: %s", module.name)
                continue
            batch_compute = getattr(module, "compute_batch", None)
            if callable(batch_compute):
                logging.info(
                    "Start batched consistency module: %s for %d candidates",
                    module.name,
                    len(states),
                )
                results = batch_compute(
                    labeling_input,
                    [state["context"] for state in states],
                )
                if len(results) != len(states):
                    raise ValueError(
                        f"{module.name}.compute_batch returned {len(results)} results "
                        f"for {len(states)} candidates"
                    )
            else:
                results = [
                    module.compute(labeling_input, state["context"])
                    for state in states
                ]
            for state, result in zip(states, results):
                score = available_score(result)
                state["module_results"].append(
                    {"name": result.name, "score": score, "details": result.details}
                )
                state["context"][f"{result.name}_score"] = score

        scored_candidates = [
            finalize_candidate_state(
                labeling_input,
                state,
                self.weights,
                self.disabled_modules,
            )
            for state in states
        ]
        apply_guarded_hcs_scoring(
            scored_candidates,
            tie_margin=self.hcs_tie_margin,
            max_adjustment=self.hcs_max_adjustment,
        )
        scored_candidates, ranking_policy = rank_candidates_by_gcs(scored_candidates)
        topk_candidates = scored_candidates[: self.output_top_k]
        best = deepcopy(topk_candidates[0])
        best["topk_labelings"] = topk_candidates
        best["ranking_policy"] = ranking_policy
        best["candidate_pool_size"] = len(scored_candidates)
        # Freeze every scored candidate before Top-k truncation. No raw row
        # values or repeated prompts are needed for offline ranking analysis.
        best["full_candidate_pool"] = [candidate_audit_snapshot(item) for item in scored_candidates]
        best["candidate_pool_audit"] = {
            "schema_version": 1, "complete": True,
            "pool_size": len(scored_candidates),
            "weights": dict(self.weights),
            "disabled_modules": sorted(self.disabled_modules),
            "formula_version": best["GCS"]["formula_version"],
            "missing_score_policy": "per_candidate_available_weight_normalization",
            "ranking_policy": deepcopy(ranking_policy),
            "hcs_tie_margin": self.hcs_tie_margin,
            "hcs_max_adjustment": self.hcs_max_adjustment,
        }
        best["ablation_mode"] = "full_module_removal_neutral_one"
        best["topk_summary"] = [
            {
                "mcc_rank": item["candidate_summary"].get("mcc_rank"),
                "gcs_rank": item["candidate_summary"].get("gcs_rank"),
                "candidate_pool_rank": item["candidate_summary"].get("candidate_pool_rank"),
                "candidate_sources": item["candidate_summary"].get("candidate_sources"),
                "rag_rank": item["candidate_summary"].get("rag_rank"),
                "rag_score": item["candidate_summary"].get("rag_score"),
                "rule_rank": item["candidate_summary"].get("rule_rank"),
                "rule_score": item["candidate_summary"].get("rule_score"),
                "gcs": item.get("GCS", {}).get("score"),
                "decision": item.get("final_decision", {}).get("action"),
                "label": item["candidate_summary"].get("classification_path"),
                "level": item["candidate_summary"].get("level"),
                "level_name": item["candidate_summary"].get("level_name"),
                "module_scores": item["candidate_summary"].get("module_scores"),
                "module_score_semantics": item["candidate_summary"].get("module_score_semantics"),
                "module_components": item["candidate_summary"].get("module_components"),
            }
            for item in topk_candidates
        ]
        logging.info(
            "Pipeline: best Top-k candidate rag_rank=%s mcc_rank=1 GCS=%.4f",
            best["candidate_summary"].get("rag_rank"),
            best.get("GCS", {}).get("score", 0.0),
        )
        return best


def candidate_audit_snapshot(item: dict[str, Any]) -> dict[str, Any]:
    """Compact complete-pool cache with actual (not reconstructed) GCS terms."""
    summary = item["candidate_summary"]
    gcs = item["GCS"]
    fields = (
        "mcc_rank", "gcs_rank", "candidate_pool_rank", "candidate_sources",
        "rag_rank", "rag_score", "rule_rank", "rule_score", "rule_score_normalized",
        "module_scores", "module_score_semantics", "module_components",
    )
    contributions = dict(gcs.get("contributions", {}))
    contributions["HCS"] = gcs.get("hcs_policy", {}).get("applied_adjustment", 0.0)
    return {
        **{key: deepcopy(summary.get(key)) for key in fields},
        "label": summary.get("classification_path"), "level": summary.get("level"),
        "level_name": summary.get("level_name"), "gcs": gcs["score"],
        "base_score_without_hcs": gcs.get("base_score_without_hcs"),
        "effective_weights": deepcopy(gcs.get("effective_weights", {})),
        "module_contributions": contributions,
        "hcs_policy": deepcopy(gcs.get("hcs_policy", {})),
        "module_availability": {
            result["name"]: {
                key: result.get("details", {}).get(key)
                for key in ("available", "evidence_available", "defaulted", "ablated", "reason", "retrieved_count")
            } for result in item.get("consistency_results", [])
        },
    }


def candidate_ranking_key(item: dict[str, Any]) -> tuple[float, float, float, int]:
    summary = item.get("candidate_summary", {})
    return (
        item.get("GCS", {}).get("score", 0.0),
        summary.get("rule_score_normalized") or 0.0,
        summary.get("rag_score") or 0.0,
        -int(summary.get("candidate_pool_rank") or 0),
    )


def rank_candidates_by_gcs(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank by final GCS; source evidence only breaks exact score ties."""
    ordered = sorted(candidates, key=candidate_ranking_key, reverse=True)
    for rank, item in enumerate(ordered, 1):
        item["candidate_summary"]["gcs_rank"] = rank
        item["candidate_summary"]["mcc_rank"] = rank
    return ordered, {
        "name": "gcs_descending",
        "weights_changed": False,
        "reason": "final_gcs_determines_all_ranks",
        "tie_breakers": ["rule_score_normalized", "rag_score", "candidate_pool_rank"],
    }


def module_scores(candidate: dict[str, Any]) -> dict[str, float | None]:
    scores = candidate.get("candidate_summary", {}).get("module_scores", {})
    return scores if isinstance(scores, dict) else {}


def apply_guarded_hcs_scoring(
    candidates: list[dict[str, Any]],
    tie_margin: float = DEFAULT_HCS_TIE_MARGIN,
    max_adjustment: float = DEFAULT_HCS_MAX_ADJUSTMENT,
) -> None:
    """Deduct reliable history deviation near a tie; HCS=1 is always neutral."""

    if not candidates:
        return
    base_scores: list[float] = []
    for candidate in candidates:
        scores = module_scores(candidate)
        weights = candidate.get("GCS", {}).get("weights", {})
        non_history_scores = {
            name: score for name, score in scores.items() if name != "HCS"
        }
        non_history_weights = {
            name: weight for name, weight in weights.items() if name != "HCS"
        }
        disabled = set(candidate.get("GCS", {}).get("ablated_modules", []))
        base_score = compute_gcs(non_history_scores, non_history_weights, disabled)
        candidate["GCS"]["raw_weighted_score"] = candidate["GCS"].get("score", 0.0)
        candidate["GCS"]["base_score_without_hcs"] = base_score
        candidate["GCS"]["effective_weights"] = compute_effective_weights(non_history_scores, non_history_weights, disabled)
        candidate["GCS"]["contributions"] = gcs_contributions(non_history_scores, non_history_weights, disabled)
        candidate["GCS"]["ablation_fill_values"] = {name: 1.0 for name in sorted(disabled)}
        candidate["GCS"]["formula_version"] = "full_ablation_v4_neutral_one_hcs_penalty_only"
        base_scores.append(base_score)

    best_base = max(base_scores, default=0.0)
    for candidate, base_score in zip(candidates, base_scores):
        hcs_score = module_scores(candidate).get("HCS")
        within_tie = best_base - base_score <= tie_margin
        adjustment = 0.0
        hcs_enabled = candidate.get("GCS", {}).get("weights", {}).get("HCS", 0.0) > 0 and "HCS" not in candidate.get("GCS", {}).get("ablated_modules", [])
        if valid_score(hcs_score) and hcs_enabled and within_tie and max_adjustment > 0:
            adjustment = -(1.0 - float(hcs_score)) * max_adjustment
        ranking_score = round(max(0.0, min(1.0, base_score + adjustment)), 6)
        candidate["GCS"]["score"] = ranking_score
        candidate["GCS"]["distance_to_auto_accept"] = round(max(0.0, AUTO_ACCEPT_THRESHOLD - ranking_score), 6)
        candidate["GCS"]["decision_thresholds"] = {
            "auto_accept": AUTO_ACCEPT_THRESHOLD,
            "second_check": SECOND_CHECK_THRESHOLD,
        }
        candidate["GCS"]["hcs_policy"] = {
            "mode": "bounded_near_tie_penalty_only",
            "neutral_score": 1.0,
            "deviation": round(1.0 - hcs_score, 6) if valid_score(hcs_score) else 0.0,
            "within_tie_margin": within_tie,
            "tie_margin": tie_margin,
            "max_adjustment": max_adjustment,
            "requested_adjustment": round(adjustment, 6),
            "applied_adjustment": round(ranking_score - base_score, 6),
        }
        candidate["final_decision"] = decide_by_gcs(ranking_score)


def initialize_candidate_state(
    candidate: dict[str, Any],
    ecs_enabled: bool = True,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "initial_labeling": deepcopy(candidate.get("initial_labeling", {})),
        "candidate_label": deepcopy(candidate.get("candidate_label", {})),
        "rag_context": deepcopy(candidate.get("rag_context", [])),
        "candidate_generation": {
            "candidate_sources": candidate.get("candidate_sources", []),
            "rule_rank": candidate.get("rule_rank"),
            "rule_score": candidate.get("rule_score"),
            "rule_score_normalized": candidate.get("rule_score_normalized"),
        },
    }
    ecs_available = ecs_enabled and bool(candidate.get("ecs_available", True))
    ecs_score = candidate.get("ecs_score", 0.0) if ecs_available else None
    if not ecs_enabled:
        ecs_score = 1.0
    context["ECS_score"] = ecs_score
    return {
        "candidate": candidate,
        "context": context,
        "module_results": [
            {
                "name": "ECS",
                "score": ecs_score,
                "details": {
                    "available": ecs_available or not ecs_enabled,
                    "ablated": not ecs_enabled,
                    "evaluated": ecs_enabled and ecs_available,
                    "fusion_score": 1.0 if not ecs_enabled else ecs_score,
                    "labeling_result": context["initial_labeling"],
                    "rag_context": context["rag_context"],
                    "score_detail": candidate.get("ecs_score_detail", {}) if ecs_enabled else {"score_source": "ablation_fusion_one"},
                    "retrieval_query": candidate.get("retrieval_query"),
                    "rag_rank": candidate.get("rag_rank"),
                    "rag_score": candidate.get("rag_score"),
                    "vector_score": candidate.get("vector_score"),
                    "lexical_score": candidate.get("lexical_score"),
                },
            }
        ],
    }


def finalize_candidate_state(
    labeling_input: LabelingInput,
    state: dict[str, Any],
    weights: dict[str, float],
    disabled_modules: set[str] | None = None,
) -> dict[str, Any]:
    candidate = state["candidate"]
    context = state["context"]
    module_results = state["module_results"]
    scores = {item["name"]: item["score"] for item in module_results}
    gcs = compute_gcs(scores, weights, disabled_modules)
    candidate_summary = build_candidate_summary(
        candidate,
        context.get("candidate_label", {}),
        module_results,
    )
    return {
        "input": {
            "data_description": labeling_input.data_description,
            "metadata": labeling_input.metadata,
        },
        "initial_labeling": context.get("initial_labeling"),
        "candidate_label": context.get("candidate_label"),
        "consistency_results": module_results,
        "candidate_summary": candidate_summary,
        "GCS": {
            "score": gcs,
            "weights": weights,
            "module_directions": module_directions(weights, disabled_modules),
            "effective_weights": compute_effective_weights(scores, weights, disabled_modules),
            "contributions": gcs_contributions(scores, weights, disabled_modules),
            "formula_version": "catalog_batch_v2",
            "ablated_modules": sorted(disabled_modules or set()),
        },
        "final_decision": decide_by_gcs(gcs),
    }


def available_score(result: ConsistencyResult) -> float | None:
    return result.score if result.details.get("available", True) and valid_score(result.score) else None


def ablated_module_result(name: str) -> dict[str, Any]:
    return {"name": name, "score": 1.0, "details": {
        "available": True, "ablated": True, "evaluated": False,
        "score_semantics": "ablation_fusion_one", "fusion_score": 1.0,
        "reason": "The scoring module was ablated. Its placeholder contribution is 1.",
    }}


def compute_gcs(scores: dict[str, float | None], weights: dict[str, float], disabled_modules: set[str] | None = None) -> float:
    """Compute the non-history base; HCS is applied separately as a deduction.

    A penalty contributes ``weight * (1 - score)``. This is the bounded form
    of subtracting ``weight * score`` from the module's maximum contribution,
    so GCS remains in [0, 1] and existing decision thresholds stay meaningful.
    """

    disabled = disabled_modules or set()
    active = active_gcs_weights(scores, weights, disabled)
    # Absence of contradictions alone is not evidence for a classification.
    if not any(name in disabled or (name not in PENALTY_MODULE_NAMES and scores[name] > 0) for name in active):
        return 0.0
    return round(sum(gcs_contributions(scores, weights, disabled).values()), 6)


def active_gcs_weights(scores: dict[str, float | None], weights: dict[str, float], disabled_modules: set[str] | None = None) -> dict[str, float]:
    for weight in weights.values():
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not math.isfinite(weight) or weight < 0:
            raise ValueError("GCS weights must be finite nonnegative numbers")
    disabled = disabled_modules or set()
    return {name: weight for name, weight in weights.items() if name != "HCS" and weight > 0 and (name in disabled or valid_score(scores.get(name)))}


def gcs_contributions(scores: dict[str, float | None], weights: dict[str, float], disabled_modules: set[str] | None = None) -> dict[str, float]:
    disabled = disabled_modules or set()
    active = active_gcs_weights(scores, weights, disabled)
    total = sum(active.values())
    if not total:
        return {}
    if not any(name in disabled or (name not in PENALTY_MODULE_NAMES and scores[name] > 0) for name in active):
        return {name: 0.0 for name in active}
    return {name: weight / total * (1.0 if name in disabled else 1.0 - scores[name] if name in PENALTY_MODULE_NAMES else scores[name]) for name, weight in active.items()}


def module_directions(weights: dict[str, float], disabled_modules: set[str] | None = None) -> dict[str, str]:
    return {
        name: ("ablation_fusion_one" if name in (disabled_modules or set()) else "consistency_penalty_only" if name == "HCS" else "negative_penalty" if name in PENALTY_MODULE_NAMES else "positive_support")
        for name in weights
    }


def compute_effective_weights(
    scores: dict[str, float | None],
    weights: dict[str, float],
    disabled_modules: set[str] | None = None,
) -> dict[str, float]:
    available = active_gcs_weights(scores, weights, disabled_modules)
    total = sum(available.values())
    if total <= 0:
        return {}
    return {
        name: round(weight / total, 6)
        for name, weight in available.items()
    }


def decide_by_gcs(gcs: float) -> dict[str, str]:
    if gcs >= AUTO_ACCEPT_THRESHOLD:
        return {"action": "auto_accept", "reason": "The consistency score qualifies for automatic acceptance."}
    if gcs >= SECOND_CHECK_THRESHOLD:
        return {"action": "second_check", "reason": "The consistency score requires a secondary check."}
    return {"action": "manual_review", "reason": "The consistency score requires manual review."}


def find_module_by_name(modules: list[ConsistencyModule], name: str) -> ConsistencyModule | None:
    for module in modules:
        if module.name == name:
            return module
    return None


def build_candidate_summary(
    candidate: dict[str, Any],
    candidate_label: dict[str, Any],
    module_results: list[dict[str, Any]],
) -> dict[str, Any]:
    classification = candidate_label.get("classification", {}) if isinstance(candidate_label, dict) else {}
    grading = candidate_label.get("grading", {}) if isinstance(candidate_label, dict) else {}
    rag_context = candidate.get("rag_context", [])
    first_context = rag_context[0] if rag_context and isinstance(rag_context[0], dict) else {}
    classification_path = first_context.get("classification_path") or "-".join(
        str(classification.get(key, ""))
        for key in ["business_level_1", "business_level_2", "data_level_1", "data_level_2", "data_level_3"]
        if classification.get(key)
    )
    module_components: dict[str, Any] = {}
    for item in module_results:
        name = str(item.get("name") or "")
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        module_detail = details.get(name) if isinstance(details, dict) else None
        if isinstance(module_detail, dict) and isinstance(module_detail.get("components"), dict):
            module_components[name] = module_detail["components"]
            if isinstance(module_detail.get("derived_metrics"), dict):
                module_components[f"{name}_derived"] = module_detail["derived_metrics"]
    return {
        "candidate_pool_rank": candidate.get("candidate_pool_rank"),
        "candidate_sources": candidate.get("candidate_sources", []),
        "rag_rank": candidate.get("rag_rank"),
        "rag_score": candidate.get("rag_score"),
        "vector_score": candidate.get("vector_score"),
        "lexical_score": candidate.get("lexical_score"),
        "rule_rank": candidate.get("rule_rank"),
        "rule_score": candidate.get("rule_score"),
        "rule_score_normalized": candidate.get("rule_score_normalized"),
        "classification_path": classification_path,
        "classification": classification,
        "level": grading.get("level") or first_context.get("level"),
        "level_name": grading.get("importance") or first_context.get("level_name"),
        "module_scores": {item["name"]: item["score"] for item in module_results},
        "module_score_semantics": {
            item["name"]: (
                "ablation_fusion_one" if item.get("details", {}).get("ablated")
                else "penalty_higher_is_worse" if item["name"] in PENALTY_MODULE_NAMES
                else "consistency_penalty_only" if item["name"] == "HCS"
                else "support_higher_is_better"
            )
            for item in module_results
        },
        "module_components": module_components,
    }
