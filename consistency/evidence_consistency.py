from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any

from baseline.rule_based.runner import RuleBasedBaselineRunner
from consistency.base import ConsistencyModule, ConsistencyResult, LabelingInput, clamp_score
from consistency.record_retrieval import (
    build_retrieval_query, expand_english_identifier, parse_labeled_metadata_text,
)
from consistency.retrieval_audit import candidate_snapshots, start_retrieval_audit, finish_retrieval_audit
from llm.qwen_client import QwenOpenAIClient
from rag.embedding_model import QwenEmbeddingModel
from rag.vector_store import RAGVectorStore


class RAGEvidenceConsistency(ConsistencyModule):
    """ECS: use RAG evidence from classification standards to constrain labeling."""

    name = "ECS"

    def __init__(
        self,
        vector_store: RAGVectorStore,
        embedding_model: QwenEmbeddingModel,
        llm_client: QwenOpenAIClient,
        top_k: int = 6,
        system_prompt_path: str | Path | None = None,
        user_prompt_path: str | Path | None = None,
        output_schema_path: str | Path | None = None,
        classification_jsonl_path: str | Path | None = None,
        rule_top_k: int = 3,
        candidate_pool_size: int = 8,
        rule_min_score: float = 4.0,
        rule_enabled: bool = True,
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.llm_client = llm_client
        self.top_k = top_k
        self.system_prompt_path = Path(system_prompt_path) if system_prompt_path else default_system_prompt_path()
        self.user_prompt_path = Path(user_prompt_path) if user_prompt_path else default_user_prompt_path()
        self.output_schema_path = Path(output_schema_path) if output_schema_path else default_output_schema_path()
        self.rule_top_k = max(1, int(rule_top_k))
        self.candidate_pool_size = max(self.top_k, int(candidate_pool_size))
        self.rule_min_score = max(0.0, float(rule_min_score))
        self.rule_runner = RuleBasedBaselineRunner(
            classification_jsonl_path=classification_jsonl_path,
            top_k=max(self.rule_top_k * 3, 12),
        ) if rule_enabled else None

    def compute(self, labeling_input: LabelingInput, context: dict[str, Any]) -> ConsistencyResult:
        logging.info("ECS: retrieving RAG standard chunks top_k=%d", self.top_k)
        retrieval_query = build_retrieval_query(labeling_input)
        retrieved = self.vector_store.retrieve(
            retrieval_query,
            self.embedding_model,
            top_k=self.top_k,
        )
        logging.info("ECS: retrieved %d standard chunks", len(retrieved))
        messages = build_rag_evidence_messages(
            labeling_input.data_description,
            retrieved,
            field_metadata=extract_field_metadata(labeling_input),
            retrieval_query=retrieval_query,
            system_prompt_path=self.system_prompt_path,
            user_prompt_path=self.user_prompt_path,
            output_schema_path=self.output_schema_path,
        )
        logging.info("ECS: calling LLM for RAG-constrained labeling")
        model_output = self.llm_client.chat_json(messages)
        output_schema = read_output_schema_object(self.output_schema_path)
        labeling_result = fill_schema_defaults(model_output, output_schema)
        restore_catalog_classification(labeling_result, model_output, retrieved)
        logging.info("ECS: LLM labeling result keys=%s", list(labeling_result.keys()))
        if "classification" not in labeling_result or "grading" not in labeling_result:
            logging.warning(
                "ECS: LLM result does not contain required classification/grading fields. keys=%s",
                list(labeling_result.keys()),
            )
        rag_context = [
            {
                "chunk_id": item.get("chunk_id"),
                "page": item.get("page"),
                "source_pages": item.get("source_pages"),
                "score": item.get("score"),
                "text": item.get("text"),
                "classification_path": item.get("classification_path"),
                "level": item.get("level"),
                "level_name": item.get("level_name"),
                "institution_type": item.get("institution_type"),
                "source": item.get("source"),
            }
            for item in retrieved
        ]
        labeling_result["rag_context"] = rag_context
        context["initial_labeling"] = labeling_result
        context["candidate_label"] = extract_candidate_label(labeling_result)
        context["rag_context"] = rag_context
        score, score_detail = compute_ecs_score(labeling_result, rag_context)
        labeling_result["ECS"] = {
            "score": score,
            "score_source": score_detail["score_source"],
            "evidence_confidence": score_detail["evidence_confidence"],
            "rag_match_rate": score_detail["rag_match_rate"],
            "reason": score_detail["reason"],
        }
        logging.info("ECS: computed score=%.4f", score)
        return ConsistencyResult(
            name=self.name,
            score=score,
            details={
                "labeling_result": labeling_result,
                "rag_context": rag_context,
                "score_detail": score_detail,
            },
        )

    def classify(self, data_description: str) -> dict[str, Any]:
        """Backward-compatible helper for the old single-module RAG flow."""

        context: dict[str, Any] = {}
        result = self.compute(LabelingInput(data_description=data_description), context)
        output = dict(result.details["labeling_result"])
        output["ECS"] = {"score": result.score, "details": result.details}
        return output

    def retrieve_label_candidates(self, labeling_input: LabelingInput, include_rules: bool = True) -> list[dict[str, Any]]:
        """Build a deduplicated candidate pool from RAG and rule retrieval."""

        logging.info(
            "ECS: building fused candidates rag_top_k=%d rule_top_k=%d pool_size=%d",
            self.top_k,
            self.rule_top_k,
            self.candidate_pool_size,
        )
        retrieval_query = build_retrieval_query(labeling_input)
        rules_enabled = include_rules and self.rule_runner is not None
        trace = start_retrieval_audit(labeling_input, self.vector_store.chunks, {
            "ecs_top_k": self.top_k, "rcs_raw_top_k": max(self.rule_top_k * 3, 12),
            "rcs_top_k": self.rule_top_k, "rule_min_score": self.rule_min_score,
            "pool_size": self.candidate_pool_size,
        }, {"ECS": True, "RCS": rules_enabled})
        started = perf_counter()
        retrieved = self.vector_store.retrieve(
            retrieval_query,
            self.embedding_model,
            top_k=self.top_k,
        )
        trace["stage_seconds"]["ECS"] = perf_counter() - started
        trace["ecs_candidates"] = candidate_snapshots(retrieved, self.vector_store.chunks)
        trace["ecs_completed"] = True
        started = perf_counter()
        rule_result = self.rule_runner.run(
            labeling_input.data_description,
            labeling_input.metadata,
        ) if rules_enabled else {}
        trace["stage_seconds"]["RCS"] = perf_counter() - started
        rule_raw = rule_result.get("topk_summary", [])
        trace["rcs_candidates"] = candidate_snapshots(rule_raw, self.vector_store.chunks)
        trace["rcs_completed"] = True
        rule_ranked = [
            item
            for item in rule_result.get("topk_summary", [])[: self.rule_top_k]
            if float(item.get("score") or 0.0) >= self.rule_min_score
        ]
        fused = fuse_rag_and_rule_candidates(
            retrieved=retrieved,
            all_chunks=self.vector_store.chunks,
            rule_ranked=rule_ranked,
            candidate_pool_size=self.candidate_pool_size,
        )
        union = fuse_rag_and_rule_candidates(retrieved, self.vector_store.chunks, rule_ranked,
                                             max(1, len(retrieved) + len(rule_ranked)))
        finish_retrieval_audit(trace, rule_ranked, union, fused, self.vector_store.chunks)
        return build_label_candidates(fused, retrieval_query)


def restore_catalog_classification(
    result: dict[str, Any], model_output: dict[str, Any], retrieved: list[dict[str, Any]],
) -> None:
    """Preserve a retrieved leaf path without inventing missing lower levels."""
    raw = model_output.get("classification", {}) if isinstance(model_output, dict) else {}
    classification = result.get("classification")
    if not isinstance(raw, dict) or not isinstance(classification, dict):
        return
    keys = ("business_level_1", "business_level_2", "data_level_1", "data_level_2", "data_level_3")
    path = str(raw.get("classification_path") or "").strip()
    if not path:
        parts = [str(raw.get(key) or "").strip() for key in keys]
        while parts and parts[-1] in {"", "unknown", "\u672a\u77e5", "null", "none"}:
            parts.pop()
        path = "-".join(parts)
    catalog_paths = {item.get("classification_path") for item in retrieved if item.get("classification_path")}
    if path not in catalog_paths:
        return
    parts = path.split("-")
    classification["classification_path"] = path
    for index, key in enumerate(keys):
        classification[key] = (
            "-".join(parts[index:]) if index == len(keys) - 1
            else parts[index] if index < len(parts) else ""
        )


def build_label_candidates(fused: list[dict[str, Any]], retrieval_query: str | None = None) -> list[dict[str, Any]]:
    """Map catalog entries to candidates without invoking any retrieval module."""
    if not fused:
        return []
    raw_scores = [
        float(item.get("rag_score") or 0.0)
        for item in fused
        if item.get("rag_rank") is not None
    ]
    max_score = max(raw_scores) if raw_scores else 0.0
    candidates = []
    for pool_rank, item in enumerate(fused, 1):
        ecs_available = item.get("rag_rank") is not None
        rag_context = [format_rag_context_item(item)] if ecs_available else []
        ecs_score = (
            normalize_retrieval_score(item.get("rag_score"), max_score)
            if ecs_available
            else 0.0
        )
        labeling_result = build_candidate_labeling_from_rag_chunk(item, rag_context, ecs_score)
        if not ecs_available:
            labeling_result.pop("ECS", None)
            labeling_result["grading"]["grading_reason"] = "The security level comes from the classification catalog."
            labeling_result["explanation"] = "The candidate came from rules or the unfiltered catalog and has no RAG retrieval evidence."
        candidate = {
            "candidate_pool_rank": pool_rank,
            "candidate_sources": item.get("candidate_sources", []),
            "rag_rank": item.get("rag_rank"),
            "rag_score": item.get("rag_score"),
            "vector_score": item.get("vector_score"),
            "lexical_score": item.get("lexical_score"),
            "rule_rank": item.get("rule_rank"),
            "rule_score": item.get("rule_score"),
            "rule_score_normalized": item.get("rule_score_normalized"),
            "retrieval_query": retrieval_query,
            "rag_context": rag_context,
            "initial_labeling": labeling_result,
            "candidate_label": extract_candidate_label(labeling_result),
            "ecs_score": ecs_score,
            "ecs_available": ecs_available,
            "ecs_score_detail": {
                "available": ecs_available,
                "score_source": "normalized_rag_score",
                "evidence_confidence": ecs_score,
                "rag_match_rate": ecs_score,
                "reason": (
                    "ECS uses only this candidate's RAG retrieval score."
                    if ecs_available
                    else "This rule-only candidate has no RAG evidence. ECS is unavailable for GCS."
                ),
            },
        }
        candidates.append(candidate)
    return candidates

def fuse_rag_and_rule_candidates(
    retrieved: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    rule_ranked: list[dict[str, Any]],
    candidate_pool_size: int,
) -> list[dict[str, Any]]:
    """Union RAG and rule labels without mixing their evidence scores."""

    rag_by_path: dict[str, dict[str, Any]] = {}
    for rag_rank, item in enumerate(retrieved, 1):
        path = str(item.get("classification_path") or "").strip()
        if not path:
            continue
        current = rag_by_path.get(path)
        if current is None or float(item.get("score") or 0.0) > float(current.get("score") or 0.0):
            candidate = dict(item)
            candidate["rag_rank"] = rag_rank
            rag_by_path[path] = candidate

    rule_by_path: dict[str, dict[str, Any]] = {}
    for rule_rank, item in enumerate(rule_ranked, 1):
        path = str(item.get("classification_path") or "").strip()
        if path and path not in rule_by_path:
            candidate = dict(item)
            candidate["rule_rank"] = rule_rank
            rule_by_path[path] = candidate

    chunk_by_path = {
        str(item.get("classification_path") or "").strip(): item
        for item in all_chunks
        if str(item.get("classification_path") or "").strip()
    }
    max_rag_score = max(
        (float(item.get("score") or 0.0) for item in rag_by_path.values()),
        default=0.0,
    )
    max_rule_score = max(
        (float(item.get("score") or 0.0) for item in rule_by_path.values()),
        default=0.0,
    )
    fused: list[dict[str, Any]] = []
    for path in set(rag_by_path) | set(rule_by_path):
        rag_item = rag_by_path.get(path)
        rule_item = rule_by_path.get(path)
        canonical = dict(rag_item or chunk_by_path.get(path) or rule_item or {})
        if not canonical:
            continue
        rag_score = float(rag_item.get("score") or 0.0) if rag_item else 0.0
        rule_score = float(rule_item.get("score") or 0.0) if rule_item else 0.0
        rag_normalized = relative_score(rag_score, max_rag_score)
        rule_normalized = relative_score(rule_score, max_rule_score)
        canonical.update(
            {
                "classification_path": path,
                "score": rag_score,
                "rag_rank": rag_item.get("rag_rank") if rag_item else None,
                "rag_score": round(rag_score, 6) if rag_item else None,
                "vector_score": rag_item.get("vector_score") if rag_item else None,
                "lexical_score": rag_item.get("lexical_score") if rag_item else None,
                "rule_rank": rule_item.get("rule_rank") if rule_item else None,
                "rule_score": round(rule_score, 6) if rule_item else None,
                "rule_score_normalized": round(rule_normalized, 6) if rule_item else None,
                "candidate_sources": [
                    source
                    for source, present in (("rag", rag_item), ("rule", rule_item))
                    if present is not None
                ],
                "candidate_generation_score": round(max(rag_normalized, rule_normalized), 6),
            }
        )
        fused.append(canonical)

    fused.sort(
        key=lambda item: (
            float(item.get("candidate_generation_score") or 0.0),
            len(item.get("candidate_sources") or []),
            -int(item.get("rag_rank") or 10**6),
            -int(item.get("rule_rank") or 10**6),
            float(item.get("rule_score") or 0.0),
            str(item.get("classification_path") or ""),
        ),
        reverse=True,
    )
    return fused[: max(1, int(candidate_pool_size))]


def relative_score(score: float, maximum: float) -> float:
    if maximum <= 0:
        return 0.0
    return clamp_score(score / maximum, default=0.0)


def extract_candidate_label(labeling_result: dict[str, Any]) -> dict[str, Any]:
    standard_evidence = labeling_result.get("standard_evidence") or []
    standard_definition = ""
    if standard_evidence and isinstance(standard_evidence[0], dict):
        standard_definition = str(
            standard_evidence[0].get("standard_excerpt") or ""
        ).strip()
    return {
        "classification": labeling_result.get("classification", {}),
        "grading": labeling_result.get("grading", {}),
        "data_category": labeling_result.get("data_category"),
        "security_level": labeling_result.get("security_level"),
        "standard_definition": standard_definition,
    }


def compute_ecs_score(labeling_result: dict[str, Any], rag_context: list[dict[str, Any]]) -> tuple[float, dict[str, Any]]:
    """Compute ECS as an evidence confidence derived from RAG matching rate."""

    rag_match_rate = compute_rag_match_rate(rag_context)
    evidence_confidence = rag_match_rate
    return evidence_confidence, {
        "score_source": "rag_match_rate",
        "evidence_confidence": evidence_confidence,
        "rag_match_rate": rag_match_rate,
        "reason": "ECS confidence is computed from the RAG retrieval match rate.",
    }


def compute_rag_match_rate(rag_context: list[dict[str, Any]]) -> float:
    scores = []
    for item in rag_context:
        score = item.get("score")
        if score is not None:
            scores.append(clamp_score(score, default=0.0))
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 6)


def normalize_retrieval_score(score: Any, max_score: float) -> float:
    raw_score = clamp_score(score, default=0.0)
    if max_score <= 0:
        return raw_score
    if max_score <= 1.0:
        return raw_score
    try:
        normalized = float(score) / max_score
    except (TypeError, ValueError, ZeroDivisionError):
        normalized = 0.0
    return clamp_score(normalized, default=0.0)


def format_rag_context_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": item.get("chunk_id"),
        "page": item.get("page"),
        "source_pages": item.get("source_pages"),
        "score": item.get("score"),
        "vector_score": item.get("vector_score"),
        "lexical_score": item.get("lexical_score"),
        "text": item.get("text"),
        "classification_path": item.get("classification_path"),
        "business_line": item.get("business_line"),
        "business_management": item.get("business_management"),
        "data_primary_category": item.get("data_primary_category"),
        "data_secondary_category": item.get("data_secondary_category"),
        "description": item.get("description"),
        "level": item.get("level"),
        "level_name": item.get("level_name"),
        "institution_type": item.get("institution_type"),
        "source": item.get("source"),
    }


def build_candidate_labeling_from_rag_chunk(
    item: dict[str, Any],
    rag_context: list[dict[str, Any]],
    ecs_score: float,
) -> dict[str, Any]:
    path = str(item.get("classification_path") or "")
    path_parts = [part for part in path.split("-") if part]
    business_level_1 = str(item.get("business_line") or (path_parts[0] if len(path_parts) > 0 else "unknown"))
    business_level_2 = str(item.get("business_management") or (path_parts[1] if len(path_parts) > 1 else "unknown"))
    data_level_1 = str(item.get("data_primary_category") or (path_parts[2] if len(path_parts) > 2 else "unknown"))
    data_level_2 = str(item.get("data_secondary_category") or (path_parts[3] if len(path_parts) > 3 else ""))
    level = safe_int(item.get("level"), default=0)
    level_name = str(item.get("level_name") or "")
    description = str(item.get("description") or item.get("text") or "")
    evidence = {
        "chunk_id": item.get("chunk_id"),
        "page": item.get("page"),
        "source_pages": item.get("source_pages") or [],
        "classification_path": path,
        "standard_excerpt": description,
        "supports": f"This standard entry supports {path or data_level_1} at reference Level {level}.",
    }
    return {
        "data_category": path,
        "security_level": level,
        "classification": {
            "business_level_1": business_level_1,
            "business_level_2": business_level_2,
            "data_level_1": data_level_1,
            "data_level_2": data_level_2,
            "data_level_3": "",
            "data_form": "Masked row",
        },
        "grading": {
            "level": level,
            "importance": level_name,
            "impact_object": "unknown",
            "impact_scope": "unknown",
            "impact_degree": "unknown",
            "grading_reason": f"Candidate from the retrieved standard: {path}. {description}",
        },
        "standard_evidence": [evidence],
        "processing_requirement": "Use the final GCS and business review requirements to determine handling.",
        "ECS": {
            "score_source": "normalized_single_rag_candidate_score",
            "evidence_confidence": ecs_score,
            "rag_match_rate": ecs_score,
            "reason": "This candidate comes from one of the top-k retrieved catalog entries.",
        },
        "explanation": f"The retrieved standard entry produced this label: {path}.",
        "rag_context": rag_context,
    }


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_rag_evidence_messages(
    data_description: str,
    retrieved_chunks: list[dict[str, Any]],
    field_metadata: dict[str, Any] | None = None,
    retrieval_query: str | None = None,
    system_prompt_path: str | Path | None = None,
    user_prompt_path: str | Path | None = None,
    output_schema_path: str | Path | None = None,
) -> list[dict[str, str]]:
    standard_context = "\n\n".join(
        format_retrieved_chunk_for_prompt(item)
        for item in retrieved_chunks
    )
    output_schema = read_output_schema(output_schema_path)
    system = read_system_prompt(system_prompt_path)
    user_prompt = render_user_prompt(
        data_description=data_description,
        field_metadata=json.dumps(field_metadata or {}, ensure_ascii=False, indent=2),
        retrieval_query=retrieval_query or data_description,
        standard_context=standard_context,
        output_schema=output_schema,
        user_prompt_path=user_prompt_path,
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]


def format_retrieved_chunk_for_prompt(item: dict[str, Any]) -> str:
    source_pages = item.get("source_pages") or []
    if not source_pages and item.get("page") is not None:
        source_pages = [item.get("page")]
    fields = [
        f"chunk_id={item.get('chunk_id')}",
        f"score={item.get('score')}",
    ]
    if source_pages:
        fields.append(f"source_pages={source_pages}")
    if item.get("institution_type"):
        fields.append(f"institution_type={item.get('institution_type')}")
    if item.get("classification_path"):
        fields.append(f"path={item.get('classification_path')}")
    if item.get("level") is not None:
        fields.append(f"level={item.get('level')}")
    if item.get("level_name"):
        fields.append(f"level_name={item.get('level_name')}")
    header = "[" + " ".join(fields) + "]"
    source = f"\nSource: {item.get('source')}" if item.get("source") else ""
    return f"{header}\n{item.get('text')}{source}"


def default_user_prompt_path() -> Path:
    return Path(__file__).resolve().parents[1] / "prompts" / "rag_evidence_user_prompt.txt"


def default_system_prompt_path() -> Path:
    return Path(__file__).resolve().parents[1] / "prompts" / "rag_evidence_system_prompt.txt"


def default_output_schema_path() -> Path:
    return Path(__file__).resolve().parents[1] / "prompts" / "rag_evidence_output_schema.txt"


def read_system_prompt(system_prompt_path: str | Path | None = None) -> str:
    prompt_path = Path(system_prompt_path) if system_prompt_path else default_system_prompt_path()
    return prompt_path.read_text(encoding="utf-8").strip()


def read_output_schema(output_schema_path: str | Path | None = None) -> str:
    schema_path = Path(output_schema_path) if output_schema_path else default_output_schema_path()
    return schema_path.read_text(encoding="utf-8").strip()


def read_output_schema_object(output_schema_path: str | Path | None = None) -> dict[str, Any]:
    schema_text = read_output_schema(output_schema_path)
    return json.loads(schema_text)


def fill_schema_defaults(result: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(result, dict):
        result = {}
    return _fill_by_template(result, schema)


def _fill_by_template(value: Any, template: Any) -> Any:
    if isinstance(template, dict):
        value_dict = value if isinstance(value, dict) else {}
        return {key: _fill_by_template(value_dict.get(key), sub_template) for key, sub_template in template.items()}
    if isinstance(template, list):
        if isinstance(value, list):
            return value
        return []
    if isinstance(template, bool):
        if isinstance(value, bool):
            return value
        return False
    if isinstance(template, (int, float)):
        if isinstance(value, (int, float)):
            return value
        return 0
    if isinstance(template, str):
        if isinstance(value, str) and value.strip():
            return value
        return "unknown"
    return value if value is not None else template


def render_user_prompt(
    data_description: str,
    field_metadata: str,
    retrieval_query: str,
    standard_context: str,
    output_schema: str,
    user_prompt_path: str | Path | None = None,
) -> str:
    prompt_path = Path(user_prompt_path) if user_prompt_path else default_user_prompt_path()
    logging.debug("ECS: loading user prompt template from %s", prompt_path)
    template = prompt_path.read_text(encoding="utf-8")
    return (
        template.replace("{data_description}", data_description)
        .replace("{field_metadata}", field_metadata)
        .replace("{retrieval_query}", retrieval_query)
        .replace("{retrieved_standard_context}", standard_context)
        .replace("{output_json_schema}", output_schema)
    )


def build_field_level_retrieval_query(labeling_input: LabelingInput) -> str:
    return build_retrieval_query(labeling_input)


def expand_english_field_name(field_name: str) -> str:
    return expand_english_identifier(field_name)


def extract_field_metadata(labeling_input: LabelingInput) -> dict[str, Any]:
    metadata = dict(labeling_input.metadata or {})
    raw = metadata.get("raw")
    if isinstance(raw, dict):
        for key, value in raw.items():
            metadata.setdefault(key, value)
    parsed = parse_labeled_metadata_text(labeling_input.data_description)
    metadata.update({key: value for key, value in parsed.items() if key not in metadata})
    return metadata
