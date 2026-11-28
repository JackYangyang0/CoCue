from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from baseline.base import BaselineResult, BaselineRunner
from baseline.common import clamp_score, read_text, render_template
from llm.qwen_client import QwenOpenAIClient


LEVEL_NAMES = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}


class LLMDirectBaselineRunner(BaselineRunner):
    """Closed-set LLM baseline using the complete standard label catalog."""

    name = "llm_direct"

    def __init__(
        self,
        llm_client: QwenOpenAIClient,
        prompt_dir: str | Path | None = None,
        classification_jsonl_path: str | Path | None = None,
        level_mapping_path: str | Path | None = None,
        top_k: int = 5,
    ) -> None:
        self.llm_client = llm_client
        self.top_k = max(1, int(top_k))
        self.classification_jsonl_path = (
            Path(classification_jsonl_path)
            if classification_jsonl_path
            else Path(__file__).resolve().parents[2] / "data" / "classification_rag.jsonl"
        )
        self.catalog = load_classification_catalog(self.classification_jsonl_path)
        self.catalog_by_normalized_path = {
            normalize_classification_path(item["classification_path"]): item
            for item in self.catalog
        }
        self.catalog_text = render_catalog(self.catalog)
        catalog_digest = hashlib.sha256(self.catalog_text.encode("utf-8")).hexdigest()[:16]
        self.recovery_version = f"llm-direct-closed-catalog-v1:{catalog_digest}"

        # Retained for a compatible constructor; levels always come from the catalog.
        self.level_mapping_path = Path(level_mapping_path) if level_mapping_path else None
        self.prompt_dir = (
            Path(prompt_dir)
            if prompt_dir
            else Path(__file__).resolve().parent / "prompts"
        )
        self.system_prompt_path = self.prompt_dir / "system_prompt.txt"
        self.user_prompt_path = self.prompt_dir / "user_prompt.txt"
        self.output_schema_path = self.prompt_dir / "output_schema.txt"

    @property
    def catalog_count(self) -> int:
        return len(self.catalog)

    def run(
        self,
        data_description: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": read_text(self.system_prompt_path)},
            {
                "role": "user",
                "content": render_template(
                    self.user_prompt_path,
                    {
                        "data_description": data_description,
                        "classification_catalog": self.catalog_text,
                        "top_k": self.top_k,
                        "output_json_schema": read_text(self.output_schema_path),
                    },
                ),
            },
        ]
        model_output = self.llm_client.chat_json(messages)
        top_k, normalization_diagnostics = normalize_top_k_candidates_with_diagnostics(
            model_output,
            self.top_k,
            self.catalog_by_normalized_path,
        )
        top_1 = top_k[0]
        prediction = build_top_1_prediction(top_1)
        prediction["top_k"] = top_k

        return BaselineResult(
            baseline=self.name,
            input={"data_description": data_description},
            prediction=prediction,
            evidence=[],
            confidence=clamp_score(top_1.get("confidence")),
            raw_output={
                "model_output": model_output,
                "top_k": top_k,
                "normalization_diagnostics": normalization_diagnostics,
            },
            metadata=metadata or {},
        ).to_dict()


def load_classification_catalog(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"LLM Direct classification catalog not found: {path}")

    catalog: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    with path.open("r", encoding="utf-8") as reader:
        for line_number, line in enumerate(reader, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            if record.get("granularity") not in {None, "", "leaf"}:
                continue
            path_value = normalize_classification_path(record.get("path"))
            level = safe_int(record.get("level"))
            if not path_value or level not in LEVEL_NAMES:
                continue
            if path_value in seen_paths:
                existing = next(
                    item for item in catalog if item["classification_path"] == path_value
                )
                if existing["security_level"] != level:
                    raise ValueError(
                        f"Conflicting security levels for {path_value!r} in {path}:{line_number}"
                    )
                continue
            seen_paths.add(path_value)
            catalog.append(
                {
                    "classification_path": path_value,
                    "security_level": level,
                }
            )

    if not catalog:
        raise ValueError(f"No valid leaf labels found in LLM Direct catalog: {path}")
    return catalog


def render_catalog(catalog: list[dict[str, Any]]) -> str:
    return "\n".join(
        f'{item["classification_path"]} | {item["security_level"]}'
        for item in catalog
    )


def normalize_top_k_candidates(
    output: Any,
    top_k: int,
    catalog_by_normalized_path: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    normalized, _ = normalize_top_k_candidates_with_diagnostics(
        output,
        top_k,
        catalog_by_normalized_path,
    )
    return normalized


def normalize_top_k_candidates_with_diagnostics(
    output: Any,
    top_k: int,
    catalog_by_normalized_path: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    diagnostics: dict[str, Any] = {
        "model_output_type": type(output).__name__,
        "raw_candidate_count": 0,
        "accepted_candidate_count": 0,
        "rejected_non_object": 0,
        "rejected_unknown_or_empty": 0,
        "rejected_out_of_catalog": 0,
        "rejected_duplicate": 0,
    }
    if not isinstance(output, dict):
        diagnostics["fallback_reason"] = "model_output_not_object"
        return [unknown_candidate(1)], diagnostics

    raw_candidates = output.get("top_k")
    if not isinstance(raw_candidates, list):
        raw_candidates = [output] if "classification_path" in output else []
    diagnostics["raw_candidate_count"] = len(raw_candidates)

    normalized: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for raw_candidate in raw_candidates:
        if not isinstance(raw_candidate, dict):
            diagnostics["rejected_non_object"] += 1
            continue
        raw_path = normalize_classification_path(
            raw_candidate.get("classification_path", raw_candidate.get("label", ""))
        )
        if not raw_path or raw_path == "unknown":
            diagnostics["rejected_unknown_or_empty"] += 1
            continue
        if raw_path not in catalog_by_normalized_path:
            diagnostics["rejected_out_of_catalog"] += 1
            continue
        candidate = normalize_candidate(raw_candidate, catalog_by_normalized_path)
        if candidate is None:
            continue
        path = str(candidate["classification_path"])
        if path in seen_paths:
            diagnostics["rejected_duplicate"] += 1
            continue
        seen_paths.add(path)
        normalized.append(candidate)
        if len(normalized) >= top_k:
            break

    if not normalized:
        normalized = [unknown_candidate(0)]
        diagnostics["fallback_reason"] = "no_valid_catalog_candidate"

    for rank, candidate in enumerate(normalized, 1):
        candidate["rank"] = rank
    diagnostics["accepted_candidate_count"] = sum(
        candidate["classification_path"] != "unknown" for candidate in normalized
    )
    return normalized, diagnostics


def normalize_candidate(
    raw_candidate: Any,
    catalog_by_normalized_path: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if not isinstance(raw_candidate, dict):
        return None

    path = normalize_classification_path(
        raw_candidate.get("classification_path", raw_candidate.get("label", ""))
    )
    catalog_item = catalog_by_normalized_path.get(path)
    if not path or path == "unknown" or catalog_item is None:
        return None

    return {
        "rank": 0,
        "classification_path": catalog_item["classification_path"],
        "security_level": catalog_item["security_level"],
        "confidence": clamp_score(raw_candidate.get("confidence")),
    }


def unknown_candidate(rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "classification_path": "unknown",
        "security_level": "unknown",
        "confidence": 0.0,
    }


def build_top_1_prediction(top_1: dict[str, Any]) -> dict[str, Any]:
    path = str(top_1.get("classification_path", "unknown"))
    level = safe_int(top_1.get("security_level"))
    if path == "unknown" or level not in LEVEL_NAMES:
        return {
            "classification": {
                "classification_path": "unknown",
                "business_level_1": "unknown",
                "business_level_2": "unknown",
                "data_level_1": "unknown",
                "data_level_2": "unknown",
                "data_level_3": "unknown",
                "data_form": "Masked row",
            },
            "grading": {
                "level": "unknown",
                "level_name": "unknown",
                "importance": "unknown",
            },
        }

    parts = [part for part in re.split(r"[-—–－>＞]", path) if part]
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
            "level": level,
            "level_name": LEVEL_NAMES[level],
            "importance": LEVEL_NAMES[level],
        },
    }


def normalize_classification_path(value: Any) -> str:
    if value is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(value)).strip()
    normalized = re.sub(r"\s*[-—–－>＞]\s*", "-", normalized)
    return re.sub(r"\s+", "", normalized)


def safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
