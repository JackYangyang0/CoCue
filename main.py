from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from consistency.counterfactual_consistency import CounterfactualConsistency
from consistency.evidence_consistency import RAGEvidenceConsistency
from consistency.history_consistency import HistoryConsistency, HistoryLabelStore, build_history_retriever
from consistency.multiview_consistency import SecuritiesMultiViewConsistency
from consistency.pipeline import MultiCueConsistencyPipeline
from consistency.rule_consistency import RuleConsistency
from consistency.secondary_review import LLMSecondaryReviewer
from data_sources.postgres_source import PostgresClassifySource
from llm.qwen_client import QwenOpenAIClient
from rag.embedding_model import create_embedding_model
from rag.vector_store import RAGVectorStore
from utils.config import load_config


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config" / "llm_conf.yaml"


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-cue consistency governance labeling")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Config YAML path")
    parser.add_argument("--standard-pdf", help="Override standard PDF path")
    parser.add_argument("--query", help="Single data description to classify")
    parser.add_argument("--from-postgres", action="store_true", help="Read records from PostgreSQL classify table")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild RAG index from standard PDF")
    parser.add_argument("--history-file", help="Historical labeling records, csv or jsonl")
    parser.add_argument("--output", default=str(BASE_DIR / "outputs" / "multicue_labeling_result.json"), help="Output JSON path")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)
    logging.info("Starting multi-cue governance labeling")
    config_path = Path(args.config)
    logging.info("Loading config from %s", config_path)
    cfg = load_config(config_path)

    rag_cfg = cfg["rag"]
    emb_cfg = cfg["embedding"]
    standard_pdf = args.standard_pdf or rag_cfg.get("standard_pdf")
    classification_jsonl = resolve_project_path(rag_cfg.get("classification_jsonl", "data/classification_rag.jsonl"))
    index_dir = resolve_project_path(rag_cfg.get("index_dir", "data/rag_index"))
    logging.info("Using standard_pdf=%s", standard_pdf)
    logging.info("Using classification_jsonl=%s", classification_jsonl)
    logging.info("Using RAG index_dir=%s", index_dir)

    logging.info("Loading embedding model")
    embedding_model = create_embedding_model(emb_cfg)
    vector_store = RAGVectorStore(index_dir)
    if classification_jsonl.exists():
        if args.rebuild_index or not vector_store.is_built_from_jsonl(classification_jsonl):
            logging.info("Building RAG index from structured classification JSONL")
            vector_store.build_from_jsonl(
                jsonl_path=classification_jsonl,
                embedding_model=embedding_model,
                batch_size=int(emb_cfg.get("batch_size", 8)),
            )
        else:
            logging.info("Loading existing structured RAG index")
            vector_store.load()
    elif args.rebuild_index or not vector_store.exists():
        if not standard_pdf:
            parser.error("Provide a classification catalog or configure a standard PDF")
        logging.info("Building RAG index from standard PDF")
        vector_store.build(
            pdf_path=standard_pdf,
            embedding_model=embedding_model,
            batch_size=int(emb_cfg.get("batch_size", 8)),
            chunk_size=int(rag_cfg.get("chunk_size", 900)),
            chunk_overlap=int(rag_cfg.get("chunk_overlap", 120)),
        )
    else:
        logging.info("Loading existing RAG index")
        vector_store.load()

    logging.info("Initializing local Qwen OpenAI-compatible client")
    qwen_cfg = cfg["qwen_local"]
    llm_client = QwenOpenAIClient(qwen_cfg)
    compact_scoring_cfg = dict(qwen_cfg)
    compact_scoring_cfg["max_tokens"] = int(qwen_cfg.get("consistency_max_tokens", 1024))
    compact_scoring_cfg["disable_thinking"] = bool(
        qwen_cfg.get("consistency_disable_thinking", True)
    )
    compact_scoring_client = QwenOpenAIClient(compact_scoring_cfg)
    ecs_module = RAGEvidenceConsistency(
        vector_store=vector_store,
        embedding_model=embedding_model,
        llm_client=llm_client,
        top_k=int(rag_cfg.get("top_k", 6)),
        rule_top_k=int(rag_cfg.get("rule_top_k", 3)),
        candidate_pool_size=int(rag_cfg.get("candidate_pool_size", 8)),
        rule_min_score=float(rag_cfg.get("rule_min_score", 4.0)),
        system_prompt_path=resolve_project_path(rag_cfg.get("system_prompt_path", "prompts/rag_evidence_system_prompt.txt")),
        user_prompt_path=resolve_project_path(rag_cfg.get("user_prompt_path", "prompts/rag_evidence_user_prompt.txt")),
        output_schema_path=resolve_project_path(rag_cfg.get("output_schema_path", "prompts/rag_evidence_output_schema.txt")),
        classification_jsonl_path=classification_jsonl,
    )
    history_path = args.history_file or cfg.get("history", {}).get("history_file")
    history_cfg = cfg.get("history", {})
    history_retriever = build_history_retriever(
        method=history_cfg.get("similarity_method", "tfidf"),
        bert_model_name=history_cfg.get("bert_model_name"),
    )
    history_store = HistoryLabelStore(
        history_path=resolve_project_path(history_path) if history_path else None,
        retriever=history_retriever,
    )
    modules = [
        ecs_module,
        SecuritiesMultiViewConsistency(llm_client=compact_scoring_client, classification_jsonl_path=classification_jsonl),
        RuleConsistency(classification_jsonl_path=classification_jsonl),
        HistoryConsistency(
            history_store=history_store,
            top_k=int(history_cfg.get("top_k", 5)),
            min_retrieval_score=float(history_cfg.get("min_retrieval_score", 0.05)),
            exclude_current_table=bool(history_cfg.get("exclude_current_table", True)),
        ),
        CounterfactualConsistency(llm_client=compact_scoring_client, classification_jsonl_path=classification_jsonl),
    ]
    reranking_cfg = cfg.get("auxiliary_reranking", {})
    pipeline = MultiCueConsistencyPipeline(
        modules=modules,
        weights=cfg.get("consistency_weights"),
        output_top_k=int(rag_cfg.get("output_top_k", 5)),
        hcs_tie_margin=float(reranking_cfg.get("hcs_tie_margin", 0.03)),
        hcs_max_adjustment=float(reranking_cfg.get("hcs_max_adjustment", 0.02)),
        secondary_reviewer=LLMSecondaryReviewer(config=qwen_cfg),
    )
    if args.from_postgres:
        logging.info("Running PostgreSQL batch labeling mode")
        source = PostgresClassifySource(cfg.get("postgres", {}))
        records = source.fetch()
        logging.info("Fetched %d records from PostgreSQL table=%s", len(records), source.table)
        result = {
            "source": "postgres",
            "table": source.table,
            "record_count": len(records),
            "results": [
                {
                    "record_id": record.record_id,
                    "raw": record.raw,
                    "labeling": pipeline.run(record.data_description, metadata={"record_id": record.record_id, "raw": record.raw}),
                }
                for record in records
            ],
        }
    else:
        if not args.query:
            parser.error("Either --query or --from-postgres is required.")
        logging.info("Running single-query labeling mode")
        result = pipeline.run(args.query)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Writing output to %s", output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    logging.info("Saved classification result to %s", output)


if __name__ == "__main__":
    main()
