# CoCue

CoCue classifies securities and futures data and assigns security levels using evidence from a structured catalog. The English catalog contains 74 securities-firm categories in 14 business groups drawn from Appendix A.5 of GB/T 42775-2023. Each entry retains its source pages and minimum reference level. The four levels are **Low (1)**, **Medium (2)**, **High (3)**, and **Very High (4)**.

## Install and configure

Use Python 3.10 or later. The examples use a shell from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp config/llm_conf.yaml config/llm_conf.local.yaml
```

In the local configuration, set the `qwen_local` chat endpoint, API key, and model name for your OpenAI-compatible service. Set `embedding` to either:

- `openai_compatible` with an embeddings endpoint, API key, and model name.
- `local` with a Transformers model name such as `Qwen/Qwen3-Embedding-0.6B`. The first run downloads the model weights.

For database runs, fill in the relevant `postgres` or `mysql` section, including the MySQL table list. PostgreSQL reads the configured `description_column` or assembles a field description from `description_columns`.

The first RAG run builds an index from `data/classification_rag.jsonl`. Changing the catalog invalidates the cached index. Use `--rebuild-index` after changing the embedding backend or model. The repository ships the catalog and grading definitions. Generated indices, local configuration, history files, and experiment outputs stay local.

## Run a classification

The deterministic rule baseline runs on a synthetic query without a database or LLM:

```sh
python baseline/run_baseline.py --baseline rule_based --query "Table: stock_trade. Fields: deal_amount, trade_price, quantity, security_code."
```

Run CoCue on a single masked record or from PostgreSQL:

```sh
python main.py --config config/llm_conf.local.yaml \
  --query '{"table_name":"stock_trade","deal_amount":"***","trade_price":"***","quantity":"***"}'
python main.py --config config/llm_conf.local.yaml --from-postgres
```

The default output is `outputs/multicue_labeling_result.json`. Use `--output` to choose a different path and `--verbose` for debug logs. For PDF-based retrieval, set `rag.standard_pdf` or pass `--standard-pdf` and configure a catalog path that does not exist.

For MySQL, sample and label masked rows across the configured tables:

```sh
python run_mysql_batch.py --config config/llm_conf.local.yaml \
  --tables stock_trade --sample-per-table 50 --max-workers 4
```

Use `python export_mysql_samples.py --config config/llm_conf.local.yaml` to export the sampled rows without classification. The batch writes a full results JSONL, a compact labels JSONL, and a JSON summary to the paths configured under `mysql`. Rerunning resumes successful checkpoints and retries incomplete or failed records. Use `--restart` to archive earlier outputs and start a fresh run. The English release uses a new checkpoint version so earlier scores are recomputed when resuming an older batch.

## Candidate generation and scoring

The default pool combines six RAG candidates and three rule candidates, deduplicates their catalog paths, and keeps at most eight candidates. Catalog entries supply the candidate security levels.

| Cue | Evidence |
| --- | --- |
| ECS | Retrieval support from the candidate's RAG score |
| RCS | Independent rule support from catalog terms and schema evidence |
| MVCS | Contradictions across the business hierarchy, data objects, lifecycle, and other catalog views |
| CCS | Contradictions after controlled changes to the input schema |
| HCS | Consistency with eligible historical neighbors, used for a bounded near-tie adjustment |

RCS builds weighted terms from the catalog path, description, business and data categories, and tags. It looks for those terms in the input schema and metadata independently of the retrieved candidate. The output records the matched terms and scoring evidence.

The Governance Consistency Score (GCS) combines available cues. MVCS and CCS each score the candidate set in one LLM call. Their penalties range from 0 to 1. A missing assessment is represented by `null`. HCS can use TF-IDF or a sentence-transformer model. It is neutral when no history file is configured, and the default history retrieval excludes the current table.

CoCue returns up to five ranked candidates. Its action applies to the top candidate:

| Top GCS | Action |
| --- | --- |
| At least 0.80 | `auto_accept` |
| 0.60 to below 0.80 | One LLM review returns `accept` or refers the candidate for `manual_review` |
| Below 0.60 | `manual_review` |

A failed or invalid secondary response is referred for manual review. The review records its result in `secondary_review` and preserves candidate scores and ranking. GCS is a consistency score. Measure acceptance risk on independent data.

## Baselines and ablations

Use the baseline CLI to set the input source, top-k, output path, and concurrency. RAG-based baselines require an embedding backend. LLM-based baselines require a chat backend.

| Baseline | Method |
| --- | --- |
| `rule_based` | Rank catalog terms using table names, field names, and comments. The output includes matched terms, evidence, and an abstention flag. |
| `simple_rule_based` | Match a small set of identifier aliases against primary and secondary category names. Table matches count twice and field matches once. The minimum evidence score is 2. |
| `rag` | Rank catalog entries with the retrieval index and use each entry's security level. |
| `llm_direct` | Ask the LLM to choose from the full catalog, then validate paths and levels. Set the output budget with `qwen_local.direct_max_tokens`. |
| `llm_rag` | Classify with an LLM grounded in retrieved catalog excerpts. |
| `self_consistency` | Aggregate multiple direct LLM predictions. |

```sh
python baseline/run_baseline.py --help
python run.py --method rag --config config/llm_conf.local.yaml \
  --input-jsonl outputs/mysql_labeling_samples.jsonl --top-k 5
python run.py --method mcc --all-single-ablation --dry-run
python run.py --method mcc --config config/llm_conf.local.yaml \
  --ablate MVCS,CCS --tables stock_trade
```

The orchestrator saves each run under its own output directory. Removing ECS also removes RAG candidate retrieval. Removing RCS also removes rule retrieval. If no retained channel produces a candidate, the record is incomplete. The candidate audit records raw retrieval, the untruncated deduplicated union, and the final scoring pool.

```sh
python analyze_full_candidate_pool.py \
  --input outputs/ablations/mcc_full/mysql_mcc_security_labels.jsonl \
  --gold outputs/excel_table_label_candidates.json \
  --output-dir outputs/full_pool_analysis
```

This offline analysis compares cached GCS ranks with ranks based on ECS and RCS. It reports Top-1, Top-5, MRR, candidate recall at each retrieval stage, and score contributions. Use `--extra-gold TABLE PATH LEVEL` to add a confirmed reference for that analysis. Scripts in `tools/` that replay paper experiments require the corresponding prediction and reference files.

## Evaluate labels

A field-level reference workbook can cover several tables. A row-level prediction is correct on classification when its path matches a reference label from the same table. Strict correctness also requires its corresponding security level. Output includes per-table results, conflicts, and Top-1, Top-3, and Top-5 accuracy. Completed-only metrics use evaluable completed records. End-to-end metrics include incomplete records in the denominator.

```sh
python export_excel_label_candidates.py --excel path/to/field-labels.xlsx \
  --classification-rag data/classification_rag.jsonl \
  --output outputs/excel_table_label_candidates.json

python evaluate_label_accuracy.py \
  --candidates-json outputs/excel_table_label_candidates.json \
  --predictions outputs/mysql_mcc_security_labels.jsonl \
  --output-dir outputs/accuracy
```

The exporter uses the catalog for canonical paths and levels. Confirmed table-level target overrides can be supplied through `--overrides`. The evaluation and history readers recognize legacy catalog paths and status values through compatibility mappings. Old predictions can be evaluated against the English catalog without editing their original files.

```sh
python merge_label_jsonl.py outputs/older.jsonl outputs/newer.jsonl \
  --output outputs/merged.jsonl

python rebuild_history_from_targets.py --history data/history_labels.jsonl \
  --targets outputs/table_majority_targets.json \
  --classification-rag data/classification_rag.jsonl
```

The merge utility deduplicates by table name and record ID, preferring successful and newer results by default. The history builder backs up the previous file and uses one majority target per table. Use history derived from data independent of the evaluation set to avoid exposing the target labels to HCS.
