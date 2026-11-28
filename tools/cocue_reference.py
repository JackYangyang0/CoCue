"""Paper evaluation reference: exact category paths, with reviewed record overrides.

All catalog grade values are admitted for a correct category so existing pair-based
analysis routines evaluate category correctness without altering their rankings.
Raw predictions and scenario-wide target files remain unchanged.
"""
import json
from pathlib import Path
from evaluate_label_accuracy import FieldGold, normalize_path, read_candidate_gold

ROOT = Path(__file__).resolve().parents[1]
OVERRIDES = ROOT / 'paper_cocue/evidence/record_label_overrides.json'
SCOPE = ROOT / 'paper_cocue/evidence/evaluation_scope.json'

def scope_config():
    return json.loads(SCOPE.read_text()) if SCOPE.exists() else {
        'excluded_tables': [], 'output_directory': 'paper_cocue/evidence/cold_start_20261127'}

def included(record):
    return record['table_name'].lower() not in scope_config()['excluded_tables']

def evidence_directory():
    return ROOT / scope_config()['output_directory']

def load_reference():
    gold = read_candidate_gold(ROOT / 'outputs/excel_table_label_candidates.json')
    return {t: {(v.label, level) for v in values for level in range(1, 5)}
            for t, values in gold.items()}

def record_options(record, gold, overrides):
    t = record['table_name'].lower()
    label = overrides.get(t, {}).get(record['record_id'])
    return {(normalize_path(label), level) for level in range(1, 5)} if label else gold[t]

def field_gold(table, options):
    return [FieldGold(table, '', '', label, level, None, 0) for label, level in options]
