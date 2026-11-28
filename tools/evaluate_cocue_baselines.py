"""Reproduce category-only baseline metrics at the catalog's label granularity.

No model calls or raw-output edits. The normalization function uses only the
catalog, never the record's ground truth, and is shared by all compared methods.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_label_accuracy import normalize_path
from tools.cocue_reference import (
    OVERRIDES, evidence_directory, load_reference, record_options, scope_config,
)

CATALOG = ROOT / 'data/classification_rag.jsonl'
BASELINES = ('simple_rule_based', 'rule_based', 'llm_direct', 'llm_rag')
NORMALIZATION = (
    'Preserve exact catalog paths; otherwise remove trailing hierarchy levels '
    'after the longest catalog-path prefix at a whole-level boundary. '
    'Unmatched paths remain unmatched. Applied to every method without GT access.'
)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def catalog_paths():
    with CATALOG.open(encoding='utf-8') as stream:
        entries = [json.loads(line) for line in stream if line.strip()]
    paths = {normalize_path(item.get('path') or item.get('classification_path'))
             for item in entries}
    paths.discard('')
    if not paths:
        raise ValueError('The classification catalog contains no paths')
    return paths


def canonical_category(label, paths):
    label = normalize_path(label)
    if label in paths:
        return label
    matches = [path for path in paths if label.startswith(path + '-')]
    return max(matches, key=lambda path: len(path.split('-'))) if matches else label


def prediction_path(record):
    baseline = record.get('baseline_result') or {}
    classification = (baseline.get('prediction') or {}).get('classification') or {}
    return normalize_path(classification.get('classification_path') or '-'.join(
        str(classification.get(key) or '') for key in (
            'business_level_1', 'business_level_2', 'data_level_1',
            'data_level_2', 'data_level_3',
        )
    ))


def evaluate_records(records, gold, overrides, paths, excluded):
    counts = Counter(n=0, correct=0, strict_correct=0, failed=0,
                     normalized_changed=0)
    groups = defaultdict(lambda: Counter(n=0, correct=0, strict_correct=0, failed=0))
    keys = set()
    for record in records:
        table = record['table_name'].lower()
        if table in excluded:
            continue
        key = (table, record['record_id'])
        if key in keys:
            raise ValueError(f'Duplicate record: {key}')
        keys.add(key)
        raw = prediction_path(record)
        label = canonical_category(raw, paths)
        baseline = record.get('baseline_result') or {}
        ok = record.get('status') == 'ok' and not (
            record.get('error') or baseline.get('error'))
        options = {path for path, _ in record_options(record, gold, overrides)}
        values = dict(n=1, correct=int(ok and label in options),
                      strict_correct=int(ok and raw in options), failed=int(not ok))
        counts.update(values)
        counts['normalized_changed'] += int(ok and label != raw)
        groups[table].update(values)
    return {**counts, 'by_scenario': dict(sorted(groups.items()))}, keys


def evaluate_baselines(summary, expected_keys):
    gold = load_reference()
    overrides = json.loads(OVERRIDES.read_text(encoding='utf-8'))
    scope = scope_config()
    paths = catalog_paths()
    if digest(ROOT / 'outputs/excel_table_label_candidates.json') != summary['protocol']['gold_sha256']:
        raise ValueError('Ground truth differs from the current paper snapshot')
    if digest(OVERRIDES) != summary['protocol']['reference_overrides_sha256']:
        raise ValueError('Record-level reference differs from the current paper snapshot')
    if scope != summary['protocol']['scope']:
        raise ValueError('Evaluation scope differs from the current paper snapshot')
    metrics = {}
    for method in BASELINES:
        path = ROOT / f'outputs/ablation-lastest/baselines/baseline_{method}/baseline_{method}.json'
        before = path.stat()
        with path.open(encoding='utf-8-sig') as stream:
            payload = json.load(stream)
        if payload.get('baseline') != method:
            raise ValueError(f'Unexpected baseline identity in {path}')
        counts, keys = evaluate_records(payload['results'], gold, overrides, paths,
                                        set(scope['excluded_tables']))
        del payload
        if keys != expected_keys:
            raise ValueError(f'{method}: record cohort differs from CoCue')
        sha = digest(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'Results changed during evaluation: {path}')
        metrics[method] = {**counts, 'source': str(path), 'sha256': sha}
    metrics['cocue'] = {
        'n': len(expected_keys), 'correct': summary['full']['top1_correct'],
        'source': summary['protocol']['input'],
        'sha256': summary['protocol']['source_sha256'],
    }
    return {
        'protocol': {**summary['protocol'],
                     'correctness': 'Exact category match after catalog-level normalization; grades ignored',
                     'prediction_normalization': NORMALIZATION,
                     'catalog_source': str(CATALOG), 'catalog_sha256': digest(CATALOG)},
        'methods': metrics,
    }


def main():
    dest = evidence_directory()
    summary = json.loads((dest / 'summary.json').read_text(encoding='utf-8'))
    paths = catalog_paths()
    with (dest / 'record_comparison.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    keys = {(row['table_name'].lower(), row['record_id']) for row in rows}
    if len(keys) != len(rows) or len(keys) != summary['total_records']:
        raise ValueError('Invalid CoCue evaluation cohort')
    if any(canonical_category(row['full_label'], paths) != normalize_path(row['full_label'])
           for row in rows):
        raise ValueError('CoCue predictions require normalization; recompute its metrics first')
    payload = evaluate_baselines(summary, keys)
    (dest / 'baseline_top1.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for method, result in payload['methods'].items():
        print(f"{method}: {result['correct']}/{result['n']} = "
              f"{100 * result['correct'] / result['n']:.6f}%")


if __name__ == '__main__':
    main()
