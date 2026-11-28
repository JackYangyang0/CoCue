"""Prepare, run and analyze two cached-pool controls; live inference is opt-in."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from mechanism_validation_core import (
    ROOT, VERSION, compact, fingerprint, load_bundle, make_jobs, prepare,
    validate_response, write_json,
)


@contextmanager
def exclusive_lock(work: Path):
    """OS releases the lock on crashes; a surviving .lock file is harmless."""
    work.mkdir(parents=True, exist_ok=True)
    handle = (work / '.run.lock').open('a+b')
    locked = False
    try:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            if handle.read(1) == b'':
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        yield
    finally:
        if locked:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def read_journal(path: Path, repair_tail: bool = False) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    offset = 0
    mode = 'r+b' if repair_tail else 'rb'
    with path.open(mode) as handle:
        lines = handle.readlines()
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('Journal entry is not an object')
            except (ValueError, UnicodeDecodeError):
                # Only an interrupted, unterminated final append is recoverable.
                if index == len(lines) - 1 and not line.endswith(b'\n'):
                    if repair_tail:
                        handle.seek(offset)
                        handle.truncate()
                    break
                raise ValueError(f'Corrupt response journal at line {index + 1}: {path}')
            rows.append(row)
            offset += len(line)
        if repair_tail and rows and lines and not lines[-1].endswith(b'\n') and offset == sum(map(len, lines)):
            handle.seek(0, os.SEEK_END)
            handle.write(b'\n')
    return rows


def config_for_run(path: Path, max_tokens: int, timeout: float) -> tuple[dict, dict]:
    from utils.config import load_config
    document = load_config(path)
    config = dict(document['qwen_local'])
    config.update(temperature=0.0, max_tokens=max_tokens, timeout=timeout,
                  disable_thinking=bool(config.get('consistency_disable_thinking', config.get('disable_thinking', True))))
    from llm.qwen_client import build_chat_endpoint
    provider = str(config.get('provider', 'openai_sdk')).lower()
    endpoint = (config.get('endpoint') or build_chat_endpoint(config.get('base_url', 'http://localhost:8000/v1'))
                if provider in ('requests', 'http', 'request') else config.get('base_url', 'http://localhost:8000/v1'))
    public = {'protocol': VERSION, 'model': config.get('model', 'qwen'), 'provider': provider,
              'temperature': 0.0, 'max_tokens': max_tokens, 'timeout': timeout,
              'disable_thinking': config['disable_thinking'], 'endpoint_sha256': fingerprint(endpoint)}
    return config, public


def request_key(job: dict, public: dict) -> str:
    return fingerprint({'messages': job['messages'], 'response_kind': job['kind'],
                        'candidate_count': job['count'], 'configuration': public})


def invoke_model(job: dict, config: dict) -> dict:
    """Use configured transport, capture actual usage, and disable hidden SDK retries."""
    from llm.qwen_client import QwenOpenAIClient, build_auth_headers, extract_chat_content, parse_json
    client = QwenOpenAIClient(config)
    started = time.monotonic()
    if client.client is None:
        import requests
        body = {'model': client.model, 'messages': job['messages'],
                'temperature': client.temperature, 'max_tokens': client.max_tokens}
        if client.disable_thinking:
            body['chat_template_kwargs'] = {'enable_thinking': False}
        response = requests.post(client.endpoint, headers=build_auth_headers(client.api_key),
                                 json=body, timeout=client.timeout)
        response.raise_for_status()
        data = response.json()
        content, usage = extract_chat_content(data), data.get('usage')
    else:
        try:
            completion = client.client.with_options(max_retries=0).chat.completions.create(
                model=client.model, messages=job['messages'], temperature=client.temperature,
                max_tokens=client.max_tokens,
                **({'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
                   if client.disable_thinking else {}))
            content = completion.choices[0].message.content or ''
            usage = completion.usage.model_dump() if completion.usage else None
        finally:
            client.client.close()
    # Retain raw response and usage even if schema validation fails below.
    result = {'content': content, 'usage': usage, 'elapsed_seconds': time.monotonic() - started}
    try:
        result['values'] = validate_response(parse_json(content), job['kind'], job['count'])
    except Exception as exc:
        result['validation_error'] = f'{type(exc).__name__}: {exc}'
    return result


def successful_responses(rows: list[dict]) -> dict:
    # A later failed retry must not hide a previously validated success.
    return {row['request_key']: row for row in rows if row.get('status') == 'ok'}


def run_stage(work: Path, stage: str, config: dict, public: dict, workers: int,
              attempts: int, budget: int, allow_llm: bool,
              invoke: Callable = invoke_model) -> dict:
    with exclusive_lock(work):
        manifest, groups, _, cases = load_bundle(work)
        jobs = make_jobs(groups, cases, stage)
        for job in jobs:
            job['request_key'] = request_key(job, public)
        # Identical request content, including original support probes, is sent once.
        unique = {job['request_key']: job for job in jobs}
        history = read_journal(work / 'responses.jsonl', repair_tail=allow_llm)
        successes = successful_responses(history)
        pending = [job for key, job in unique.items() if key not in successes]
        summary = {'stage': stage, 'jobs': len(jobs), 'unique_requests': len(unique),
                   'cached_successes': len(unique) - len(pending), 'pending_requests': len(pending),
                   'maximum_new_calls_this_run': min(len(pending) * attempts, budget) if budget else len(pending) * attempts,
                   'live_enabled': allow_llm, 'configuration': public}
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if not allow_llm:
            print('Dry run only. Add --allow-llm to send uncached requests.', flush=True)
            return summary
        plan = {'version': VERSION, 'bundle_files': manifest['files'], 'configuration': public,
                'jobs': [{k: v for k, v in job.items() if k != 'messages'} for job in jobs]}
        # Keep exact request instructions for reproducibility; inputs contain no GT.
        write_json(work / f'{stage}_plan.json', plan)
        write_json(work / f'{stage}_requests.json', {'configuration': public, 'jobs': jobs})
        call_count = 0
        def attempt_one(job: dict) -> dict:
            started = time.monotonic()
            row = {'request_key': job['request_key'], 'group_id': job['group_id'],
                   'variant': job['variant'], 'case_id': job['case_id'], 'stage': stage,
                   'timestamp': datetime.now(timezone.utc).isoformat(), 'status': 'error'}
            try:
                result = invoke(job, config)
                row.update(result)
                if result.get('validation_error'):
                    row['error'] = result['validation_error']
                else:
                    values = result['values']
                    field = 'relation' if job['kind'] == 'joint' else ('support_score' if job['kind'] == 'support' else 'penalty_score')
                    key = 'relations' if job['kind'] == 'joint' else 'scores'
                    validate_response({key: [{'candidate_index': i + 1, field: v} for i, v in enumerate(values)]}, job['kind'], job['count'])
                    row['status'] = 'ok'
            except Exception as exc:
                message = f'{type(exc).__name__}: {exc}'
                for secret in (config.get('api_key'), config.get('endpoint'), config.get('base_url')):
                    if secret and secret != 'EMPTY':
                        message = message.replace(str(secret), '[redacted]')
                row['error'] = message[:2000]
            row['elapsed_seconds'] = time.monotonic() - started
            return row
        with (work / 'responses.jsonl').open('a', encoding='utf-8') as journal:
            def save(row: dict, round_index: int) -> None:
                nonlocal call_count
                row['attempt_in_run'] = round_index + 1
                journal.write(compact(row) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
                call_count += 1
                if row['status'] == 'ok':
                    successes[row['request_key']] = row
                print(f"[{stage}] saved {call_count}: {row['variant']} {row['status']}; "
                      f"ready {sum(k in successes for k in unique)}/{len(unique)}", flush=True)
            for round_index in range(attempts):
                remaining = [job for job in pending if job['request_key'] not in successes]
                if budget:
                    remaining = remaining[:max(0, budget - call_count)]
                if not remaining:
                    break
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    queue = iter(remaining)
                    futures = set()
                    for _ in range(min(workers, len(remaining))):
                        futures.add(pool.submit(attempt_one, next(queue)))
                    try:
                        while futures:
                            done, _ = concurrent.futures.wait(futures, timeout=15,
                                                              return_when=concurrent.futures.FIRST_COMPLETED)
                            if not done:
                                print(f'[{stage}] waiting for {len(futures)} in-flight requests; saved {call_count} new responses', flush=True)
                            for future in done:
                                save(future.result(), round_index)
                                futures.remove(future)
                            for _ in range(len(done)):
                                next_job = next(queue, None)
                                if next_job is not None:
                                    futures.add(pool.submit(attempt_one, next_job))
                    except KeyboardInterrupt:
                        print('Stopping new requests; saving the few requests already in flight...', flush=True)
                        for future in futures:
                            if not future.cancel():
                                save(future.result(), round_index)
                        raise
        summary.update(new_calls=call_count, remaining_requests=sum(k not in successes for k in unique))
        write_json(work / f'{stage}_run_status.json', summary)
        return summary


def nonnegative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError('must be >= 0')
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'rerank', 'probes', 'analyze'])
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'outputs/mechanism_validation')
    parser.add_argument('--full', type=Path, default=ROOT / 'outputs/ablation-lastest/full/mysql_mcc_security_labels.jsonl')
    parser.add_argument('--inputs', type=Path, action='append', help='Cached baseline JSON containing original input; repeatable')
    parser.add_argument('--catalog', type=Path, default=ROOT / 'data/classification_rag.jsonl')
    parser.add_argument('--probes-per-group', type=nonnegative, default=4, help='GT-blind probe cap; 0 means all')
    parser.add_argument('--llm-config', type=Path, default=ROOT / 'config/llm_conf.yaml')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-tokens', type=int, default=1024)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--max-new-requests', type=nonnegative, default=0, help='Call budget including retries; 0 unlimited')
    parser.add_argument('--allow-llm', action='store_true', help='Required to send any request')
    args = parser.parse_args()
    if min(args.workers, args.max_tokens, args.timeout, args.attempts) <= 0:
        parser.error('workers, max-tokens, timeout and attempts must be positive')
    if args.stage == 'prepare':
        inputs = args.inputs or [ROOT / f'outputs/ablation-lastest/baselines/{name}/{name}.json'
                                 for name in ('baseline_rag', 'baseline_rule_based',
                                              'baseline_simple_rule_based', 'baseline_llm_direct')
                                 if (ROOT / f'outputs/ablation-lastest/baselines/{name}/{name}.json').exists()]
        if not inputs:
            parser.error('No baseline input cache found; pass --inputs FILE')
        result = prepare(args.work_dir, args.full, inputs, args.catalog,
                         args.probes_per_group)
        print(json.dumps({k: result[k] for k in ('records', 'scenarios', 'unique_request_groups',
                                               'probe_cases', 'automatic_probe_items', 'estimated_requests')}, ensure_ascii=False, indent=2))
    elif args.stage == 'analyze':
        from analyze_mechanism_validation import analyze
        result = analyze(args.work_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        config, public = config_for_run(args.llm_config, args.max_tokens, args.timeout)
        result = run_stage(args.work_dir, args.stage, config, public, args.workers,
                           args.attempts, args.max_new_requests, args.allow_llm)
        if result.get('remaining_requests', 0):
            print('Some requests remain incomplete. Repeat this command to resume.', file=sys.stderr)
            sys.exit(2)


if __name__ == '__main__':
    main()
