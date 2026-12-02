"""Verify the frozen FAR-Trans ablation and report only measured results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import zipfile
from argparse import Namespace
from pathlib import Path

import buy_sell_ranker as hw2
import data_adapter
import ranker
from compare_hw2 import BASE_METHODS, json_lines, load, require


STARTER = hw2.BASELINE.parent.parent
DATA = STARTER / 'data/session1/FAR-Trans'
CUTOFF, END = '2021-06-01', '2021-07-01'
CONTROL = 'candidate_order_first10'
GENERATION = dict(max_new_tokens=512, context_limit=8192, do_sample=False,
                  thinking=False, trust_remote_code=False)
RUNTIME = dict(model=hw2.MODEL, requested_revision=hw2.REVISION, resolved_revision=hw2.REVISION,
               device='cuda', dtype='torch.float16', gpu_name='Tesla T4', gpu_capability=[7, 5],
               transformers_version='4.57.6', tokenizer_class='Qwen2TokenizerFast',
               context_limit=8192, do_sample=False, thinking=False)
FULL_FILES = ('experiment.json', 'run_manifest.json', 'metrics.json', 'per_user.json',
              'predictions.csv', 'ranker_prompts.jsonl', 'generations.jsonl',
              'final_responses.jsonl', 'ranker_responses.jsonl')
ARCHIVE_PREFIX = 'outputs/hw2_buy_sell_full/'


def load_split(data_dir, baseline_dir):
    bundle = data_adapter.load(Namespace(starter_dir=STARTER, data_dir=data_dir, cutoff=CUTOFF,
                                        horizon_days=30, max_users=100, candidate_count=50))
    hw2.freeze_candidates(bundle, baseline_dir)
    return bundle


def add_inputs(parser):
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--baseline-dir', type=Path, default=hw2.BASELINE)
    saved = parser.add_mutually_exclusive_group(required=True)
    saved.add_argument('--buy-sell-zip', type=Path, help='Original HW2 Colab results archive')
    saved.add_argument('--buy-sell-dir', type=Path, help='Unpacked HW2 full run')
    parser.add_argument('--buy-only-dir', type=Path, help='Completed HW3 full run')


def predictions(directory, users, methods, allowed):
    rankings = {method: {} for method in methods}
    with (directory / 'predictions.csv').open('r', encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == ['method', 'user_id', 'rank', 'ISIN'], 'Unexpected prediction schema')
        for row in reader:
            method, uid = row['method'], row['user_id']
            require(method in rankings and uid in allowed, 'Unexpected prediction method or user')
            ids = rankings[method].setdefault(uid, [])
            require(int(row['rank']) == len(ids) + 1 and len(ids) < 10
                    and row['ISIN'] in allowed[uid] and row['ISIN'] not in ids,
                    f'Invalid or duplicate prediction row: {method}/{uid}')
            ids.append(row['ISIN'])
    for method, by_user in rankings.items():
        require(list(by_user) == users and all(len(ids) == 10 for ids in by_user.values()),
                f'Incomplete or out-of-order predictions for {method}')
    return rankings


def same_record(saved, expected):
    return saved.keys() == expected.keys() and all(
        math.isclose(saved[key], value, rel_tol=1e-12, abs_tol=1e-15)
        if type(value) is float else saved[key] == value for key, value in expected.items())


def verify_scores(starter, rankings, truth, saved_rows, saved_metrics):
    rows = {}
    for row in saved_rows:
        key = (row['method'], row['user_id'])
        require(key not in rows, f'Duplicate per-user metric: {key}')
        rows[key] = row
    require(set(saved_metrics) == set(rankings), 'Unexpected metric methods')
    for method, by_user in rankings.items():
        records = []
        for uid, ids in by_user.items():
            record = dict(method=method, user_id=uid, relevant_count=len(truth[uid]),
                          ndcg_at_10=starter.ndcg10(ids, truth[uid]))
            require(same_record(rows.pop((method, uid)), record), f'Per-user truth/score differs: {method}/{uid}')
            records.append(record)
        require(same_record(saved_metrics[method], starter.aggregate(records)), f'Metrics differ: {method}')
    require(not rows, 'Unexpected per-user metrics')


def verify_prompts(directory, bundle, mode, users):
    _, assets, history, _, contexts, _, events, _, _ = bundle
    builder = hw2.build_prompt if mode == 'buy-sell' else ranker.build_prompt
    rows = json_lines(directory, 'ranker_prompts.jsonl')
    require([row['user_id'] for row in rows] == users, f'{mode}: unexpected prompt users or order')
    for row in rows:
        uid = row['user_id']
        expected = builder(contexts[uid], assets, history[uid], events.get(uid, ()), 15, None)
        require(row['prompt'] == expected, f'{mode}/{uid}: prompt differs from frozen as-of inputs')
    return [row['prompt'] for row in rows]


def verify_run(directory, bundle, mode, classical, truth, allowed):
    starter, _, _, _, contexts, _, _, _, protocol = bundle
    users = protocol['users']
    method = 'llmrank_' + mode.replace('-', '_')
    experiment = load(directory, 'experiment.json')
    require(all(experiment[key] == value for key, value in dict(
        status='evaluated', mode='full', history_mode=mode, model=hw2.MODEL,
        requested_revision=hw2.REVISION, requested_device='cuda', requested_cuda_dtype='float16',
        generation=GENERATION, history_events_per_operation=15, shuffle_seed=None, on_invalid='fallback',
        protocol=protocol).items()), f'{mode}: experiment settings or protocol mismatch')
    manifest = load(directory, 'run_manifest.json')
    runtime = experiment['runtime']
    require(manifest == dict(protocol, method=method, runtime=runtime, failures=manifest['failures']),
            f'{mode}: manifest differs from experiment/frozen protocol')
    require(all(runtime[key] == value for key, value in RUNTIME.items())
            and runtime['shuffle_seed'] is None and runtime['history_events'] == 15
            and runtime['response_log'] == 'final_responses.jsonl', f'{mode}: runtime settings mismatch')
    prompts = verify_prompts(directory, bundle, mode, users)
    saved = predictions(directory, users, (*classical, CONTROL, method), allowed)
    require(all(saved[key] == ids for key, ids in classical.items()), f'{mode}: classical rankings differ')
    candidate_lists = {uid: ranker.candidate_ids(contexts[uid]) for uid in users}
    require(saved[CONTROL] == {uid: ids[:10] for uid, ids in candidate_lists.items()} == classical['cbf'],
            f'{mode}: candidate-order control differs')
    metrics = load(directory, 'metrics.json')
    verify_scores(starter, saved, truth, load(directory, 'per_user.json'), metrics)
    responses = json_lines(directory, 'final_responses.jsonl')
    history = json_lines(directory, 'ranker_responses.jsonl')
    require([r['user_id'] for r in responses] == users and history[-len(users):] == responses,
            f'{mode}: final response logs are incomplete or not in order')
    generations = iter(json_lines(directory, 'generations.jsonl'))
    failures, repairs, cached, fresh, fresh_seconds = [], 0, 0, 0, 0.0
    # A generation-time exception can produce a fallback without a generation record.
    for response, prompt in zip(responses, prompts, strict=True):
        uid = response['user_id']
        ids = candidate_lists[uid]
        raw = response['raw_response']
        repaired = False
        if raw is not None:
            generation = next(generations, None)
            settings = generation['settings'] if generation is not None else {}
            require(generation is not None and generation['prompt'] == prompt
                    and generation['max_new_tokens'] == GENERATION['max_new_tokens']
                    and all(runtime[key] == value for key, value in settings.items())
                    and RUNTIME.keys() <= settings.keys() and generation['response']['text'] == raw,
                    f'{mode}/{uid}: generated response/prompt/settings mismatch')
            descriptor = {key: generation[key] for key in ('prompt', 'settings', 'max_new_tokens')}
            require(generation['cache_key'] == hashlib.sha256(
                json.dumps(descriptor, sort_keys=True).encode()).hexdigest(), 'Generation key mismatch')
            elapsed = generation['response']['seconds']
            require(math.isfinite(elapsed) and elapsed >= 0, 'Invalid generation timing')
            if generation['cache_hit']:
                cached += 1
            else:
                fresh += 1
                fresh_seconds += elapsed
            try:
                expected, repaired = ranker.parse_ranking(raw, set(ids))
                error = None
            except ValueError as exc:
                error = f'ValueError: {exc}'
        else:
            error = response['error']
            require(bool(error), f'{mode}/{uid}: missing response without an error')
        if error is not None:
            expected = ids[:10]
            failures.append({key: response[key] for key in
                             ('user_id', 'raw_response', 'parse_repaired', 'fallback', 'error')})
        repairs += int(repaired)
        require(response['fallback'] == (error is not None) and response['error'] == error
                and response['parse_repaired'] == repaired and response['ranked_ids'] == expected
                and response['raw_invalid_count'] == len(failures) and response['parse_repair_count'] == repairs
                and saved[method][uid] == expected, f'{mode}/{uid}: fallback or ranking does not reconcile')
    require(next(generations, None) is None and manifest['failures'] == failures
            and (runtime['raw_invalid_count'], runtime['parse_repair_count'], runtime['cache_hits'],
                 runtime['new_calls']) == (len(failures), repairs, cached, fresh),
            f'{mode}: failure/repair/generation counts do not reconcile')
    wall = experiment['wall_seconds']
    require(math.isfinite(wall) and wall > 0, f'{mode}: missing run timing')
    return dict(method=method, metrics=metrics, rankings=saved[method], responses=responses,
                wall=wall, fresh_seconds=fresh_seconds, runtime=runtime, environment=experiment['environment'])


def validated(args):
    bundle = load_split(args.data_dir, args.baseline_dir)
    starter, _, _, labels, contexts, _, _, _, protocol = bundle
    users = protocol['users']
    allowed = {uid: set(contexts[uid]['eligible_asset_ids']) for uid in users}
    truth = {uid: labels.get(uid, set()) & allowed[uid] for uid in users}
    classical = predictions(args.baseline_dir, users, BASE_METHODS, allowed)
    baseline = load(args.baseline_dir, 'metrics.json')
    require(baseline['protocol_hash'] == protocol['baseline_protocol_hash'], 'Baseline metrics protocol differs')
    with (args.baseline_dir / 'per_user.csv').open(newline='', encoding='utf-8') as stream:
        rows = [dict(row, relevant_count=int(row['relevant_count']), ndcg_at_10=float(row['ndcg_at_10']))
                for row in csv.DictReader(stream)]
    verify_scores(starter, classical, truth, rows, baseline['methods'])
    if args.buy_sell_zip:
        with zipfile.ZipFile(args.buy_sell_zip) as archive:
            require(len(archive.namelist()) == len(set(archive.namelist())) and archive.testzip() is None,
                    'Duplicate or corrupt member in HW2 archive')
            sell = verify_run(zipfile.Path(archive, ARCHIVE_PREFIX), bundle, 'buy-sell', classical, truth, allowed)
    else:
        sell = verify_run(args.buy_sell_dir, bundle, 'buy-sell', classical, truth, allowed)
    buy = (verify_run(args.buy_only_dir, bundle, 'buy-only', classical, truth, allowed)
           if args.buy_only_dir else None)
    return bundle, truth, baseline['methods'], sell, buy


def report(baseline, sell, buy):
    print('| Method | All users | Nonempty truth | nDCG@10 all | nDCG@10 nonempty | Fallbacks | Wall time |')
    print('|---|---:|---:|---:|---:|---:|---|')

    def row(name, metric, fallbacks, wall):
        print(f"| {name} | {metric['users']} | {metric['nonempty_truth_users']} | "
              f"{metric['ndcg_at_10']:.4f} | {metric['ndcg_at_10_nonempty']:.4f} | {fallbacks} | {wall} |")

    for method, name in BASE_METHODS.items():
        row(name, baseline[method], '—', 'Shared baseline run')
    row('Initial CBF order', sell['metrics'][CONTROL], '—', 'Same saved CBF ranking')
    for name, result in (('BUY-only LLM', buy), ('BUY+SELL LLM', sell)):
        if result is None:
            print(f'| {name} | — | — | Pending | Pending | — | Pending GPU run |')
        else:
            row(name, result['metrics'][result['method']], result['runtime']['raw_invalid_count'],
                f"{result['wall']:.2f} s")
    print('\nArchived combined baseline wall time: 3.80 s (local; not per method).')
    print('LLM scores include CBF fallbacks. Empty-truth users count as zero in the all-user mean.')
    for name, result in (('BUY-only', buy), ('BUY+SELL', sell)):
        if result is not None:
            rt = result['runtime']
            print(f"- {name}: {rt['new_calls']} fresh generations ({result['fresh_seconds']:.2f} s total), "
                  f"{rt['cache_hits']} cache hits, {rt['parse_repair_count']} parser repairs. "
                  f"Wall time is observed, not a cold-run benchmark.")
    if buy is not None:
        a, b = sell['metrics'][sell['method']], buy['metrics'][buy['method']]
        print(f"\nBUY+SELL minus BUY-only: {a['ndcg_at_10'] - b['ndcg_at_10']:+.4f} (all), "
              f"{a['ndcg_at_10_nonempty'] - b['ndcg_at_10_nonempty']:+.4f} (nonempty).")
        for key in ('torch_version', 'cuda_version'):
            if sell['runtime'][key] != buy['runtime'][key]:
                print(f"- Environment drift ({key}): HW2 {sell['runtime'][key]}, HW3 {buy['runtime'][key]}.")
        for key in ('tokenizers', 'huggingface-hub', 'safetensors'):
            old, new = (r['environment']['dependencies'][key] for r in (sell, buy))
            if old != new:
                print(f'- Environment drift ({key}): HW2 {old}, HW3 {new}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    args = parser.parse_args()
    try:
        _, _, baseline, sell, buy = validated(args)
        report(baseline, sell, buy)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'Cannot verify HW3 results: {exc}\n')


if __name__ == '__main__':
    main()
