"""Diagnose saved recommendations against held-out BUY labels (offline only)."""
from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import Counter

from compare_hw3 import add_inputs, validated


def describe(ndcg, rankings, reference, truth, candidates, responses, limit):
    rows = []
    reasons = Counter()
    for uid, ids in rankings.items():
        relevant = truth[uid]
        initial = reference[uid]
        record = responses[uid]
        if record['fallback']:
            reasons[record['error']] += 1
        score, before = ndcg(ids, relevant), ndcg(initial, relevant)
        delta = score - before
        rows.append(dict(user_id=uid, changed=ids != initial, membership_changed=set(ids) != set(initial),
                         ndcg_before=before, ndcg_after=score, delta=delta,
                         truth_count=len(relevant), candidate_hits=len(relevant.intersection(candidates[uid])),
                         top10_hits=len(relevant.intersection(ids)),
                         truth_isins=sorted(relevant), hits_in_order=[isin for isin in ids if isin in relevant],
                         ranking=ids, reference=initial, fallback=record['fallback'], error=record['error']))
    nonempty = [row for row in rows if row['truth_count']]
    improved = sorted((r for r in nonempty if r['delta'] > 1e-12), key=lambda r: -r['delta'])
    worse = sorted((r for r in nonempty if r['delta'] < -1e-12), key=lambda r: r['delta'])
    unchanged_score = [r for r in nonempty if math.isclose(r['delta'], 0, abs_tol=1e-12)]
    return {
        'users': len(rows), 'nonempty_truth_users': len(nonempty),
        'changed_top10': sum(r['changed'] for r in rows),
        'unchanged_top10': sum(not r['changed'] for r in rows),
        'changed_membership': sum(r['membership_changed'] for r in rows),
        'reordered_same_members': sum(r['changed'] and not r['membership_changed'] for r in rows),
        'changed_top10_among_nonempty': sum(r['changed'] for r in nonempty),
        'fallbacks': sum(reasons.values()), 'fallbacks_among_nonempty': sum(r['fallback'] for r in nonempty),
        'fallback_reasons': dict(reasons),
        'nonempty_outcomes': dict(improved=len(improved), worse=len(worse), tied=len(unchanged_score)),
        'coverage': dict(eligible_truth_user_asset_pairs=sum(r['truth_count'] for r in rows),
                         truth_pairs_retrieved_in_candidates=sum(r['candidate_hits'] for r in rows),
                         truth_pairs_recommended=sum(r['top10_hits'] for r in rows),
                         users_with_candidate_hit=sum(r['candidate_hits'] > 0 for r in rows),
                         users_with_top10_hit=sum(r['top10_hits'] > 0 for r in rows),
                         users_with_candidate_hit_but_no_top10_hit=sum(
                             r['candidate_hits'] > 0 and not r['top10_hits'] for r in rows),
                         distinct_assets_recommended=len({isin for ids in rankings.values() for isin in ids})),
        'examples': dict(improved=improved[:limit], worse=worse[:limit],
                         changed_but_tied=[r for r in unchanged_score if r['changed']][:limit],
                         top10_hit=[r for r in nonempty if r['top10_hits']][:limit],
                         candidate_miss=[r for r in nonempty if not r['candidate_hits']][:limit],
                         candidate_hit_but_top10_miss=[
                             r for r in nonempty if r['candidate_hits'] and not r['top10_hits']][:limit],
                         fallback=[r for r in nonempty + [r for r in rows if not r['truth_count']]
                                   if r['fallback']][:limit]),
    }


def analyze(bundle, truth, sell, buy, limit):
    starter, assets, _, _, contexts, _, _, _, protocol = bundle
    candidates = {uid: [row['id'] for row in c['candidate_assets']] for uid, c in contexts.items()}
    control = {uid: ids[:10] for uid, ids in candidates.items()}
    output = dict(cutoff=protocol['cutoff'], end_exclusive=protocol['end_exclusive'],
                  eligible_catalog_size=len(assets), buy_only_status='pending' if buy is None else 'evaluated')
    for name, run, reference in (
            ('buy_sell_vs_initial_cbf', sell, control),
            ('buy_only_vs_initial_cbf', buy, control),
            ('buy_sell_vs_buy_only', sell if buy else None, buy['rankings'] if buy else None)):
        if run is not None:
            output[name] = describe(starter.ndcg10, run['rankings'], reference, truth, candidates,
                                    {r['user_id']: r for r in run['responses']}, limit)
    if buy is not None:
        output['paired_fallbacks'] = dict(Counter(
            ('both' if b['fallback'] and s['fallback'] else 'buy_only' if b['fallback'] else
             'buy_sell' if s['fallback'] else 'neither')
            for b, s in zip(buy['responses'], sell['responses'], strict=True)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument('--examples', type=int, default=2, help='Maximum examples per category')
    args = parser.parse_args()
    if args.examples < 0:
        parser.error('--examples must be nonnegative')
    try:
        bundle, truth, _, sell, buy = validated(args)
        print(json.dumps(analyze(bundle, truth, sell, buy, args.examples), indent=2))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'Cannot analyze HW3 results: {exc}\n')


if __name__ == '__main__':
    main()
