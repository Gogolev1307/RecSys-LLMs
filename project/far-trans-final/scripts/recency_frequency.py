#!/usr/bin/env python3
"""Leakage-safe reranking of the *given* pre-cutoff candidate lists.

Uses only candidate order and historical BUY counts already present in prompts.jsonl.
Does not read evaluation labels or involve an LLM. Weight must be chosen on dev.
"""
import argparse
import csv
import json
import math
from pathlib import Path

FIELDS = ['method', 'user_id', 'rank', 'ISIN']

def rankings(source, weight, method):
    seen=set()
    result=[]
    for number, line in enumerate(source,1):
        if not line.strip():
            continue
        context=json.loads(line)
        uid=context['user_id']
        if uid in seen:
            raise ValueError(f'duplicate user_id: {uid}')
        seen.add(uid)
        candidates=context['candidate_ids']
        counts=context['buy_counts']
        if len(candidates)<10 or len(candidates)!=len(set(candidates)):
            raise ValueError(f'{uid}: invalid candidate list')
        if any(not isinstance(counts.get(c,0),int) or counts.get(c,0)<0 for c in candidates):
            raise ValueError(f'{uid}: invalid historical buy counts')
        # Original order is recency-ranked BUY first, popularity fill second.
        # A small deterministic bonus rewards historically repeated purchases.
        order=sorted(range(len(candidates)),
            key=lambda i:(i - weight*math.log1p(counts.get(candidates[i],0)),i))
        for rank,idx in enumerate(order[:10],1):
            result.append([method,uid,rank,candidates[idx]])
    if not seen: raise ValueError('no contexts')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--weight',type=float,default=2.0)
    p.add_argument('--method',default='recency_frequency')
    a=p.parse_args()
    if not math.isfinite(a.weight) or a.weight<0:
        p.error('weight must be finite and nonnegative')
    with a.prompts.open(encoding='utf-8') as f: rows=rankings(f,a.weight,a.method)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(FIELDS);writer.writerows(rows)
    print(json.dumps({'method':a.method,'users':len(rows)//10,'rows':len(rows),
        'weight':a.weight,'output':str(a.output)},indent=2))
if __name__=='__main__': main()
