#!/usr/bin/env python3
"""Paired BUY vs BUY/SELL Qwen inference on fixed recency candidates.

Reads only past-only prompts. Fallback retains the original candidate order.
This program requires a local compatible PyTorch/Transformers runtime and weights;
no model execution is claimed unless its log is actually present.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'official'/'far_trans_llm_baselines'))
from ranker import parse_ranking

def run(args):
    rows=[json.loads(line) for line in args.prompts.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len({r['user_id'] for r in rows})!=len(rows): raise ValueError('Duplicate users')
    if args.limit>0: rows=rows[:args.limit]
    args.output_dir.mkdir(parents=True,exist_ok=True)
    method='qwen_recency_'+args.variant
    meta={'method':method,'model':args.model,'variant':args.variant,'total_users':len(rows),
          'prompts_sha256':hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
          'generation_started':not args.prepare_only,
          'model_revision':args.revision,'max_new_tokens':args.max_new_tokens,
          'limit':args.limit,'fallback_policy':'original_recency_top10'}
    if args.prepare_only:
        (args.output_dir/'prepare_only.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(json.dumps(meta,indent=2));return
    from runtime import LocalGenerator,LoggedGenerator
    backend=LocalGenerator(str(Path(args.model).expanduser()) if args.model.startswith('~') else args.model,
                           args.revision,args.device,False)
    generator=LoggedGenerator(backend,args.output_dir)
    with (args.output_dir/'predictions.csv').open('w',newline='',encoding='utf-8') as csvf,\
         (args.output_dir/'responses.jsonl').open('w',encoding='utf-8') as logf:
        w=csv.writer(csvf);w.writerow(['method','user_id','rank','ISIN'])
        failures=0;repairs=0
        for index,r in enumerate(rows,1):
            allowed=r['candidate_ids'];raw=None;error=None;repair=False
            if len(set(allowed))!=len(allowed) or len(allowed)<10:raise ValueError('Invalid candidate set')
            try:
                res=generator.generate(r['prompt_'+args.variant],max_new_tokens=args.max_new_tokens)
                raw=res['text']
                ranked,repair=parse_ranking(raw,set(allowed))
            except (ValueError,TypeError,KeyError,RuntimeError) as exc:
                error=type(exc).__name__+': '+str(exc)
                ranked=allowed[:10];failures+=1
            repairs+=int(repair)
            logf.write(json.dumps({'user_id':r['user_id'],'raw_response':raw,'fallback':error is not None,
                                   'error':error,'repaired':repair,'ranked_ids':ranked},ensure_ascii=False)+'\n')
            w.writerows((method,r['user_id'],rank,isin) for rank,isin in enumerate(ranked,1))
            if index%20==0: print('completed',index,'of',len(rows),'fallbacks',failures,flush=True)
        meta.update({'raw_invalid_count':failures,'parse_repaired_count':repairs,'backend':generator.metadata})
    (args.output_dir/'run_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'completed_users':len(rows),'fallbacks':failures,'method':method}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompts',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--variant',choices=['buy','buy_sell'],required=True)
    p.add_argument('--model',default='~/qwen3-1.7b/model')
    p.add_argument('--revision',default=None)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='cuda')
    p.add_argument('--max-new-tokens',type=int,default=300)
    p.add_argument('--limit',type=int,default=0,help='Pilot only: number of users, 0=all')
    p.add_argument('--prepare-only',action='store_true')
    run(p.parse_args())
