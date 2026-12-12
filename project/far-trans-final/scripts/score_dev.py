#!/usr/bin/env python3
"""Score development-only predictions, never official holdout for tuning."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'official'/'far_trans_starter'))
import starter

def run(args):
    params=json.loads(args.config.read_text())
    if params['mode']!='dev':raise ValueError('This tool is restricted to development only')
    cutoff=params['cutoff'];horizon=params['horizon_days']
    from datetime import date,timedelta
    if date.fromisoformat(cutoff)+timedelta(days=horizon)>date(2021,9,1):
        raise ValueError('Development period overlaps official holdout')
    assets,profiles,history,truth,end,_=starter.load_data(args.data_dir,cutoff,horizon)
    users=[s.strip() for s in args.users_file.read_text().splitlines() if s.strip()]
    if len(set(users))!=len(users): raise ValueError('Duplicate dev users')
    ranks={}
    for path in args.predictions:
        with path.open(newline='',encoding='utf-8-sig') as f:
            rd=csv.DictReader(f)
            if rd.fieldnames!=['method','user_id','rank','ISIN']:raise ValueError('Wrong header: '+str(path))
            for row in rd:
                method,uid,rnk,isin=row['method'],row['user_id'],int(row['rank']),row['ISIN']
                if uid not in users or isin not in assets or not 1<=rnk<=10:raise ValueError('Out of protocol')
                key=(method,uid)
                if rnk in ranks.setdefault(key,{}):raise ValueError('Duplicate rank '+str(key))
                ranks[key][rnk]=isin
    methods=sorted({method for method,uid in ranks})
    args.output_dir.mkdir(parents=True,exist_ok=True)
    metrics={}
    with (args.output_dir/'per_user.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['method','user_id','relevant_count','ndcg_at_10'])
        writer.writeheader()
        for method in methods:
            records=[]
            # allow *explicit* smoke test pilot only when flag set
            observed=[uid for uid in users if (method,uid) in ranks]
            if not args.allow_partial and len(observed)!=len(users):
                raise ValueError(f'{method}: expected {len(users)} users, got {len(observed)}')
            for uid in observed:
                by_rank=ranks[(method,uid)]
                if set(by_rank)!=set(range(1,11)) or len(set(by_rank.values()))!=10:raise ValueError('Invalid ranks '+uid)
                ranking=[by_rank[i] for i in range(1,11)]
                relevant=truth.get(uid,set())
                ndcg=starter.ndcg10(ranking,relevant)
                record={'method':method,'user_id':uid,'relevant_count':len(relevant),'ndcg_at_10':ndcg}
                writer.writerow(record)
                records.append(record)
            metrics[method]=starter.aggregate(records)
    meta={'cutoff':cutoff,'end_exclusive':end,'cohort_users':len(users),'metrics':metrics,
          'partial_scores_not_comparable':bool(args.allow_partial),
          'prediction_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in args.predictions}}
    (args.output_dir/'metrics.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({k:round(v['ndcg_at_10'],6) if v['ndcg_at_10'] is not None else None
                      for k,v in metrics.items()},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--users-file',type=Path,required=True)
    p.add_argument('--predictions',type=Path,nargs='+',required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true',help='Pilot only; do not compare partial metrics')
    run(p.parse_args())
