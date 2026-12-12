#!/usr/bin/env python3
"""DEV ONLY: diagnostic upper bound for a fixed candidate pool; never use labels in prompts."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'official'/'far_trans_starter'))
import starter
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True)
 p.add_argument('--contexts',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();cfg=json.loads(a.config.read_text())
 if cfg['mode']!='dev':raise ValueError('Never inspect official evaluation truth through this script')
 _,_,_,truth,_,_=starter.load_data(a.data_dir,cfg['cutoff'],cfg['horizon_days'])
 rr=[json.loads(line) for line in a.contexts.read_text().splitlines() if line.strip()]
 overlap=[];oracle=[]; baseline=[]
 for x in rr:
  t=truth.get(x['user_id'],set());c=x['candidate_ids']; matches=[i for i in c if i in t]
  overlap.append({'user':x['user_id'],'candidate_hits':len(matches),'truth_size':len(t)})
  # The label-informed candidate ordering is an unattainable ORACLE, never a recommendable method.
  oracle.append(starter.ndcg10((matches + [i for i in c if i not in t])[:10],t))
  baseline.append(starter.ndcg10(x['baseline_top10'],t))
 result={'dev_only':True,'candidate_count':cfg['candidate_count'],
         'users':len(rr),'users_with_candidate_hit':sum(int(x['candidate_hits']>0) for x in overlap),
         'fraction_with_candidate_hit':sum(int(x['candidate_hits']>0) for x in overlap)/len(rr),
         'mean_truth_hits_in_candidates':sum(x['candidate_hits'] for x in overlap)/len(rr),
         'mean_ndcg_baseline':sum(baseline)/len(rr),
         'mean_ndcg_oracle_upper_bound':sum(oracle)/len(rr),
         'note':'Oracle uses development truth for an upper bound only; not a deployable method.'}
 a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
