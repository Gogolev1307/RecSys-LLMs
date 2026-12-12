#!/usr/bin/env python3
"""Structural checks; official evaluator is still mandatory."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True)
 p.add_argument('--users-file',type=Path,required=True);p.add_argument('--expected-users',type=int,default=433)
 args=p.parse_args();users=[x.strip() for x in args.users_file.read_text().splitlines() if x.strip()]
 if len(users)!=args.expected_users or len(set(users))!=len(users):raise ValueError('Invalid user cohort')
 by=defaultdict(dict);methods=set();count=0
 with args.predictions.open(newline='',encoding='utf-8-sig') as f:
  reader=csv.DictReader(f)
  if reader.fieldnames!=['method','user_id','rank','ISIN']:raise ValueError('Invalid header')
  for row in reader:
   count+=1
   method,uid,rank,isin=row['method'],row['user_id'],row['rank'],row['ISIN']
   if not method or not isin or uid not in users or rank not in map(str,range(1,11)):
    raise ValueError('Malformed row '+str(count))
   if rank in by[uid]:raise ValueError('Duplicate rank')
   methods.add(method);by[uid][rank]=isin
 if len(methods)!=1 or set(by)!=set(users) or count!=args.expected_users*10:
  raise ValueError('Wrong methods/users/rows')
 if any(len(d)!=10 or len(set(d.values()))!=10 for d in by.values()):raise ValueError('Invalid distinct ranking')
 print(json.dumps({'valid_structure':True,'users':len(users),'rows':count,'method':next(iter(methods))}))
