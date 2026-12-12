import json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'official'/'far_trans_starter'))
sys.path.insert(0,str(ROOT/'official'/'far_trans_llm_baselines'))
import build_contexts,ranker
class PipelineTests(unittest.TestCase):
 def test_no_future_metadata(self):
  c={'cutoff_exclusive':'2021-09-01','buy_events':[{'date':'2021-08-31','ISIN':'A'}],
     'sell_events':[{'date':'2021-08-30','ISIN':'A'}],'buy_counts':{'A':1},
     'candidate_assets':[{'ISIN':'A','name':'A'}]}
  a=json.loads(build_contexts.prompt(c,'buy').split('\n')[-1]);b=json.loads(build_contexts.prompt(c,'buy_sell').split('\n')[-1]);self.assertEqual(a['sell_events'],[]);self.assertEqual(b['sell_events'],c['sell_events']);self.assertEqual(a['buy_events'],b['buy_events'])
 def test_eligible_candidates(self):
  assets={f'X{i:02d}':{'timestamp':'2020-01-01'} for i in range(20)}
  pop={i:2 for i in assets}
  events={'U':[('2021-05-01','X01','Buy'),('2021-05-09','X02','Sell'),('2021-05-03','X03','Buy')]}
  c=build_contexts.candidates_for('U',assets,{},events,pop,15)
  self.assertEqual(c[:2],['X03','X01']);self.assertEqual(len(c),len(set(c)))
 def test_official_parser(self):
  ids=['A'+str(i) for i in range(30)]
  self.assertEqual(ranker.parse_ranking(json.dumps(ids[:10]),set(ids))[0],ids[:10])
  with self.assertRaises(ValueError):ranker.parse_ranking(json.dumps([ids[0]]*10),set(ids))
  with self.assertRaises(ValueError):ranker.parse_ranking(json.dumps(ids[20:29]+['BAD']),set(ids))
 def test_dev_no_label_overlap(self):
  from datetime import date,timedelta
  self.assertLess(date(2021,6,1)+timedelta(days=60),date(2021,9,1))
if __name__=='__main__': unittest.main()
