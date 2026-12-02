"""CPU-only checks of the HW3 audit and analysis; no model measurements."""

import contextlib
import io
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import analyze_hw3
import buy_sell_ranker as hw2
import compare_hw3 as audit
import ranker
from runtime import LoggedGenerator
from test_ranker import IDS, fixture


class FixtureBackend:
    metadata = audit.RUNTIME

    def generate(self, prompt, max_new_tokens):
        return dict(text=json.dumps(IDS[1:11]), input_tokens=1, output_tokens=1, seconds=0)


class HW3Tests(unittest.TestCase):
    def test_buy_only_ignores_sell_events(self):
        assets, context = fixture()
        past_buy = ('2021-05-30', IDS[0], 'Buy')
        past_sell = ('2021-05-31', IDS[1], 'Sell')
        before = ranker.build_prompt(context, assets, {IDS[0]: 1}, [past_buy])
        after = ranker.build_prompt(context, assets, {IDS[0]: 1}, [past_buy, past_sell])
        both = hw2.build_prompt(context, assets, {IDS[0]: 1}, [past_buy, past_sell])
        self.assertEqual(before, after)
        instructions, payload = before.split('\n')
        buy_instructions, sell_instructions, both_payload = both.split('\n')
        self.assertEqual(instructions, buy_instructions)
        self.assertIn('SELL activity is separate', sell_instructions)
        decoded = json.loads(both_payload)
        del decoded['recent_sell_events_oldest_to_newest']
        self.assertEqual(decoded, json.loads(payload))

    def test_buy_only_artifact_contract_and_tamper_checks(self):
        assets, context = fixture()
        starter = SimpleNamespace(**runpy.run_path(str(audit.STARTER / 'starter.py')))
        protocol = {'users': ['u']}
        truth = {'u': {IDS[1]}}
        allowed = {'u': set(IDS)}
        baseline = {'u': {'cbf': IDS[:10]}}
        bundle = (starter, assets, {'u': {IDS[0]: 1}}, truth, {'u': context}, baseline,
                  {'u': [('2021-05-30', IDS[0], 'Buy')]}, None, protocol)
        with tempfile.TemporaryDirectory() as output:
            path = Path(output)
            args = SimpleNamespace(output_dir=path, history_events=15, shuffle_seed=None,
                                   prepare_only=True, on_invalid='fallback')
            ranker.run(args, bundle)
            args.prepare_only = False
            with contextlib.redirect_stdout(io.StringIO()):
                result = ranker.run(args, bundle, LoggedGenerator(FixtureBackend(), path),
                                    method='llmrank_buy_only')
            experiment = dict(status='evaluated', mode='full', history_mode='buy-only', model=hw2.MODEL,
                              requested_revision=hw2.REVISION, requested_device='cuda',
                              requested_cuda_dtype='float16', generation=audit.GENERATION,
                              history_events_per_operation=15, shuffle_seed=None, on_invalid='fallback',
                              protocol=protocol, runtime=result, wall_seconds=1, environment={})
            saved = path / 'experiment.json'
            hw2.write_json(saved, experiment)

            def verify():
                return audit.verify_run(path, bundle, 'buy-only', {'cbf': {'u': IDS[:10]}}, truth, allowed)

            run = verify()
            summary = analyze_hw3.describe(starter.ndcg10, run['rankings'], {'u': IDS[:10]}, truth,
                                           {'u': IDS}, {'u': run['responses'][0]}, 1)
            self.assertEqual(summary['nonempty_outcomes'], dict(improved=1, worse=0, tied=0))
            self.assertEqual(summary['changed_membership'], 1)
            experiment['requested_revision'] = 'mismatched'
            hw2.write_json(saved, experiment)
            with self.assertRaisesRegex(ValueError, 'experiment settings'):
                verify()
            experiment['requested_revision'] = hw2.REVISION
            hw2.write_json(saved, experiment)
            prompt_file = path / 'ranker_prompts.jsonl'
            row = json.loads(prompt_file.read_text())
            text, payload = row['prompt'].split('\n')
            decoded = json.loads(payload)
            decoded['candidate_assets'].reverse()
            row['prompt'] = text + '\n' + json.dumps(decoded, sort_keys=True)
            prompt_file.write_text(json.dumps(row) + '\n')
            with self.assertRaisesRegex(ValueError, 'prompt differs'):
                verify()
