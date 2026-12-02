"""Launch the matched BUY-only preparation, T4 smoke, or full evaluation."""
from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path

import buy_sell_ranker as hw2
from compare_hw2 import smoke_timing
from compare_hw3 import CUTOFF, DATA, GENERATION, RUNTIME, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare-only', 'smoke', 'full'))
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--baseline-dir', type=Path, default=hw2.BASELINE)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--smoke-dir', type=Path, default=Path('outputs/hw3_buy_only_smoke'))
    args = parser.parse_args()
    output = args.output_dir or Path(f"outputs/hw3_buy_only_{args.stage.replace('-', '_')}")
    if args.stage != 'prepare-only':
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != RUNTIME['gpu_name']:
            parser.error('Select a Colab Tesla T4 GPU; no CPU or alternative GPU fallback')
        if importlib.metadata.version('transformers') != RUNTIME['transformers_version']:
            parser.error('Install transformers==4.57.6 for this matched run')
    if args.stage == 'full':
        try:
            smoke = load(args.smoke_dir, 'experiment.json')
            runtime = smoke['runtime']
            if not (smoke['status'] == 'valid_real_inference' and smoke['mode'] == 'smoke'
                    and smoke['history_mode'] == 'buy-only' and smoke['generation'] == GENERATION
                    and len(smoke['protocol']['users']) == 1 and runtime['new_calls'] == 1
                    and runtime['raw_invalid_count'] == 0
                    and all(runtime[key] == value for key, value in RUNTIME.items())
                    and runtime['torch_version'] == torch.__version__ and runtime['cuda_version'] == torch.version.cuda):
                raise ValueError('Expected a valid matched BUY-only smoke on this software stack')
        except (OSError, KeyError, ValueError) as exc:
            parser.error(f'Run the BUY-only smoke first: {exc}')
    result = hw2.main([
        '--' + args.stage, '--history-mode', 'buy-only', '--device', 'cuda', '--cuda-dtype', 'float16',
        '--model', hw2.MODEL, '--revision', hw2.REVISION, '--on-invalid', 'fallback',
        '--cutoff', CUTOFF, '--horizon-days', '30', '--max-users', '100', '--candidate-count', '50',
        '--baseline-dir', str(args.baseline_dir), '--data-dir', str(args.data_dir),
        '--output-dir', str(output), *(['--allow-download'] if args.stage == 'smoke' else []),
    ])
    if args.stage == 'smoke':
        smoke_timing(output)
    return result


if __name__ == '__main__':
    raise SystemExit(main())
