"""Build and byte-check an allowlisted Colab upload using the original HW2 ZIP."""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from compare_hw3 import ARCHIVE_PREFIX, FULL_FILES, STARTER


ROOT = STARTER.parent.parent
LLM = Path('project/far-trans-llm')
CLASSICAL = Path('project/far-trans')
DATA = CLASSICAL / 'data/session1/FAR-Trans'
BASELINE = CLASSICAL / 'outputs/hw2_baseline'
LOCAL = (
    Path('LICENSE'), CLASSICAL / 'starter.py',
    *(LLM / name for name in ('buy_sell_ranker.py', 'ranker.py', 'runtime.py', 'data_adapter.py',
                              'compare_hw2.py', 'compare_hw3.py', 'analyze_hw3.py', 'run_hw3.py',
                              'COLAB_HW3.md')),
    *(DATA / name for name in ('README.txt', 'transactions.csv', 'asset_information.csv',
                               'customer_information.csv', 'close_prices.csv')),
    *(BASELINE / name for name in ('protocol.json', 'contexts.jsonl', 'predictions.csv',
                                   'per_user.csv', 'metrics.json')),
)


def build(source, output):
    with zipfile.ZipFile(source) as hw2:
        if len(set(hw2.namelist())) != len(hw2.namelist()) or hw2.testzip() is not None:
            raise ValueError('HW2 archive is corrupt or has duplicate members')
        members = {str(path): (ROOT / path).read_bytes() for path in LOCAL}
        members.update({str(LLM / ARCHIVE_PREFIX / name): hw2.read(ARCHIVE_PREFIX + name)
                        for name in FULL_FILES})
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, content in members.items():
            bundle.writestr(name, content)
    with zipfile.ZipFile(output) as bundle:
        if bundle.namelist() != list(members) or any(
                bundle.read(name) != content for name, content in members.items()):
            raise ValueError('Bundle did not pass allowlist and byte verification')
    return len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--buy-sell-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / LLM / 'outputs/hw3_colab_bundle.zip')
    args = parser.parse_args()
    try:
        count = build(args.buy_sell_zip, args.output)
        print(f'Verified {count} allowlisted files in {args.output} ({args.output.stat().st_size:,} bytes)')
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'Cannot build HW3 bundle: {exc}\n')


if __name__ == '__main__':
    main()
