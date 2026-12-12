#!/usr/bin/env python3
"""Install the official instructor evaluation package locally, excluding it from Git."""
from pathlib import Path, PurePosixPath
import argparse, shutil, zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {'GSB_Final_Evaluation_Instructions.md', 'fkn_final_evaluate.py', 'users.txt', 'protocol.json', 'reference_metrics/predictions.csv', 'far_trans_starter/starter.py', 'far_trans_llm_baselines/ranker.py'}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('zip_path', type=Path)
    args = p.parse_args()
    target = ROOT / 'official'
    with zipfile.ZipFile(args.zip_path) as z:
        files = {}
        for entry in z.infolist():
            if entry.is_dir(): continue
            parts = PurePosixPath(entry.filename).parts
            if len(parts) < 2 or parts[0] != 'FAR_Trans_GSB_Final_433_v2':
                raise ValueError(f'Unexpected path in instructor ZIP: {entry.filename}')
            sub = PurePosixPath(*parts[1:])
            if any(part in ('..', '.', '') for part in sub.parts):
                raise ValueError(f'Unsafe archive path: {entry.filename}')
            files[str(sub)] = entry
        missing = REQUIRED - set(files)
        if missing: raise ValueError(f'Missing expected files: {sorted(missing)}')
        target.mkdir(parents=True,exist_ok=True)
        for path, entry in files.items():
            dest=target.joinpath(*PurePosixPath(path).parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as src, dest.open('wb') as out: shutil.copyfileobj(src,out)
    print(f'Installed {len(files)} official files to {target} (gitignored).')

if __name__ == '__main__': main()
