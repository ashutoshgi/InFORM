#!/usr/bin/env python3
"""Portable launcher for the preserved 8-corpus training implementations.

Does not change scientific training logic. Both original scripts need an architecture
checkpoint and normalization JSON; these are supplied explicitly by the user.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    'lite': ROOT / 'research_archive/training/p03j_train_fmg2a_baseline_8corpus.py',
    'full': ROOT / 'research_archive/training/p03k_train_fmg2b_large_8corpus.py',
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=('lite', 'full'), required=True)
    p.add_argument('--corpus', action='append', required=True, help='Repeat NAME=/data/path')
    p.add_argument('--architecture-from', type=Path, required=True)
    p.add_argument('--normalization-json', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--batches-per-corpus', type=int)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if len(args.corpus) != 8:
        p.error('Expected eight --corpus arguments, one for each training corpus')
    for path in (args.architecture_from, args.normalization_json):
        if not path.is_file():
            p.error(f'Missing required file: {path}')
    for item in args.corpus:
        if '=' not in item or not Path(item.split('=',1)[1]).is_dir():
            p.error(f'Invalid corpus=directory: {item}')
    command = [sys.executable, str(SOURCE[args.model])]
    for item in args.corpus:
        command += ['--corpus',item]
    command += ['--architecture-from', str(args.architecture_from),
                '--normalization-json', str(args.normalization_json),
                '--output-root', str(args.output_root)]
    for field in ('epochs','batch_size','batches_per_corpus'):
        val = getattr(args,field)
        if val is not None:
            command += ['--'+field.replace('_','-'), str(val)]
    if args.dry_run:
        print(' '.join(command))
    else:
        subprocess.run(command, check=True)

if __name__ == '__main__':
    main()
