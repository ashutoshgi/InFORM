#!/usr/bin/env python3
"""Launch the portable InFORM training implementation with explicit paths.

Runs dry-run validation on CPU, but actual training needs a CUDA GPU.
The normalization JSON is produced by training/normalization_audit.py.
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPORA = ("Urban", "Delta", "Snow", "Galapagos", "Ganzi_Yushu", "Arabia_Yemen_Oman", "COMET_AHB", "EGMS")
SCRIPTS = {"full": ROOT / "training/train_inform.py", "lite": ROOT / "training/train_inform_lite.py"}

def build_command(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=sorted(SCRIPTS))
    p.add_argument("--corpus", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--normalization-json", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--resume-from", type=Path, help="G2B checkpoint only, from a trusted source")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--batches-per-corpus", type=int)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    dirs={}
    for spec in args.corpus:
        if "=" not in spec:
            p.error("--corpus must be NAME=DIR")
        name, folder=spec.split("=",1)
        if name not in CORPORA or name in dirs:
            p.error("Unexpected/duplicate corpus name: " + name)
        folder=Path(folder).expanduser().resolve()
        if not folder.is_dir():
            p.error("Corpus directory not found: " + str(folder))
        dirs[name]=folder
    if set(dirs) != set(CORPORA):
        p.error("Must supply exactly the eight corpora: " + ", ".join(CORPORA))
    if not args.normalization_json.is_file():
        p.error("Missing normalization JSON: " + str(args.normalization_json))
    if args.resume_from and args.model != "full":
        p.error("Resume is implemented for --model full only")
    if args.resume_from and not args.resume_from.is_file():
        p.error("Missing resume checkpoint: " + str(args.resume_from))
    cmd=[sys.executable, str(SCRIPTS[args.model])]
    for name in CORPORA:
        cmd += ["--corpus", f"{name}={dirs[name]}"]
    cmd += ["--normalization-json", str(args.normalization_json.resolve()),
            "--output-root", str(args.output_root.expanduser().resolve())]
    if args.resume_from:
        cmd += ["--resume-from",str(args.resume_from.resolve())]
    for key in ("epochs","batch_size","batches_per_corpus"):
        value=getattr(args,key)
        if value is not None:
            if value <= 0: p.error(key + " must be positive")
            cmd += ["--"+key.replace("_","-"),str(value)]
    return cmd,args.dry_run

def main():
    cmd,dry=build_command()
    if dry:
        print(shlex.join(cmd))
    else:
        subprocess.run(cmd,check=True)

if __name__ == "__main__":
    main()
