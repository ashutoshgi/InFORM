# Training and reproduction

The original verified `p03j` (G2A / InFORM-lite), `p03k` (G2B / InFORM), and
`p03k ... v2_resume` (G2B continuation to epoch 25) scripts are preserved under
`research_archive/training/`. Public paths are **not** assumed.

`scripts/run_training.py` is a portable *launcher* for G2A and initial G2B
training that forwards explicit corpus roots, the architecture template and
normalization JSON to the original scripts. It does not rewrite the scientific
training implementation or generate missing prerequisites. Run `--help`.

Example (replace all eight corpus paths):

```bash
python scripts/run_training.py --model full \
 --corpus Urban=/data/Urban --corpus Delta=/data/Delta \
 --corpus Snow=/data/Snow --corpus Galapagos=/data/Galapagos \
 --corpus Ganzi_Yushu=/data/Ganzi_Yushu \
 --corpus Arabia_Yemen_Oman=/data/Arabia_Yemen_Oman \
 --corpus COMET_AHB=/data/COMET_AHB --corpus EGMS=/data/EGMS \
 --architecture-from /models/architecture_template.pt \
 --normalization-json /data/global_normalization.json \
 --output-root /results/inform --dry-run
```

To recreate epoch 25, inspect the original resume training program and its
Slurm script first. The launcher does not yet provide a verified resume path.
A full rerun requires original data, preprocessing, training environment,
random seeds, preprocessing choices, and research compute; equivalence is not
automatically guaranteed. Internal training scripts may contain historical
ARC paths, clearly distinguished from the supported CLI launcher.
