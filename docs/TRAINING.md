# Training InFORM from standardized InSAR data

Training uses eight balanced InSAR corpora, global robust normalization, spatially blocked train/validation/test splits and masked displacement reconstruction. The public implementations in `training/` are based on the original G2A and G2B programs, with an optional architecture template instead of a compulsory workstation-specific template checkpoint.

## Prerequisites

* A CUDA GPU and sufficient GPU RAM for the chosen training batch size. The original full model was trained on a high-memory GPU; the full configuration is not expected to run on a 4 GB GPU.
* Prepared NetCDF products following [data conventions](GLOBAL_EMBEDDINGS.md).
* The global robust-normalization JSON produced from the intended training data. Generate it with `python training/normalization_audit.py --help` and inspect the saved distribution statistics.
* Eight directories with the original corpus identifiers. Source dataset licensing and preprocessing are separate from the model training workflow.

## Dry run

Replace the placeholder paths with real corpus directories. `--dry-run` validates names, directories, and normalization metadata without starting GPU training.

```bash
python scripts/run_training.py --model full \
  --corpus Urban=/data/Urban --corpus Delta=/data/Delta \
  --corpus Snow=/data/Snow --corpus Galapagos=/data/Galapagos \
  --corpus Ganzi_Yushu=/data/Ganzi_Yushu \
  --corpus Arabia_Yemen_Oman=/data/Arabia_Yemen_Oman \
  --corpus COMET_AHB=/data/COMET_AHB --corpus EGMS=/data/EGMS \
  --normalization-json /data/normalization.json \
  --output-root /results/InFORM --epochs 25 --dry-run
```

Remove `--dry-run` to train. Use `--model lite` for the smaller model. For the main model, `--resume-from` accepts a **trusted** G2B training checkpoint containing model, optimizer and scheduler states. Avoid using a compact inference-only checkpoint as a resume source.

## Limitations

This code retains original scientific training choices and requires real-data end-to-end testing on an independent machine. Numerical parity of inference does not prove identical retraining results. Random sampling and accelerator behavior may affect exact weight reproducibility. The original checkpoint and source archives used for the manuscript remain separate.
