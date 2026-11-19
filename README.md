# InFORM: InSAR Foundation Model

**Public GitHub release candidate v0.3. This folder is not a published release.**

InFORM is a time-aware Transformer for InSAR LOS displacement histories.
The main InFORM model yields 128-D pooled embeddings; InFORM-lite yields 64-D
embeddings. The model also has acquisition-specific hidden states and a
reconstruction decoder. See the manuscript for training and scientific scope.

## Start here

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/audit_checkpoint.py /your/models/inform_v1.0.pt
python scripts/verify_against_original.py --checkpoint /your/models/inform_v1.0.pt
```

The validated epoch-25 InFORM checkpoint SHA256 is
`d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4`.
No model weights or global data are included in this ZIP.

## Global embedding pilot

```bash
python -m pip install -r requirements-embeddings.txt
python scripts/extract_global_embeddings.py \
 --input-root /data/standardized_netcdf \
 --output-root /results/inform_embeddings_pilot \
 --checkpoint /models/inform_v1.0.pt \
 --window-policy annual-four-year --format parquet \
 --max-products 1 --batch-size 512 --device cpu
```

For full options run `python scripts/extract_global_embeddings.py --help`.
The program does not subsample points. A product's original directory hierarchy
is preserved in output. It generates a manifest with source product name,
checkpoint hash, time-window parameters and per-shard checksums. The output
has coordinate columns but does **not** yet have OGC GeoParquet geometry metadata.
See `docs/GLOBAL_EMBEDDINGS.md` for format, policy, and validation limitations.

## Training

Original final training and resume scripts are preserved under
`research_archive/training`. `scripts/run_training.py` wraps the original
G2A and G2B initial training code with caller-provided corpus, normalization,
architecture template and output paths. It cannot bootstrap those data and
checkpoint prerequisites automatically. See `docs/TRAINING.md`.

## Repository structure

- `inform/`: portable PyTorch architecture, timestamp features and normalization.
- `scripts/`: checkpoint audit, model parity, global embedding export,
  and portable training launcher.
- `research_archive/`: selected **historical**, unmodified original scripts.
  They retain legacy ARC/local paths, and are NOT fully portable APIs.
- `tests/`: fast architecture, feature, and exporter tests.
- `docs/`: global embedding policy, data provenance, and release checklist.

## Status

The model parity test previously returned 0.0 maximum differences in model
reconstruction and embedding on test inputs with the final checkpoint. The v0.3
global exporter is new and still requires representative-product validation.
No GitHub repository, public embeddings, or hosted weights are claimed to have
been published by this ZIP. Dataset and derivative-embedding licenses remain
pending a source-by-source audit.
