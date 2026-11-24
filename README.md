# InFORM

**InSAR Foundation Model for Observation and Risk Monitoring**

InFORM is a time-aware Transformer for interferometric synthetic aperture radar (InSAR) line-of-sight displacement time series. The main InFORM model produces 128-dimensional sequence embeddings; InFORM-lite produces 64-dimensional embeddings. The models also reconstruct displacement observations. Details of the training data and scientific evaluation are described in the associated manuscript.

**Status:** Private pre-release repository. The main InFORM model was checkpointed at epoch 25. A complete global Float16 embedding archive has been generated on Virginia Tech ARC but has not yet been publicly hosted. Scientific validation, data redistribution rights, and software licensing are still being finalized.

## Installation

```bash
python -m pip install -r requirements.txt
```

For embedding export in Parquet format:

```bash
python -m pip install -r requirements-embeddings.txt
```

## Check a downloaded checkpoint

```bash
python scripts/audit_checkpoint.py /path/to/inform_v1.0.pt
```

The validated final InFORM checkpoint was selected at epoch 25; SHA-256:
`d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4`.

## Extract embeddings

```bash
python scripts/extract_global_embeddings.py \
  --input-root /path/to/standardized_netcdf \
  --output-root /path/to/output_embeddings \
  --checkpoint /path/to/inform_v1.0.pt \
  --window-policy annual-four-year \
  --format parquet \
  --max-products 1 \
  --batch-size 512 \
  --device cpu
```

This portable Parquet/NPZ exporter is separate from the ARC production exporter, which generated the global Float16 HDF5 archive. Its four-year window behavior and input-unit assumptions are not interchangeable with the ARC pipeline. Input products must match the documented time, coordinate, displacement-unit and missing-data conventions. See [Embedding data format](docs/GLOBAL_EMBEDDINGS.md). The exporter writes product-specific Parquet shards and an accompanying manifest. The exported tables have coordinate columns, but are not yet OGC GeoParquet files.

## Downloads

- **Pretrained weights:** Link will be added after the model release.
- **Global embeddings:** 574,664,482 point embeddings exported from 1,661 NetCDF products across eight corpora; approximately 99 GB in compressed Float16 HDF5 on ARC. A public distribution link will be added after data validation and rights review.

## Repository structure

- `inform/` contains the PyTorch model and time-series preprocessing functions.
- `scripts/` contains checkpoint inspection and embedding export tools.
- `docs/` describes the required input and output formats and source-data provenance.
- `tests/` contains automated checks.

## Reproducibility

The pretrained implementation has passed a numerical parity check against the original training architecture. The separate ARC pipeline has completed a whole-corpus extraction, with output-array and product-count audits. The portable Parquet/NPZ exporter has **not** been established as numerically identical to the ARC output. Training source code and a documented command are available under `training/` and `scripts/run_training.py`, but full reproduction of the original training run on independent hardware has not been verified. A per-corpus displacement-unit discrepancy in the original training archive remains under scientific review.

## Citation and licensing

A citation and explicit software license will be added with the versioned public release. Until then, please contact the authors regarding reuse.
