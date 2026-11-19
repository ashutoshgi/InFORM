# InFORM

**InSAR Foundation Model for Observation and Risk Monitoring**

InFORM is a time-aware Transformer for interferometric synthetic aperture radar (InSAR) line-of-sight displacement time series. The main InFORM model produces 128-dimensional sequence embeddings; InFORM-lite produces 64-dimensional embeddings. The models also reconstruct displacement observations. Details of the training data and scientific evaluation are described in the associated manuscript.

**Status:** Source-code preview. The pretrained model weights and global embedding dataset are not yet publicly hosted. This repository is currently private, and software licensing is not yet finalized.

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

Input products must match the documented time, coordinate, displacement-unit and missing-data conventions. See [Embedding data format](docs/GLOBAL_EMBEDDINGS.md). The exporter writes product-specific Parquet shards and an accompanying manifest. The exported tables have coordinate columns, but are not yet OGC GeoParquet files.

## Downloads

- **Pretrained weights:** Link will be added after the model release.
- **Global embeddings:** Link and dataset catalog will be added after data validation and publication.

## Repository structure

- `inform/` contains the PyTorch model and time-series preprocessing functions.
- `scripts/` contains checkpoint inspection and embedding export tools.
- `docs/` describes the required input and output formats and source-data provenance.
- `tests/` contains automated checks.

## Reproducibility

The pretrained implementation has passed a numerical parity check against the original training architecture. The global embedding exporter still requires validation on representative real products. Training source code is being prepared for a separate documented addition; this repository does not currently provide an end-to-end training command.

## Citation and licensing

A citation and explicit software license will be added with the versioned public release. Until then, please contact the authors regarding reuse.
