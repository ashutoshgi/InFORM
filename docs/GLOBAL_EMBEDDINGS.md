# Global InFORM embeddings, proposed v1 release

This repository supplies code to *produce* a global embedding dataset; it does not
contain the global embedding arrays. The current exporter is a release candidate,
not yet validated across every source. The dataset is derived from measurement
points within standardized NetCDF products, **not a dense worldwide raster**.

## Recommended formats

- **GeoParquet** (partition by domain/corpus, product, and temporal window), with
  `longitude`, `latitude`, point index, valid fraction, start/end dates, model hash,
  and a fixed-size 128-element float32 `embedding` vector. `--format parquet`
  makes portable Parquet tables with coordinate columns, but **does not yet add
  OGC GeoParquet geometry metadata**. It is therefore ordinary spatially indexed
  Parquet, not fully GeoParquet-compliant; a published dataset should add
  geometry/CRS metadata and check GIS-reader interoperability.
- **NPZ** shards for convenient NumPy interoperability, or local QA.
- **JSON** per-product manifests and collection index with checkpoint checksum.

Use many ~100 MB to 1 GB shards rather than one huge file. Current export shards
are determined by `--batch-size`, so sizes may be smaller; they can be coalesced
for distribution after quality control. Never mix different checkpoint epochs in
one collection without explicit version fields.

## Extraction policy

The model was trained on four-year windows, but a *global* embedding archive can
be defined in more than one valid way:

1. `annual-four-year` (default) computes a vector for each eligible point in
   each 4-year window stepped by 365 days. Only full windows are exported.
   This creates multiple rows per point and can be MUCH larger than the
   575-million-point source archive.
2. `full-history` computes one vector per eligible point for the full product
   history. This changes the temporal input distribution compared with training,
   so it should be treated as a separate, explicitly validated data product.

Before full-scale production, fix the policy, minimum valid fraction, and
acquisition sampling based on a representative-data validation study.

## Input specification

HDF5-backed NetCDF containing 1-D `time` with **integer days since
1970-01-01**, `longitude`, `latitude`, and 2-D `displacement` (either
`[time, point]` or `[point, time]`). LOS displacement must be in **mm** with
NaN used for missing observations. The script treats finite observations as
available; it cannot reconstruct an observation availability mask if missing
values were stored as numerical zero. Input products with different units,
fill-value conventions, or calendar encoding must first be converted and
verified. Avoid treating a coordinate grid as a flattened point index without
checking the source converter's ordering. Product hierarchy relative to
`--input-root` is preserved to prevent filename conflicts.

## Example pilot

```bash
python -m pip install -r requirements-embeddings.txt
python scripts/extract_global_embeddings.py \
  --input-root /data/standardized \
  --output-root /data/inform_global_pilot \
  --checkpoint /models/inform_v1.0.pt \
  --window-policy annual-four-year \
  --format parquet --max-products 1 --batch-size 512 --device cpu
```

Results require validation against original saved embeddings before release.
A model-inference parity test alone does NOT validate global extraction.

## Hosting and licensing

Code on GitHub; checkpoints and small demonstration data on Hugging Face;
full regional embedding partitions on Source Cooperative or a funded object
storage bucket, with a DOI-linked catalog and optionally a Hugging Face dataset
index linking to remote objects. Do not assume a multi-hundred-GB dataset will
fit free hosting quotas; confirm the provider's current storage and bandwidth
policies. Audit redistribution rights for every source archive and derivative.

A single 128-D float32 vector for each of 574,936,881 points would occupy
294,367,683,072 bytes (274.2 GiB) before coordinates, identifiers, or metadata.
Multiple windows substantially increase volume. Float16 may halve vector
storage, but MUST be evaluated for downstream numerical distortion before use.
