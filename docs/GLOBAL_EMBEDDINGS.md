# Global InFORM embeddings

InFORM embeddings represent InSAR displacement histories for individual measurement points. They are point-based records, not a continuous global raster.

**Dataset availability:** The global embeddings have not yet been uploaded. A dataset catalog and download locations will be linked here once the files are validated and released.

## Available code

The repository includes `scripts/extract_global_embeddings.py`, which generates embeddings from appropriately standardized InSAR NetCDF files and a compatible trained checkpoint.

```bash
python scripts/extract_global_embeddings.py \
  --input-root /path/to/standardized_netcdf \
  --output-root /path/to/embeddings \
  --checkpoint /path/to/inform_v1.0.pt \
  --format parquet \
  --window-policy annual-four-year \
  --max-products 1 \
  --batch-size 512
```

Use `--help` for all options. The default temporal representation uses four-year windows shifted by 365 days. The output can include multiple embedding records for one measurement point. The alternative `--window-policy full-history` produces a different temporal representation and should not be mixed with the four-year product without explicitly recording the policy.

## Input requirements

The current exporter requires HDF5-backed NetCDF files with:

- `time`: one-dimensional integer days since 1970-01-01, increasing strictly;
- `longitude` and `latitude`: coordinates for individual measurement points;
- `displacement`: two-dimensional LOS displacement in **millimetres**, indexed by time and measurement point, in either order;
- `NaN` for missing measurements, distinct from observed zero displacement.

Verify units, time conventions, geographic coordinates and missing-value encoding before extraction.

## Output format

The exporter writes Parquet or NPZ shards under directories matching the input product hierarchy. Each record contains the point index, longitude, latitude, observation fraction, window start and end dates, source product identifier, and embedding vector (128-D for InFORM, 64-D for InFORM-lite).

The exporter also writes per-product `manifest.json` files with checkpoint identifiers, window settings and shard checksums, plus a collection index.

Parquet output includes longitude/latitude columns but currently does **not** include OGC GeoParquet geometry metadata.

**Validation status:** Inference-architecture parity has been tested, but the exporter and the full global embedding dataset have not yet been validated over all eight InSAR corpora.
