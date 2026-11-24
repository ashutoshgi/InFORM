# Global InFORM embeddings

InFORM embeddings are point-based representations of InSAR displacement histories, **not** a continuous global raster.

## Completed production extraction

On 24 November 2026, the global ARC extraction audit confirmed **1,661 / 1,661 products** and **574,664,482 exported embeddings** in approximately **99 GB** of compressed HDF5. Each vector has **128 Float16 components**; the frozen epoch-25 G2B model performed inference before Float16 storage conversion.

| Corpus | Domain | Products | Source-point records | Exported embeddings |
|---|---|---:|---:|---:|
| Urban | Urban | 29 | 33,398,041 | 33,375,149 |
| Delta | Coastal | 76 | 79,348,417 | 79,121,633 |
| Snow | Snow | 68 | 106,076,209 | 105,988,457 |
| Galapagos | Volcano | 1 | 734,631 | 734,631 |
| Ganzi_Yushu | Earthquake | 16 | 14,211,521 | 14,211,521 |
| Arabia_Yemen_Oman | Arid subsidence | 10 | 6,882,920 | 6,882,920 |
| COMET_AHB | Multi-hazard | 885 | 63,740,209 | 63,411,975 |
| EGMS | Continental mixed | 576 | 270,938,196 | 270,938,196 |
| **Total** | | **1,661** | **575,330,144** | **574,664,482** |

The 665,662-record difference between the source inventory and the exported vectors reflects extraction filtering. The previously reported 574,936,881 eligible pretraining records are from a **different accounting stage** and must not be silently substituted for either number.

The completed archive resides under the ARC directory `Results/InFORM_Global_Embeddings_F16_v0.4/`. It is **not yet publicly hosted**, and a download catalog and redistribution review are pending.

## Production format and provenance

The ARC pipeline v0.4/v0.4.1 writes compressed HDF5 shards and per-product `manifest.json` files. Shard fields include `embedding`, `point_id`, `longitude`, `latitude`, and `valid_fraction`. The source product and zero-based point index together identify a measurement point. Refer to each manifest for dates, window policy, file names and model identity.

The extraction uses a deterministic **single history per point**: a latest four-year interval where available or a documented shorter-history fallback. Different products therefore may have different temporal support. Checkpoint SHA-256:

```
d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4
```

The product-count and array-shape audit completed successfully. Full independent checksum verification and scientific cross-format validation remain pending.

## Input units and model compatibility

The original G2B training data reader rereferences each series and applies robust normalization but **does not implement per-corpus unit conversion**. WabInSAR `R_TS_den` inputs (Urban, Delta, Snow) are native **centimeters**, while MintPy conversion outputs and EGMS are in **millimeters**. The COMET LiCSBAS conversion preserved source values without a multiplier, using the ambiguous metadata label `source_unit`; LiCSBAS `cum.h5` conventionally uses millimeters. Verify this at the specific source-release level.

For reproducibility, the production exporter retained the numerical scaling used during original training. Do not rescale one corpus only for the existing checkpoint without validating the resulting distribution shift. For physical time-series plots, use documented unit conversions separately.

## Portable exporter is distinct

`scripts/extract_global_embeddings.py` is a **separate experimental portable exporter**. It writes Float32 embeddings to Parquet or NPZ, with different shard and temporal-window policies. It has not been established to reproduce the ARC Float16 production archive exactly.

```bash
python scripts/extract_global_embeddings.py \
  --input-root /path/to/standardized_netcdf \
  --output-root /path/to/new_embeddings \
  --checkpoint /path/to/inform_v1.0.pt \
  --window-policy full-history \
  --format parquet \
  --max-products 1 \
  --batch-size 512
```

Standardized input fields are `time` (days since 1970-01-01), `displacement` (time × point or point × time), `longitude`, and `latitude`, with missing observations as `NaN`. Physical units must be explicitly verified and prepared consistently with the selected checkpoint.

Its `annual-four-year` setting can generate multiple embeddings per point, unlike the single-history production archive. The Parquet coordinate fields alone do not make GeoParquet.

## Release

Store bulk embeddings outside the GitHub repository in a versioned scientific data repository after rights and attribution review. Publish a manifest, checksums, scientific limitations and a reproducible download path. See [Data provenance](DATA_PROVENANCE.md).
