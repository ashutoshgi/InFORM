# Comparable Earth foundation model distribution patterns (November 2026)

- **AlphaEarth Foundations**: 64-D annual embedding rasters served through
  Google Earth Engine; Cloud Optimized GeoTIFF objects also offered in Google
  Cloud Storage. Because InFORM represents irregularly located InSAR points,
  a global COG mosaic is not the primary recommended interchange format.
  https://developers.google.com/earth-engine/guides/aef_on_gcs_readme
- **Clay**: model code on GitHub, model weights on Hugging Face, precomputed
  embedding datasets on Source Cooperative. Clay documentation describes
  GeoParquet with geographic and temporal metadata.
  https://clay-foundation.github.io/model/
- **Prithvi EO 2.0**: GitHub source and downloadable Hugging Face model
  weights and demonstrations. The primary distribution is pretrained models,
  rather than an AlphaEarth-style globally precomputed embedding raster.
  https://github.com/NASA-IMPACT/Prithvi-EO-2.0

**Proposed InFORM distribution**: public GitHub for tested code, Hugging Face
for weights and a representative embedding sample, and object storage/
Source Cooperative for full region/domain-partitioned Parquet. Provide an
index of downloadable products with estimated sizes, bounding boxes, temporal
coverage, source provenance, versioned checkpoint hash and dataset DOI.
