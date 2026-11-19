# Release readiness checklist

- [x] Match standalone model class to original G2B architecture on synthetic input.
- [x] Confirm final checkpoint epoch 25 SHA256 `d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4` (on user's workstation).
- [x] Core embedding exporter, checkpoint audit and training launcher use explicit paths, not `/scratch` or `/media` defaults.
- [ ] Test v0.3 end-to-end with real standardized products from all eight corpora.
- [ ] Verify global embeddings against original extraction implementation on same data and checkpoint.
- [ ] Decide one policy for public global embeddings (four-year annual windows or separately validated single-vector product).
- [ ] Add verified GeoParquet geometry+CRS metadata, or call the published output Parquet.
- [ ] Validate missingness/units and data licenses corpus by corpus.
- [ ] Confirm production shard size, end-to-end checksums, and remote access.
- [ ] Decide final license and remove LICENSE_PENDING.md.
- [ ] Remove or clearly segregate any historical ARC-specific paths before public publication.
- [ ] Add public URLs/DOIs for models, embeddings, and source data.
- [ ] Validate training launcher and resume instructions on clean machine with accessible prerequisites.
- [ ] Create repository in user's GitHub account and publish only after review.
