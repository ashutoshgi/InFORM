# InSAR data provenance

InFORM was developed from InSAR LOS displacement time series derived from multiple independently processed archives. These include WabInSAR urban and coastal products, MintPy products, COMET LiCSAR/LiCSBAS products, and European Ground Motion Service (EGMS) data.

Training sources were organized into eight domains:

| Training corpus identifier | Deformation domain |
|---|---|
| Urban | Urban |
| Delta | Coastal |
| Snow | Snow |
| Galapagos | Volcano |
| Ganzi_Yushu | Earthquake |
| Arabia_Yemen_Oman | Arid subsidence |
| COMET_AHB | Multi-hazard |
| EGMS | Continental mixed |

The full eligibility-screened archive includes 574,936,881 measurement-point records. This describes the eligible archive, not the number of unique records sampled in each training epoch.

Source data are subject to their respective attribution, access and redistribution conditions. Original observations and public embedding derivatives will be linked here after the applicable permissions have been verified.

For model inference, users should ensure consistent LOS sign conventions, displacement units, temporal referencing, geographic coordinates and observation-availability flags. See [Global embeddings](GLOBAL_EMBEDDINGS.md) for the current export format.
