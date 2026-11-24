# InSAR data provenance

InFORM draws on line-of-sight displacement time series from WabInSAR, MintPy, COMET LiCSAR/LiCSBAS and the European Ground Motion Service (EGMS).

| Corpus ID | Domain | Source family | Stored displacement values |
|---|---|---|---|
| Urban | Urban | WabInSAR `R_TS_den` | native cm |
| Delta | Coastal | WabInSAR `R_TS_den` | native cm |
| Snow | Snow | WabInSAR `R_TS_den` | native cm |
| Galapagos | Volcano | MintPy conversion | mm |
| Ganzi_Yushu | Earthquake | MintPy conversion | mm |
| Arabia_Yemen_Oman | Arid subsidence | MintPy conversion | mm |
| COMET_AHB | Multi-hazard | LiCSBAS `cum.h5` conversion | original `source_unit` retained unscaled; standard LiCSBAS `cum` units are mm, source-specific verification pending |
| EGMS | Continental mixed | EGMS L2B | mm |

**Model-scale caution:** Original epoch-25 G2B training reads each source's displacement arrays, rereferences the first valid observation and applies a global robust normalization. No per-corpus centimeter-to-millimeter conversion was implemented in that training reader. The present checkpoint should not be described as having been trained on uniformly millimeter-valued histories. The production embedding export preserved its historical input scale for reproducibility. Any fully unit-harmonized model requires separately validated training and a new model identifier.

## Inventory accounting

The eligible pretraining archive was previously reported as **574,936,881** point records, while the full extraction inventory contains **575,330,144** source-point records over **1,661 products**. The 24 November 2026 extraction audit found **574,664,482** Float16 embeddings after export screening. These are three different counts and require explicit accounting reconciliation before manuscript publication.

See [Global embedding format and counts](GLOBAL_EMBEDDINGS.md).

## Source attribution and release rights

Original observations and model-derived embeddings remain subject to source-specific access, licensing and redistribution review. Preserve source product, point ID and acquisition-window traceability. Generating vectors does not itself confer redistribution permission. Public data deposition and links are pending.
