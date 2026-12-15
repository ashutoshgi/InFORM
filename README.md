# InFORM

**InSAR Foundation Model for Observation and Risk Monitoring**

InFORM is a Transformer-based model for learning representations from satellite-derived line-of-sight (LOS) displacement time series. It produces a 128-dimensional embedding for each input history and supports displacement reconstruction. The learned representations can be used in downstream analysis of ground deformation.

This repository provides the model implementation, preprocessing functions, embedding extraction tools, and tests. The accompanying [InFORM Explorer](https://github.com/ashutoshgi/InFORM_Explorer) provides a graphical interface for exploring the published embeddings and displacement time series.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/ashutoshgi/InFORM.git
cd InFORM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To export embeddings in Parquet format, also install:

```bash
python -m pip install -r requirements-embeddings.txt
```

## Model and embeddings

The main InFORM encoder produces 128-dimensional embeddings. The repository also includes InFORM-lite, a smaller 64-dimensional model. Embeddings summarize temporal displacement patterns and can support similarity analysis, regional comparisons, and downstream modeling.

The global InFORM dataset contains **~575 million embeddings** extracted from **1,661 InSAR products** across eight data corpora. The production archive stores 128-dimensional vectors in compressed Float16 HDF5 files.

[Global embedding dataset](https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1)

See [Global embeddings](docs/GLOBAL_EMBEDDINGS.md) for the archive structure, data fields, acquisition-window conventions, and dataset counts. See [Data provenance](docs/DATA_PROVENANCE.md) for the contributing source collections and their measurement conventions.

## Using a pretrained model

A pretrained checkpoint is required to extract embeddings from new displacement histories. The release download for the checkpoint will be added when the model weights are published.

Once you have the checkpoint, verify its metadata:

```bash
python scripts/audit_checkpoint.py /path/to/inform_v1.0.pt
```

The checkpoint used for the global embedding extraction is identified by SHA-256:

```text
d3f3185583c5364368e124dc803d8cab3389aeb4e32bcca041f55fc5ae3479a4
```

## Extracting embeddings

The portable exporter accepts standardized NetCDF files containing acquisition dates, displacement time series, longitude, and latitude. The following command processes one input product and writes a Parquet output.

```bash
python scripts/extract_global_embeddings.py \
  --input-root /path/to/input_netcdf \
  --output-root /path/to/embeddings \
  --checkpoint /path/to/inform_v1.0.pt \
  --window-policy full-history \
  --format parquet \
  --max-products 1 \
  --device cpu
```

The portable exporter and the production archive use different temporal-window and output conventions. Their numerical equivalence has not yet been established. Consult [Global embeddings](docs/GLOBAL_EMBEDDINGS.md) before using a newly exported embedding alongside the published global archive.

## Repository contents

| Directory | Contents |
|---|---|
| `inform/` | Model and time-series preprocessing |
| `scripts/` | Checkpoint inspection and embedding extraction |
| `training/` | Training implementation |
| `docs/` | Data formats, provenance, and input requirements |
| `tests/` | Automated tests |

Run the tests with:

```bash
python -m pytest -q
```

## Citation and reuse

The InFORM source code is released under the Apache License, Version 2.0. See the LICENSE file for details.

The global InFORM embedding dataset is separately distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license, subject to the rights and conditions associated with the original InSAR datasets.

If you use InFORM in your research, please cite:

Tiwari, A., Shirzaei, M., et al. (2026). InFORM: InSAR Foundation Model for Observation and Risk Monitoring.

The arXiv identifier and complete citation will be added following the preprint release.

## Acknowledgements

This work was supported by the U.S. Department of Energy, Office of Science, Basic Energy Sciences, Geosciences Program, under Award No. DE-SC0021956. We acknowledge Advanced Research Computing at Virginia Tech for providing the computational resources used for model development and training.

We gratefully acknowledge the original InSAR data providers, researchers and processing teams, including WabInSAR, MintPy, COMET LiCSAR/LiCSBAS, the European Ground Motion Service (EGMS), the Copernicus programme, NASA OPERA and ForM@Ter FLATSIM.

Detailed information on the pretraining datasets and their provenance is provided in docs/DATA_PROVENANCE.md.
