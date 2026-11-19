#!/usr/bin/env python3
"""Export InFORM embeddings for standardized HDF5-backed InSAR NetCDF products.

Each row is (source product, point index, selected temporal window). No point
sampling is performed. Outputs use deterministic product-relative directories,
portable metadata, and either NPZ or GeoParquet shards. The input specification
matches the original training code: integer days since 1970-01-01, displacement
in mm, time, longitude, latitude; see docs/GLOBAL_EMBEDDINGS.md.

This is a NEW exporter and must be scientifically validated on representative
products before any corpus-wide publication.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import h5py
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inform.model import load_checkpoint
from inform.features import build_time_features, preprocess_displacement


def sha256(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            dig.update(chunk)
    return dig.hexdigest()


def select_windows(dates, years: float, stride_days: int, policy: str):
    """Yield (window_id, sorted epoch indices), deterministic and reproducible."""
    if policy == 'full-history':
        yield 0, np.arange(len(dates), dtype=np.int64)
        return
    span = np.timedelta64(int(round(365.25 * years)), 'D')
    if dates[-1] - dates[0] < span:
        # Do not mislabel short histories as four-year embeddings.
        return
    anchor = dates[0]
    window = 0
    stride = np.timedelta64(stride_days, 'D')
    while anchor + span <= dates[-1]:
        ix = np.flatnonzero((dates >= anchor) & (dates < anchor + span))
        if ix.size:
            yield window, ix
        window += 1
        anchor += stride


def ensure_empty_product_dir(output: Path):
    # Avoid silently mixing runs with different checkpoints or settings.
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Nonempty output directory: {output}. Choose a new output-root.')
    output.mkdir(parents=True, exist_ok=True)


def write_shard(path: Path, fmt: str, arrays: dict, window: int, start: str, end: str, source: str):
    if fmt == 'npz':
        np.savez_compressed(path, **arrays)
    else:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError('Parquet output requires: pip install pyarrow') from exc
        n = len(arrays['point_id'])
        # Single fixed-size list column stores 128-D vectors efficiently.
        dim = arrays['embedding'].shape[1]
        values = pa.array(arrays['embedding'].reshape(-1), type=pa.float32())
        table = pa.table({
            'point_id': pa.array(arrays['point_id']),
            'longitude': pa.array(arrays['longitude']),
            'latitude': pa.array(arrays['latitude']),
            'valid_fraction': pa.array(arrays['valid_fraction']),
            'window_id': pa.array(np.full(n, window, np.int32)),
            'window_start': pa.array([start] * n),
            'window_end': pa.array([end] * n),
            'source_product': pa.array([source] * n),
            'embedding': pa.FixedSizeListArray.from_arrays(values, dim),
        })
        pq.write_table(table, path, compression='zstd', row_group_size=min(65536, n))


def extract_product(path: Path, input_root: Path, output_root: Path, model,
                    payload: dict, args, checkpoint_hash: str):
    relative = path.relative_to(input_root)
    # Reuse the corpus/region hierarchy and avoid basename collisions.
    product_dir = output_root / relative.with_suffix('')
    with h5py.File(path, 'r') as f:
        for key in ('time', 'displacement', 'longitude', 'latitude'):
            if key not in f:
                raise ValueError(f'{relative}: missing dataset {key!r}')
        days = np.asarray(f['time'][:])
        if days.ndim != 1 or not np.issubdtype(days.dtype, np.integer):
            raise ValueError(f'{relative}: expected 1-D integer days since 1970-01-01')
        dates = np.datetime64('1970-01-01','D') + days.astype('timedelta64[D]')
        if dates.size < 2 or np.any(np.diff(days) <= 0):
            raise ValueError(f'{relative}: acquisition dates must increase strictly')
        lon = np.asarray(f['longitude'][:], dtype=np.float64).reshape(-1)
        lat = np.asarray(f['latitude'][:], dtype=np.float64).reshape(-1)
        if lon.shape != lat.shape:
            raise ValueError(f'{relative}: coordinate length mismatch')
        ds = f['displacement']
        if ds.ndim != 2:
            raise ValueError(f'{relative}: displacement must be 2-D')
        nt, npix = len(dates), len(lon)
        if ds.shape == (nt, npix):
            orientation = 'time_pixel'
        elif ds.shape == (npix, nt):
            orientation = 'point_time'
        else:
            raise ValueError(f'{relative}: displacement shape {ds.shape} incompatible with coordinates/time')

        if args.max_products is not None and args.max_products < 1:
            raise ValueError('--max-products must be positive')
        # Check all validation before creating any outputs.
        norm = payload['normalization']
        center = norm.get('center', norm.get('median'))
        scale = norm.get('scale', norm.get('robust_std'))
        clip = norm.get('clip_abs')
        if center is None or scale is None:
            raise ValueError('Checkpoint normalization missing center/scale')
        ensure_empty_product_dir(product_dir)
        rows = []
        total = 0
        used_windows = 0
        for wid, ti in select_windows(dates, args.window_years, args.stride_days, args.window_policy):
            if len(ti) < args.min_epochs:
                continue
            features, names = build_time_features(dates[ti], payload['time_periods_days'])
            if names != list(payload['time_feature_names']):
                raise ValueError('Time features disagree with checkpoint')
            tf = torch.from_numpy(features).unsqueeze(0).to(args.device)
            start, end = str(dates[ti[0]]), str(dates[ti[-1]])
            used_windows += 1
            for p0 in range(0, npix, args.batch_size):
                p1 = min(p0 + args.batch_size, npix)
                # Read contiguous blocks. Then subset requested dates in memory;
                # avoids HDF5 advanced-index restrictions and huge full-product reads.
                if orientation == 'time_pixel':
                    raw = np.asarray(ds[:, p0:p1], dtype=np.float32).T[:, ti]
                else:
                    raw = np.asarray(ds[p0:p1, :], dtype=np.float32)[:, ti]
                observed = np.isfinite(raw)
                frac = observed.mean(axis=1)
                goodcoords = np.isfinite(lon[p0:p1]) & np.isfinite(lat[p0:p1])
                keep = (frac >= args.min_valid_fraction) & goodcoords & observed.any(axis=1)
                if not np.any(keep):
                    continue
                x, obs = preprocess_displacement(raw[keep], center, scale, clip)
                xt = torch.from_numpy(x).to(args.device)
                ot = torch.from_numpy(obs).to(args.device)
                with torch.inference_mode():
                    _, emb = model(xt, tf.expand(len(xt), -1, -1), ot, ot)
                ids = np.arange(p0, p1, dtype=np.int64)[keep]
                vectors = emb.detach().cpu().numpy().astype(np.float32)
                if not np.isfinite(vectors).all():
                    raise ValueError(f'{relative}: nonfinite embeddings in {wid}/{p0}')
                arrays = {
                    'point_id': ids,
                    'longitude': lon[ids],
                    'latitude': lat[ids],
                    'valid_fraction': frac[keep].astype(np.float32),
                    'embedding': vectors,
                }
                ext = 'parquet' if args.format == 'parquet' else 'npz'
                name = f'window{wid:04d}_points{p0:010d}_{p1:010d}.{ext}'
                target = product_dir / name
                write_shard(target, args.format, arrays, wid, start, end, relative.as_posix())
                rows.append({'file': name, 'sha256': sha256(target), 'window_id': wid,
                             'start_date': start, 'end_date': end, 'n_embeddings': len(ids)})
                total += len(ids)
            print(f'{relative} window {wid} ({start} to {end})', flush=True)
        manifest = {
            'schema': 'inform-embeddings-v0.3',
            'source_product': relative.as_posix(),
            'model_sha256': checkpoint_hash,
            'model_epoch': payload.get('epoch'),
            'model_stage': payload.get('stage'),
            'embedding_dim': int(payload['model']['latent_dim']),
            'window_policy': args.window_policy,
            'requested_window_years': args.window_years if args.window_policy == 'annual-four-year' else None,
            'stride_days': args.stride_days if args.window_policy == 'annual-four-year' else None,
            'minimum_valid_fraction': args.min_valid_fraction,
            'minimum_epochs': args.min_epochs,
            'time_encoding': 'integer days since 1970-01-01',
            'input_displacement_units': 'millimetres (must be verified by data provider)',
            'format': args.format,
            'n_source_points': npix,
            'n_source_epochs': nt,
            'n_embedding_rows': total,
            'n_windows_processed': used_windows,
            'shards': rows,
        }
        # Atomically publish manifest only after all shards succeed.
        target = product_dir / 'manifest.json'
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=product_dir, delete=False) as temp:
            json.dump(manifest, temp, indent=2)
            temp.write('\n')
            temp_name = temp.name
        os.replace(temp_name, target)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--format', choices=('parquet','npz'), default='parquet')
    parser.add_argument('--window-policy', choices=('annual-four-year', 'full-history'),
                        default='annual-four-year')
    parser.add_argument('--window-years', type=float, default=4.)
    parser.add_argument('--stride-days', type=int, default=365)
    parser.add_argument('--min-valid-fraction', type=float, default=0.9)
    parser.add_argument('--min-epochs', type=int, default=24)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--max-products', type=int, default=None,
                        help='Process only the first N products for a pilot')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    args = parser.parse_args()
    if args.batch_size < 1 or args.stride_days < 1 or args.min_epochs < 2:
        parser.error('batch-size and stride-days must be >=1, min-epochs >=2')
    if not 0 < args.min_valid_fraction <= 1:
        parser.error('min-valid-fraction must be in (0,1]')
    if not args.input_root.is_dir():
        parser.error(f'No input directory: {args.input_root}')
    if args.output_root.resolve() == args.input_root.resolve():
        parser.error('Choose a separate output-root')
    paths = sorted(args.input_root.rglob('*.nc'))
    if args.max_products is not None:
        paths = paths[:args.max_products]
    if not paths:
        parser.error('No .nc files found under input-root')
    model, payload = load_checkpoint(args.checkpoint, args.device)
    ck_hash = sha256(args.checkpoint)
    print(f'Model epoch {payload.get("epoch")}, SHA256 {ck_hash}, products {len(paths)}')
    args.output_root.mkdir(parents=True, exist_ok=True)
    collection = []
    for path in paths:
        result = extract_product(path, args.input_root, args.output_root, model, payload, args, ck_hash)
        collection.append({'source_product': result['source_product'],
                           'manifest': f"{Path(result['source_product']).with_suffix('').as_posix()}/manifest.json",
                           'n_embeddings': result['n_embedding_rows']})
    (args.output_root / 'collection_index.json').write_text(json.dumps({
        'schema': 'inform-collection-v0.3', 'checkpoint_sha256': ck_hash,
        'products': collection}, indent=2) + '\n')
    print('Complete. Total embedding rows:', sum(r['n_embeddings'] for r in collection))

if __name__ == '__main__':
    main()
