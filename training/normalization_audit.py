# Hare Krishna
#!/usr/bin/env python3
"""
p03i_global_robust_normalization_audit.py

Purpose
-------
Estimate one balanced robust displacement normalization for FM-G2 across
multiple already-standardized InSAR corpora.

Scientific design
-----------------
1. Equal corpus contribution: every corpus receives the same final value budget.
2. Region/file-balanced sampling within each corpus.
3. Training pixels only, using a deterministic 10x10 spatial-block split.
4. Exact per-series rereferencing used by the existing specialist trainer:
      subtract the first finite observation from all finite observations.
5. Each sampled history contributes at most --values-per-history observations,
   preventing long time series from dominating.
6. Global robust center = median.
7. Global robust scale = 1.4826 * MAD.
8. No clipping is applied. Diagnostics report tails beyond +/-5 and +/-10.

Input
-----
Repeat --corpus LABEL=/path/to/root for every corpus.

The reader recursively discovers .nc, .h5, .hdf5 and searches HDF5/NetCDF4
datasets for:
  displacement: displacement, disp, cum, cumulative_displacement, timeseries
  time:         time, dates, date, imdates, uimages
  longitude:    lon, longitude, xlon
  latitude:     lat, latitude, ylat

Outputs
-------
fm_g2_global_robust_normalization.json
fm_g2_normalization_corpus_diagnostics.csv
fm_g2_normalization_file_manifest.csv
fm_g2_balanced_sample_counts.csv

Notes
-----
- This is an audit/normalization stage only. It does not train FM-G2.
- The subsequent FM-G2 trainer must use the SAME rereferencing and normalization.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

DISP_NAMES = [
    "displacement", "disp", "cumulative_displacement", "cum",
    "timeseries", "time_series", "deformation"
]
TIME_NAMES = ["time", "dates", "date", "imdates", "uimages"]
LON_NAMES = ["lon", "longitude", "xlon", "long"]
LAT_NAMES = ["lat", "latitude", "ylat"]

PERCENTILES = [0.1, 1, 5, 50, 95, 99, 99.9]


def parse_corpus(spec):
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            "--corpus must be LABEL=/absolute/or/relative/path"
        )
    label, root = spec.split("=", 1)
    label = label.strip()
    root = root.strip()
    if not label or not root:
        raise argparse.ArgumentTypeError("Invalid --corpus specification")
    return label, Path(root).expanduser().resolve()


def stable_seed(text, base_seed):
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return (int.from_bytes(h[:8], "little") + int(base_seed)) % (2**32 - 1)


def walk_datasets(h5):
    out = []
    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            out.append(name)
    h5.visititems(visitor)
    return out


def choose_dataset(paths, candidates, required=True):
    low = [(p, p.split("/")[-1].lower()) for p in paths]
    for c in candidates:
        for p, b in low:
            if b == c:
                return p
    # relaxed substring fallback
    for c in candidates:
        for p, b in low:
            if c in b:
                return p
    if required:
        raise KeyError(f"Could not find dataset among candidates: {candidates}")
    return None


def decode_time_length(ds):
    if ds is None:
        return None
    if ds.ndim == 0:
        return 1
    return int(np.prod(ds.shape)) if ds.ndim > 1 else int(ds.shape[0])


def flatten_coord(ds, n_pixels):
    if ds is None:
        return None
    arr = np.asarray(ds[...])
    arr = np.squeeze(arr)
    if arr.size != n_pixels:
        return None
    return arr.reshape(-1).astype(np.float64, copy=False)


def infer_layout(h5):
    paths = walk_datasets(h5)
    disp_path = choose_dataset(paths, DISP_NAMES, required=True)
    time_path = choose_dataset(paths, TIME_NAMES, required=False)
    lon_path = choose_dataset(paths, LON_NAMES, required=False)
    lat_path = choose_dataset(paths, LAT_NAMES, required=False)

    d = h5[disp_path]
    if d.ndim != 2:
        raise ValueError(f"Displacement dataset must be 2D, got {d.shape}")

    ntime = decode_time_length(h5[time_path]) if time_path else None

    if ntime is not None and d.shape[0] == ntime and d.shape[1] != ntime:
        orientation = "time_pixel"
        n_time, n_pixels = d.shape
    elif ntime is not None and d.shape[1] == ntime and d.shape[0] != ntime:
        orientation = "pixel_time"
        n_pixels, n_time = d.shape
    else:
        # In this project, time is normally much smaller than pixel count.
        if d.shape[0] <= d.shape[1]:
            orientation = "time_pixel"
            n_time, n_pixels = d.shape
        else:
            orientation = "pixel_time"
            n_pixels, n_time = d.shape

    lon = flatten_coord(h5[lon_path], n_pixels) if lon_path else None
    lat = flatten_coord(h5[lat_path], n_pixels) if lat_path else None

    return {
        "disp_path": disp_path,
        "time_path": time_path,
        "lon_path": lon_path,
        "lat_path": lat_path,
        "orientation": orientation,
        "n_time": int(n_time),
        "n_pixels": int(n_pixels),
        "lon": lon,
        "lat": lat,
    }


def spatial_train_mask(lon, lat, n_pixels):
    """
    Deterministic 10x10 spatial blocks.
    70 blocks train, 15 validation, 15 test after a fixed permutation.
    If coordinates are unavailable, use deterministic pseudo-blocks from pixel id.
    """
    if lon is not None and lat is not None:
        finite = np.isfinite(lon) & np.isfinite(lat)
        if finite.any():
            xmin, xmax = np.nanmin(lon[finite]), np.nanmax(lon[finite])
            ymin, ymax = np.nanmin(lat[finite]), np.nanmax(lat[finite])
            dx = max(xmax - xmin, 1e-12)
            dy = max(ymax - ymin, 1e-12)
            bx = np.floor(10 * (lon - xmin) / dx).astype(np.int32)
            by = np.floor(10 * (lat - ymin) / dy).astype(np.int32)
            bx = np.clip(bx, 0, 9)
            by = np.clip(by, 0, 9)
            block = by * 10 + bx
            valid_coord = finite
        else:
            block = np.arange(n_pixels, dtype=np.int64) % 100
            valid_coord = np.ones(n_pixels, dtype=bool)
    else:
        block = np.arange(n_pixels, dtype=np.int64) % 100
        valid_coord = np.ones(n_pixels, dtype=bool)

    rng = np.random.default_rng(20260901)
    perm = rng.permutation(100)
    train_blocks = set(int(x) for x in perm[:70])
    train = np.fromiter(
        ((int(b) in train_blocks) for b in block),
        dtype=bool,
        count=n_pixels
    )
    return train & valid_coord


def allocate_balanced(total_target, capacities):
    """
    Water-fill an equal-per-file target while respecting small-file capacities.
    """
    capacities = np.asarray(capacities, dtype=np.int64)
    n = len(capacities)
    alloc = np.zeros(n, dtype=np.int64)
    remaining = int(min(total_target, capacities.sum()))
    active = np.where(capacities > 0)[0].tolist()

    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        changed = False
        new_active = []
        for i in active:
            room = int(capacities[i] - alloc[i])
            if room <= 0:
                continue
            give = min(room, share, remaining)
            if give > 0:
                alloc[i] += give
                remaining -= give
                changed = True
            if alloc[i] < capacities[i]:
                new_active.append(i)
            if remaining <= 0:
                break
        active = new_active
        if not changed:
            break

    return alloc


def read_selected_histories(ds, orientation, pix):
    pix = np.asarray(pix, dtype=np.int64)
    order = np.argsort(pix)
    sorted_pix = pix[order]

    # h5py fancy indexing requires increasing indices.
    if orientation == "time_pixel":
        block = np.asarray(ds[:, sorted_pix], dtype=np.float32).T
    else:
        block = np.asarray(ds[sorted_pix, :], dtype=np.float32)

    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return block[inv]


def rereference_each_series(x):
    observed = np.isfinite(x)
    has = observed.any(axis=1)
    first_idx = np.argmax(observed, axis=1)
    rows = np.arange(x.shape[0])
    ref = np.zeros(x.shape[0], dtype=np.float32)
    ref[has] = x[rows[has], first_idx[has]]
    return np.where(observed, x - ref[:, None], np.nan), observed


def sample_values_from_histories(x, observed, values_per_history, rng):
    chunks = []
    for i in range(x.shape[0]):
        ids = np.flatnonzero(observed[i])
        if ids.size == 0:
            continue
        if ids.size > values_per_history:
            ids = rng.choice(ids, size=values_per_history, replace=False)
        vals = x[i, ids]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            chunks.append(vals.astype(np.float32, copy=False))
    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(chunks)


def robust_stats(values, center=None, scale=None):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    out = {"n_values": int(v.size)}
    if v.size == 0:
        return out

    for q in PERCENTILES:
        out[f"p{str(q).replace('.', '_')}"] = float(np.percentile(v, q))
    out["mean"] = float(v.mean())
    out["std"] = float(v.std())
    out["median"] = float(np.median(v))
    mad = float(np.median(np.abs(v - out["median"])))
    out["mad"] = mad
    out["robust_std"] = float(1.4826 * mad)

    if center is not None and scale is not None and scale > 0:
        z = (v - center) / scale
        out["norm_mean"] = float(z.mean())
        out["norm_std"] = float(z.std())
        out["norm_median"] = float(np.median(z))
        out["frac_abs_gt_5"] = float(np.mean(np.abs(z) > 5))
        out["frac_abs_gt_10"] = float(np.mean(np.abs(z) > 10))
        for q in PERCENTILES:
            out[f"norm_p{str(q).replace('.', '_')}"] = float(np.percentile(z, q))
    return out


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--corpus", action="append", required=True,
        help="Repeat: LABEL=/path/to/corpus/root"
    )
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--histories-per-corpus", type=int, default=100000)
    ap.add_argument("--values-per-history", type=int, default=32)
    ap.add_argument("--balanced-values-per-corpus", type=int, default=2000000)
    ap.add_argument("--min-valid-fraction", type=float, default=0.50)
    ap.add_argument("--read-batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261006)
    args = ap.parse_args()

    corpora = [parse_corpus(x) for x in args.corpus]
    labels = [x[0] for x in corpora]
    if len(set(labels)) != len(labels):
        sys.exit("ERROR: corpus labels must be unique.")

    out = Path(args.output_root).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    corpus_samples = {}
    file_rows = []
    count_rows = []

    print("=" * 100)
    print("FM-G2 GLOBAL ROBUST NORMALIZATION AUDIT")
    print(f"Corpora: {len(corpora)}")
    print(f"Target histories/corpus: {args.histories_per_corpus:,}")
    print(f"Values/history cap: {args.values_per_history}")
    print(f"Balanced final values/corpus: {args.balanced_values_per_corpus:,}")
    print(f"Minimum valid fraction: {args.min_valid_fraction:.2f}")
    print("=" * 100, flush=True)

    for cidx, (label, root) in enumerate(corpora, 1):
        print(f"\n[{cidx}/{len(corpora)}] CORPUS {label}")
        if not root.exists():
            print(f"  ERROR: root not found: {root}")
            corpus_samples[label] = np.empty(0, dtype=np.float32)
            continue

        files = sorted(
            set(root.rglob("*.nc")) |
            set(root.rglob("*.h5")) |
            set(root.rglob("*.hdf5"))
        )
        print(f"  candidate files: {len(files):,}")
        if not files:
            corpus_samples[label] = np.empty(0, dtype=np.float32)
            continue

        infos = []
        capacities = []

        # Metadata pass.
        for fi, path in enumerate(files, 1):
            row = {
                "corpus": label,
                "file": str(path),
                "status": "pending",
            }
            try:
                with h5py.File(path, "r") as h5:
                    info = infer_layout(h5)
                    train = spatial_train_mask(
                        info["lon"], info["lat"], info["n_pixels"]
                    )
                    n_train = int(train.sum())
                    info["path"] = path
                    info["train_mask"] = train
                    infos.append(info)
                    capacities.append(n_train)
                    row.update({
                        "status": "usable",
                        "orientation": info["orientation"],
                        "n_time": info["n_time"],
                        "n_pixels": info["n_pixels"],
                        "n_train_spatial": n_train,
                        "disp_path": info["disp_path"],
                    })
            except Exception as e:
                row.update({"status": "rejected", "message": str(e)})
            file_rows.append(row)

            if fi % 100 == 0 or fi == len(files):
                print(f"  metadata {fi:,}/{len(files):,}", flush=True)

        if not infos:
            corpus_samples[label] = np.empty(0, dtype=np.float32)
            continue

        alloc = allocate_balanced(args.histories_per_corpus, capacities)
        rng_corpus = np.random.default_rng(stable_seed(label, args.seed))
        values_parts = []
        sampled_histories = 0
        eligible_histories = 0

        for j, (info, n_target) in enumerate(zip(infos, alloc), 1):
            if n_target <= 0:
                continue

            path = info["path"]
            train_ids = np.flatnonzero(info["train_mask"])
            if train_ids.size == 0:
                continue

            # Oversample candidates because some fail finite-value eligibility.
            n_candidate = min(
                train_ids.size,
                max(int(n_target * 1.8), int(n_target) + 256)
            )
            rng_file = np.random.default_rng(
                stable_seed(f"{label}|{path}", args.seed)
            )
            candidate = rng_file.choice(
                train_ids, size=n_candidate, replace=False
            )

            got = 0
            with h5py.File(path, "r") as h5:
                ds = h5[info["disp_path"]]
                for start in range(0, len(candidate), args.read_batch):
                    if got >= n_target:
                        break
                    pix = candidate[start:start + args.read_batch]
                    x = read_selected_histories(
                        ds, info["orientation"], pix
                    )
                    observed = np.isfinite(x)
                    valid_fraction = observed.mean(axis=1)
                    keep = valid_fraction >= args.min_valid_fraction
                    eligible_histories += int(keep.sum())
                    if not keep.any():
                        continue

                    x = x[keep]
                    x, observed = rereference_each_series(x)

                    need = int(n_target - got)
                    if x.shape[0] > need:
                        choose = rng_file.choice(
                            x.shape[0], size=need, replace=False
                        )
                        x = x[choose]
                        observed = observed[choose]

                    vals = sample_values_from_histories(
                        x, observed, args.values_per_history, rng_file
                    )
                    if vals.size:
                        values_parts.append(vals)
                    got += x.shape[0]
                    sampled_histories += x.shape[0]

            if j % 100 == 0 or j == len(infos):
                print(
                    f"  sampled files {j:,}/{len(infos):,}; "
                    f"histories={sampled_histories:,}",
                    flush=True
                )

        if values_parts:
            vals = np.concatenate(values_parts).astype(np.float32, copy=False)
        else:
            vals = np.empty(0, dtype=np.float32)

        # Equal final value budget per corpus.
        cap = int(args.balanced_values_per_corpus)
        if vals.size > cap:
            idx = rng_corpus.choice(vals.size, size=cap, replace=False)
            vals = vals[idx]

        corpus_samples[label] = vals
        count_rows.append({
            "corpus": label,
            "usable_files": len(infos),
            "target_histories": args.histories_per_corpus,
            "sampled_histories": sampled_histories,
            "eligible_histories_seen": eligible_histories,
            "retained_values": int(vals.size),
        })
        print(
            f"  retained balanced values: {vals.size:,}",
            flush=True
        )
        gc.collect()

    nonempty = {k: v for k, v in corpus_samples.items() if v.size > 0}
    if len(nonempty) < 2:
        sys.exit("ERROR: fewer than two corpora produced usable samples.")

    # Enforce EXACT equal corpus contribution using the minimum available count.
    equal_n = min(
        args.balanced_values_per_corpus,
        min(v.size for v in nonempty.values())
    )
    balanced = []
    balanced_by_corpus = {}
    for label, vals in nonempty.items():
        rng = np.random.default_rng(stable_seed(f"final|{label}", args.seed))
        if vals.size > equal_n:
            ids = rng.choice(vals.size, size=equal_n, replace=False)
            vv = vals[ids]
        else:
            vv = vals
        balanced_by_corpus[label] = vv
        balanced.append(vv.astype(np.float32, copy=False))

    pooled = np.concatenate(balanced).astype(np.float64, copy=False)
    center = float(np.median(pooled))
    mad = float(np.median(np.abs(pooled - center)))
    robust_std = float(1.4826 * mad)

    if not np.isfinite(robust_std) or robust_std <= 0:
        sys.exit(f"ERROR: invalid robust_std={robust_std}")

    diagnostics = []
    pooled_row = {"corpus": "__POOLED_BALANCED__"}
    pooled_row.update(robust_stats(pooled, center, robust_std))
    diagnostics.append(pooled_row)

    for label in labels:
        vals = balanced_by_corpus.get(label, np.empty(0))
        row = {"corpus": label}
        row.update(robust_stats(vals, center, robust_std))
        diagnostics.append(row)

    result = {
        "stage": "FM-G2 global robust normalization audit",
        "normalization": {
            "center": center,
            "median": center,
            "mad": mad,
            "scale": robust_std,
            "robust_std": robust_std,
            "formula": "(d_reref - global_median) / (1.4826 * global_MAD)",
            "clipping": None,
        },
        "sampling": {
            "corpora_requested": labels,
            "corpora_used": list(nonempty.keys()),
            "equal_values_per_corpus_final": int(equal_n),
            "pooled_balanced_values": int(pooled.size),
            "target_histories_per_corpus": int(args.histories_per_corpus),
            "values_per_history_cap": int(args.values_per_history),
            "minimum_valid_fraction": float(args.min_valid_fraction),
            "spatial_split": "deterministic 10x10 blocks; 70 train blocks",
            "rereference": "subtract first finite observation per series",
            "seed": int(args.seed),
        },
        "diagnostic_percentiles": PERCENTILES,
    }

    (out / "fm_g2_global_robust_normalization.json").write_text(
        json.dumps(result, indent=2)
    )
    write_csv(
        out / "fm_g2_normalization_corpus_diagnostics.csv",
        diagnostics
    )
    write_csv(
        out / "fm_g2_normalization_file_manifest.csv",
        file_rows
    )
    write_csv(
        out / "fm_g2_balanced_sample_counts.csv",
        count_rows
    )

    print("\n" + "=" * 100)
    print("FINAL BALANCED ROBUST NORMALIZATION")
    print(f"Global median : {center:.10f}")
    print(f"Global MAD    : {mad:.10f}")
    print(f"Robust std    : {robust_std:.10f}")
    print(f"Equal values/corpus: {equal_n:,}")
    print(f"Pooled values : {pooled.size:,}")
    print(f"Output root   : {out}")
    print("=" * 100)


if __name__ == "__main__":
    main()
