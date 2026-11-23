# Hare Krishna
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Hare Krishna

"""
p03k_train_fmg2b_large_8corpus.py

FM-G2 balanced multi-corpus masked-reconstruction pretraining with checkpoint resume support.

Scientific design
-----------------
- Multiple InSAR displacement corpora are supplied with repeated
  --corpus LABEL=/path arguments.
- Every corpus receives exactly the same requested number of training batches
  per epoch.
- Within each corpus, regions/files are sampled approximately uniformly.
- Spatial 70/15/15 block train/val/test split follows the established pipeline.
- Each time series is re-referenced to its first finite observation.
- One precomputed balanced robust normalization is loaded from the p03i JSON:
      z = (d_reref - global_median) / global_robust_std
- By default z is clipped to [-10,+10]; set --clip-abs 0 to disable.
- Masked reconstruction, temporal augmentation, three physical channels,
  time features, Huber loss, scheduler, and early stopping follow the
  established specialist/FM-v0 workflow.
- Model weights are randomly initialized.

Model variant
-------------
Capacity-scaled model for the ~575M-history corpus: d_model=256, heads=8, layers=6, feed-forward=1024, latent_dim=128, dropout=0.10. Data/training settings otherwise match FM-G2A.
"""

from pathlib import Path
from datetime import datetime
import argparse
import gc
import hashlib
import json
import random
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

EPS = 1e-8
DEFAULT_SEED = 42
STAGE = "FM-G2B"
STAGE_LOWER = "fm_g2b"
ARCH_MODE = "large"

TIME_PERIODS_DAYS = np.asarray(
    [12.0, 24.0, 48.0, 96.0, 182.625, 365.25, 730.5, 1461.0],
    dtype=np.float32,
)

LARGE_D_MODEL = 256
LARGE_HEADS = 8
LARGE_LAYERS = 6
LARGE_FF_DIM = 1024
LARGE_LATENT_DIM = 128
LARGE_DROPOUT = 0.10


def section(title):
    print()
    print("=" * 100)
    print(title)
    print("=" * 100, flush=True)


def elapsed(seconds):
    if seconds < 60:
        return f"{seconds:.2f} s"
    if seconds < 3600:
        return f"{seconds / 60.0:.2f} min"
    return f"{seconds / 3600.0:.2f} h"


def stable_int(text, seed):
    h = hashlib.sha256(f"{seed}|{text}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_corpus(spec):
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            "--corpus must be LABEL=/path/to/NetCDF/root"
        )
    label, root = spec.split("=", 1)
    label = label.strip()
    root = root.strip()
    if not label or not root:
        raise argparse.ArgumentTypeError(f"Invalid --corpus: {spec}")
    return label, Path(root).expanduser().resolve()


def dates_from_hdf5(f):
    days = np.asarray(f["time"][:], dtype=np.int64)
    epoch = np.datetime64("1970-01-01", "D")
    return epoch + days.astype("timedelta64[D]")


def build_time_features(dates):
    dates = np.asarray(dates, dtype="datetime64[D]")
    elapsed_days = (
        dates - dates[0]
    ).astype("timedelta64[D]").astype(np.float64)

    delta_days = np.zeros(len(dates), dtype=np.float64)
    if len(dates) > 1:
        delta_days[1:] = (
            dates[1:] - dates[:-1]
        ).astype("timedelta64[D]").astype(np.float64)

    columns = [
        (elapsed_days / 365.25).astype(np.float32),
        (delta_days / 365.25).astype(np.float32),
    ]
    names = ["elapsed_years", "delta_years"]

    for period in TIME_PERIODS_DAYS:
        phase = 2.0 * np.pi * elapsed_days / float(period)
        columns.append(np.sin(phase).astype(np.float32))
        columns.append(np.cos(phase).astype(np.float32))
        names.extend([f"sin_{period:g}d", f"cos_{period:g}d"])

    year_start = dates.astype("datetime64[Y]").astype("datetime64[D]")
    day_of_year = (
        dates - year_start
    ).astype("timedelta64[D]").astype(np.float64)

    annual_phase = 2.0 * np.pi * day_of_year / 365.25
    columns.append(np.sin(annual_phase).astype(np.float32))
    columns.append(np.cos(annual_phase).astype(np.float32))
    names.extend(["calendar_annual_sin", "calendar_annual_cos"])

    return np.column_stack(columns).astype(np.float32), names


def make_spatial_split(lon, lat, eligible, seed, nx=10, ny=10):
    coordinate_valid = np.isfinite(lon) & np.isfinite(lat)
    valid = coordinate_valid & eligible

    if valid.sum() == 0:
        raise RuntimeError("No eligible pixels with finite coordinates.")

    valid_idx = np.flatnonzero(valid)

    lon_min = float(np.min(lon[valid_idx]))
    lon_max = float(np.max(lon[valid_idx]))
    lat_min = float(np.min(lat[valid_idx]))
    lat_max = float(np.max(lat[valid_idx]))

    xnorm = (lon[valid_idx] - lon_min) / max(lon_max - lon_min, EPS)
    ynorm = (lat[valid_idx] - lat_min) / max(lat_max - lat_min, EPS)

    ix = np.clip(np.floor(xnorm * nx).astype(np.int16), 0, nx - 1)
    iy = np.clip(np.floor(ynorm * ny).astype(np.int16), 0, ny - 1)

    block = np.full(len(lon), -1, dtype=np.int16)
    block[valid_idx] = iy * nx + ix

    blocks = np.unique(block[valid])
    rng = np.random.default_rng(seed)
    blocks = rng.permutation(blocks)

    n_blocks = len(blocks)
    n_train = int(round(0.70 * n_blocks))
    n_val = int(round(0.15 * n_blocks))

    train_blocks = blocks[:n_train]
    val_blocks = blocks[n_train:n_train + n_val]
    test_blocks = blocks[n_train + n_val:]

    return {
        "train": np.flatnonzero(
            valid & np.isin(block, train_blocks)
        ).astype(np.int64),
        "val": np.flatnonzero(
            valid & np.isin(block, val_blocks)
        ).astype(np.int64),
        "test": np.flatnonzero(
            valid & np.isin(block, test_blocks)
        ).astype(np.int64),
    }


class RegionMeta:
    def __init__(
        self,
        filename,
        corpus_label,
        seed,
        prefilter_valid_fraction,
        scan_pixel_chunk,
        split_nx,
        split_ny,
    ):
        self.filename = Path(filename)
        self.corpus_label = corpus_label
        self.name = self.filename.stem
        self.uid = f"{corpus_label}::{self.name}"
        self.data = None

        t0 = time.perf_counter()

        with h5py.File(self.filename, "r") as f:
            for required in ("displacement", "time", "longitude", "latitude"):
                if required not in f:
                    raise RuntimeError(f"Missing required variable: {required}")

            self.dates = dates_from_hdf5(f)
            self.lon = np.asarray(
                f["longitude"][:], dtype=np.float32
            ).reshape(-1)
            self.lat = np.asarray(
                f["latitude"][:], dtype=np.float32
            ).reshape(-1)

            ds = f["displacement"]
            if ds.ndim != 2:
                raise RuntimeError(
                    f"displacement must be 2-D, got {ds.shape}"
                )

            n_dates = len(self.dates)
            n_coords = len(self.lon)

            if len(self.lat) != n_coords:
                raise RuntimeError("longitude/latitude lengths differ.")

            if ds.shape == (n_dates, n_coords):
                self.storage_order = "time_pixel"
                self.n_time = n_dates
                self.n_pixels = n_coords
            elif ds.shape == (n_coords, n_dates):
                self.storage_order = "point_time"
                self.n_time = n_dates
                self.n_pixels = n_coords
            else:
                raise RuntimeError(
                    "Cannot infer displacement orientation: "
                    f"shape={ds.shape}, dates={n_dates}, coords={n_coords}"
                )

            finite_count = np.zeros(self.n_pixels, dtype=np.int32)

            for p0 in range(0, self.n_pixels, scan_pixel_chunk):
                p1 = min(p0 + scan_pixel_chunk, self.n_pixels)
                if self.storage_order == "time_pixel":
                    block = np.asarray(ds[:, p0:p1], dtype=np.float32)
                    finite_count[p0:p1] = np.isfinite(block).sum(axis=0)
                else:
                    block = np.asarray(ds[p0:p1, :], dtype=np.float32)
                    finite_count[p0:p1] = np.isfinite(block).sum(axis=1)

        self.full_valid_fraction = (
            finite_count.astype(np.float32) / float(self.n_time)
        )
        self.eligible = (
            self.full_valid_fraction >= prefilter_valid_fraction
        )

        self.split = make_spatial_split(
            lon=self.lon,
            lat=self.lat,
            eligible=self.eligible,
            seed=seed,
            nx=split_nx,
            ny=split_ny,
        )

        duration_days = float(
            (self.dates[-1] - self.dates[0])
            .astype("timedelta64[D]")
            .astype(np.float64)
        )

        self.duration_years = duration_days / 365.25
        self.obs_per_year = (
            (self.n_time - 1) / self.duration_years
            if self.duration_years > 0 else np.nan
        )

        self.scan_seconds = time.perf_counter() - t0
        self.expected_cache_gib = (
            self.n_time * self.n_pixels * 4 / 1024**3
        )

    def load(self):
        if self.data is not None:
            return

        t0 = time.perf_counter()
        with h5py.File(self.filename, "r") as f:
            raw = np.asarray(f["displacement"][:], dtype=np.float32)

        if self.storage_order == "time_pixel":
            self.data = raw
        else:
            self.data = np.ascontiguousarray(raw.T)
            del raw

        print(
            f"    loaded {self.uid}: "
            f"{self.data.nbytes / 1024**3:.2f} GiB "
            f"in {elapsed(time.perf_counter() - t0)}",
            flush=True,
        )

    def unload(self):
        if self.data is not None:
            del self.data
            self.data = None

    def read(self, time_idx, pixel_idx):
        if self.data is None:
            raise RuntimeError(f"{self.uid} is not loaded.")
        return np.asarray(
            self.data[np.ix_(time_idx, pixel_idx)],
            dtype=np.float32,
        )

    def summary(self):
        return {
            "corpus": self.corpus_label,
            "region": self.name,
            "file": str(self.filename),
            "pixels": self.n_pixels,
            "epochs": self.n_time,
            "storage_order": self.storage_order,
            "eligible_pixels": int(self.eligible.sum()),
            "eligible_fraction": float(self.eligible.mean()),
            "train_pixels": len(self.split["train"]),
            "val_pixels": len(self.split["val"]),
            "test_pixels": len(self.split["test"]),
            "first_date": np.datetime_as_string(self.dates[0], unit="D"),
            "last_date": np.datetime_as_string(self.dates[-1], unit="D"),
            "duration_years": float(self.duration_years),
            "mean_observations_per_year": float(self.obs_per_year),
            "expected_cache_gib": float(self.expected_cache_gib),
            "scan_seconds": float(self.scan_seconds),
        }


def choose_time_window(dates, rng, window_years, min_epochs):
    dates = np.asarray(dates, dtype="datetime64[D]")
    n_time = len(dates)
    target_days = int(round(window_years * 365.25))

    total_days = int(
        (dates[-1] - dates[0])
        .astype("timedelta64[D]")
        .astype(np.int64)
    )

    if total_days <= target_days:
        return np.arange(n_time, dtype=np.int64)

    latest_start = dates[-1] - np.timedelta64(target_days, "D")
    possible = np.flatnonzero(dates <= latest_start)

    if len(possible) == 0:
        return np.arange(n_time, dtype=np.int64)

    start_idx = int(rng.choice(possible))
    end_date = dates[start_idx] + np.timedelta64(target_days, "D")

    idx = np.flatnonzero(
        (dates >= dates[start_idx]) & (dates <= end_date)
    )

    if len(idx) < min_epochs:
        end_idx = min(n_time, start_idx + min_epochs)
        start_idx = max(0, end_idx - min_epochs)
        idx = np.arange(start_idx, end_idx, dtype=np.int64)

    return idx.astype(np.int64)


def thin_time_indices(
    selected_idx,
    dates,
    rng,
    probability_full,
    probability_target,
    target_obs_per_year,
    min_epochs,
):
    idx = np.asarray(selected_idx, dtype=np.int64)

    if len(idx) <= min_epochs:
        return idx, "full"

    u = rng.random()

    if u < probability_full:
        return idx, "full"

    if u < probability_full + probability_target:
        selected_dates = dates[idx]
        duration_days = max(
            1.0,
            float(
                (selected_dates[-1] - selected_dates[0])
                .astype("timedelta64[D]")
                .astype(np.float64)
            ),
        )
        years = duration_days / 365.25
        target_n = int(round(years * target_obs_per_year)) + 1
        target_n = max(min_epochs, target_n)
        target_n = min(target_n, len(idx))

        if target_n >= len(idx):
            return idx, "full"

        positions = np.linspace(0, len(idx) - 1, target_n)
        positions = np.unique(np.round(positions).astype(np.int64))
        return idx[positions], f"~{target_obs_per_year:g}/yr"

    keep_fraction = float(rng.uniform(0.55, 0.85))
    target_n = max(min_epochs, int(round(len(idx) * keep_fraction)))
    target_n = min(target_n, len(idx))

    if target_n >= len(idx):
        return idx, "full"

    internal = idx[1:-1]
    n_internal = min(len(internal), max(0, target_n - 2))

    if n_internal > 0:
        chosen = rng.choice(internal, size=n_internal, replace=False)
        out = np.sort(
            np.concatenate([
                np.asarray([idx[0]]),
                chosen,
                np.asarray([idx[-1]]),
            ])
        )
    else:
        out = np.asarray([idx[0], idx[-1]], dtype=np.int64)

    return out, "irregular"


def read_pixel_batch(
    region,
    split_name,
    time_idx,
    batch_size,
    rng,
    min_valid_fraction,
):
    pool = region.split[split_name]

    if len(pool) == 0:
        raise RuntimeError(f"No {split_name} pixels in {region.uid}.")

    X_parts = []
    obs_parts = []
    collected = 0

    for _ in range(10):
        if collected >= batch_size:
            break

        needed = batch_size - collected
        candidate_size = max(needed * 2, needed + 32)

        candidate_pixels = rng.choice(
            pool,
            size=candidate_size,
            replace=(len(pool) < candidate_size),
        )

        block = region.read(
            time_idx=time_idx,
            pixel_idx=candidate_pixels,
        ).T

        observed = np.isfinite(block)
        good = observed.mean(axis=1) >= min_valid_fraction

        if not np.any(good):
            continue

        X_parts.append(block[good])
        obs_parts.append(observed[good])
        collected += int(np.sum(good))

    if collected < batch_size:
        raise RuntimeError(
            f"{region.uid}: only {collected} usable samples "
            f"for requested batch {batch_size}."
        )

    X = np.concatenate(X_parts, axis=0)[:batch_size]
    observed = np.concatenate(obs_parts, axis=0)[:batch_size]

    return X, observed


def rereference_each_series(X, observed):
    X = np.asarray(X, dtype=np.float32).copy()

    has_obs = observed.any(axis=1)
    first_idx = np.argmax(observed, axis=1)
    rows = np.arange(X.shape[0])

    reference = np.zeros(X.shape[0], dtype=np.float32)
    reference[has_obs] = X[rows[has_obs], first_idx[has_obs]]

    X = np.where(
        observed,
        X - reference[:, None],
        X,
    )
    return X


def create_ssl_mask(observed, mask_fraction, rng):
    B, T = observed.shape
    mask = np.zeros((B, T), dtype=bool)

    for i in range(B):
        valid = np.flatnonzero(observed[i])
        if len(valid) < 2:
            continue

        u = rng.random()

        if u < 0.50:
            n = max(1, int(round(len(valid) * mask_fraction)))
            chosen = rng.choice(
                valid, size=min(n, len(valid)), replace=False
            )
            mask[i, chosen] = True

        elif u < 0.80:
            n = max(1, int(round(T * mask_fraction)))
            start = int(rng.integers(0, max(1, T - n + 1)))
            candidate = np.arange(start, min(T, start + n))
            candidate = candidate[observed[i, candidate]]
            if len(candidate) > 0:
                mask[i, candidate] = True

        else:
            n = max(
                1,
                int(round(len(valid) * rng.uniform(0.15, 0.35))),
            )
            mask[i, valid[-n:]] = True

        if not mask[i].any():
            mask[i, int(rng.choice(valid))] = True

    return mask


def make_region_batch(
    region,
    split_name,
    batch_size,
    rng,
    args,
    displacement_center,
    displacement_scale,
    allow_thinning,
):
    time_idx = choose_time_window(
        dates=region.dates,
        rng=rng,
        window_years=args.window_years,
        min_epochs=args.min_epochs,
    )

    thinning_mode = "full"

    if allow_thinning:
        time_idx, thinning_mode = thin_time_indices(
            selected_idx=time_idx,
            dates=region.dates,
            rng=rng,
            probability_full=args.full_cadence_prob,
            probability_target=args.target_cadence_prob,
            target_obs_per_year=args.target_obs_per_year,
            min_epochs=args.min_epochs,
        )

    X, original_observed = read_pixel_batch(
        region=region,
        split_name=split_name,
        time_idx=time_idx,
        batch_size=batch_size,
        rng=rng,
        min_valid_fraction=args.min_valid_fraction,
    )

    X = rereference_each_series(X, original_observed)

    X = (X - displacement_center) / displacement_scale

    if args.clip_abs > 0:
        X = np.clip(X, -float(args.clip_abs), float(args.clip_abs))

    X[~original_observed] = 0.0

    ssl_mask = create_ssl_mask(
        observed=original_observed,
        mask_fraction=args.mask_fraction,
        rng=rng,
    )

    model_available = original_observed & (~ssl_mask)

    model_input = X.copy()
    model_input[~model_available] = 0.0

    time_features, _ = build_time_features(
        region.dates[time_idx]
    )

    return {
        "input": model_input.astype(np.float32),
        "target": X.astype(np.float32),
        "original_observed": original_observed,
        "model_available": model_available,
        "ssl_mask": ssl_mask,
        "time_features": time_features,
        "sequence_length": len(time_idx),
        "thinning_mode": thinning_mode,
    }


class MultiRegionInSARTransformer(nn.Module):
    def __init__(
        self,
        time_dim,
        d_model,
        n_heads,
        n_layers,
        ff_dim,
        latent_dim,
        dropout=0.10,
    ):
        super().__init__()

        self.physical_projection = nn.Linear(3, d_model)

        self.time_projection = nn.Sequential(
            nn.Linear(time_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )

        self.embedding_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        displacement,
        time_features,
        original_observed,
        model_available,
    ):
        physical = torch.stack(
            [
                displacement,
                original_observed.to(displacement.dtype),
                model_available.to(displacement.dtype),
            ],
            dim=-1,
        )

        h = (
            self.physical_projection(physical)
            + self.time_projection(time_features)
        )

        h = self.encoder(h)
        prediction = self.decoder(h).squeeze(-1)

        weights = model_available.to(h.dtype).unsqueeze(-1)

        pooled = (
            (h * weights).sum(dim=1)
            / weights.sum(dim=1).clamp_min(1.0)
        )

        embedding = self.embedding_head(pooled)

        return prediction, embedding


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


def batch_to_device(batch, device):
    x = torch.from_numpy(batch["input"]).to(device, non_blocking=True)
    target = torch.from_numpy(batch["target"]).to(device, non_blocking=True)
    original = torch.from_numpy(
        batch["original_observed"]
    ).to(device, non_blocking=True)
    available = torch.from_numpy(
        batch["model_available"]
    ).to(device, non_blocking=True)
    ssl_mask = torch.from_numpy(
        batch["ssl_mask"]
    ).to(device, non_blocking=True)
    tf = torch.from_numpy(
        batch["time_features"]
    ).to(device, non_blocking=True)

    tf = tf.unsqueeze(0).expand(x.shape[0], -1, -1)

    return x, target, original, available, ssl_mask, tf


def huber_loss_from_residual(residual, delta):
    abs_r = torch.abs(residual)

    quadratic = torch.minimum(
        abs_r,
        torch.tensor(
            delta,
            dtype=abs_r.dtype,
            device=abs_r.device,
        ),
    )

    linear = abs_r - quadratic

    return (
        0.5 * quadratic ** 2
        + delta * linear
    ).mean()


def discover_one_corpus(label, root, args):
    files = sorted(Path(root).rglob("*.nc"))

    if len(files) == 0:
        raise RuntimeError(
            f"No .nc files found for {label} in {root}"
        )

    regions = []
    section(f"SCAN CORPUS: {label}")

    for i, fn in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] scanning {fn}", flush=True)

        try:
            region = RegionMeta(
                filename=fn,
                corpus_label=label,
                seed=stable_int(f"{label}|{fn}|split", args.seed),
                prefilter_valid_fraction=args.prefilter_valid_fraction,
                scan_pixel_chunk=args.scan_pixel_chunk,
                split_nx=args.split_nx,
                split_ny=args.split_ny,
            )
        except Exception as exc:
            print(f"  SKIP {fn.name}: {exc}", flush=True)
            continue

        if (
            len(region.split["train"]) == 0
            or len(region.split["val"]) == 0
        ):
            print(
                f"  SKIP {fn.name}: empty train/val split",
                flush=True,
            )
            continue

        regions.append(region)

        print(
            f"  pixels={region.n_pixels:,} | "
            f"epochs={region.n_time} | "
            f"eligible={100*region.eligible.mean():.2f}% | "
            f"cache={region.expected_cache_gib:.2f} GiB",
            flush=True,
        )

    if len(regions) == 0:
        raise RuntimeError(f"No usable regions for corpus {label}")

    return regions


def build_corpora(args):
    parsed = [parse_corpus(x) for x in args.corpus]
    labels = [x[0] for x in parsed]

    if len(labels) != len(set(labels)):
        raise RuntimeError("Corpus labels must be unique.")

    corpora = {}
    for label, root in parsed:
        corpora[label] = discover_one_corpus(
            label=label,
            root=root,
            args=args,
        )

    return corpora


def make_region_batch_counts(regions, n_batches, rng):
    R = len(regions)
    counts = np.zeros(R, dtype=np.int64)

    if n_batches <= 0:
        return counts

    if R >= n_batches:
        chosen = rng.choice(R, size=n_batches, replace=False)
        counts[chosen] = 1
        return counts

    base = n_batches // R
    rem = n_batches % R
    counts[:] = base

    if rem > 0:
        chosen = rng.choice(R, size=rem, replace=False)
        counts[chosen] += 1

    return counts


def train_one_batch(
    model,
    optimizer,
    region,
    device,
    rng,
    args,
    displacement_center,
    displacement_scale,
):
    batch = make_region_batch(
        region=region,
        split_name="train",
        batch_size=args.batch_size,
        rng=rng,
        args=args,
        displacement_center=displacement_center,
        displacement_scale=displacement_scale,
        allow_thinning=True,
    )

    x, target, original, available, ssl_mask, tf = batch_to_device(
        batch, device
    )

    optimizer.zero_grad(set_to_none=True)
    prediction, _ = model(x, tf, original, available)

    n_targets = int(ssl_mask.sum().item())

    if n_targets == 0:
        raise RuntimeError(
            "Batch contains no masked reconstruction targets."
        )

    residual = prediction[ssl_mask] - target[ssl_mask]

    loss = huber_loss_from_residual(
        residual, args.huber_delta
    )

    loss.backward()

    if args.gradient_clip > 0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            args.gradient_clip,
        )

    optimizer.step()

    squared_error = float(
        torch.sum(residual.detach() ** 2).item()
    )

    return {
        "huber_weighted": float(loss.item()) * n_targets,
        "squared_error": squared_error,
        "n_targets": n_targets,
        "sequence_length": batch["sequence_length"],
        "thinning_mode": batch["thinning_mode"],
    }


def train_epoch_balanced(
    model,
    optimizer,
    corpora,
    device,
    rng,
    args,
    displacement_center,
    displacement_scale,
):
    model.train()

    total_huber_weighted = 0.0
    total_squared_error = 0.0
    total_targets = 0
    total_samples = 0
    successful_batches = 0
    failed_batches = 0

    corpus_counts = {label: 0 for label in corpora}

    start = time.perf_counter()

    corpus_order = list(corpora.keys())
    rng.shuffle(corpus_order)

    for label in corpus_order:
        regions = corpora[label]
        counts = make_region_batch_counts(
            regions=regions,
            n_batches=args.batches_per_corpus,
            rng=rng,
        )

        region_order = np.flatnonzero(counts > 0)
        rng.shuffle(region_order)

        print()
        print(
            f"  Corpus {label}: "
            f"{int(counts.sum())} requested batches across "
            f"{int(np.sum(counts > 0))}/{len(regions)} regions",
            flush=True,
        )

        for ridx in region_order:
            region = regions[int(ridx)]
            region.load()

            try:
                for _ in range(int(counts[ridx])):
                    result = None

                    for _attempt in range(args.batch_retry_limit):
                        try:
                            result = train_one_batch(
                                model=model,
                                optimizer=optimizer,
                                region=region,
                                device=device,
                                rng=rng,
                                args=args,
                                displacement_center=displacement_center,
                                displacement_scale=displacement_scale,
                            )
                            break
                        except RuntimeError:
                            result = None

                    if result is None:
                        failed_batches += 1
                        continue

                    successful_batches += 1
                    corpus_counts[label] += 1

                    total_huber_weighted += result["huber_weighted"]
                    total_squared_error += result["squared_error"]
                    total_targets += result["n_targets"]
                    total_samples += args.batch_size

                    if (
                        args.print_every > 0
                        and successful_batches % args.print_every == 0
                    ):
                        h = total_huber_weighted / max(total_targets, 1)
                        r = np.sqrt(
                            total_squared_error / max(total_targets, 1)
                        )
                        print(
                            f"    batch {successful_batches:5d} | "
                            f"{label:20s} | "
                            f"{region.name[:28]:28s} | "
                            f"T={result['sequence_length']:3d} | "
                            f"{result['thinning_mode']:10s} | "
                            f"Huber={h:.6f} | RMSE={r:.6f}",
                            flush=True,
                        )
            finally:
                region.unload()
                gc.collect()

    if device.type == "cuda":
        torch.cuda.synchronize()

    seconds = time.perf_counter() - start

    return {
        "huber_loss": (
            total_huber_weighted / max(total_targets, 1)
        ),
        "rmse_normalized": np.sqrt(
            total_squared_error / max(total_targets, 1)
        ),
        "seconds": seconds,
        "samples_per_second": (
            total_samples / max(seconds, EPS)
        ),
        "successful_batches": successful_batches,
        "failed_batches": failed_batches,
        "corpus_counts": corpus_counts,
    }


def choose_validation_regions(regions, n_batches, rng):
    R = len(regions)

    if R >= n_batches:
        return list(
            rng.choice(R, size=n_batches, replace=False)
        )

    reps = n_batches // R
    rem = n_batches % R
    ids = list(np.repeat(np.arange(R), reps))

    if rem > 0:
        ids.extend(
            list(rng.choice(R, size=rem, replace=False))
        )

    rng.shuffle(ids)
    return [int(x) for x in ids]


def validate_balanced(
    model,
    corpora,
    device,
    args,
    displacement_center,
    displacement_scale,
    seed,
):
    model.eval()
    corpus_rows = []
    start = time.perf_counter()

    with torch.no_grad():
        for label, regions in corpora.items():
            rng = np.random.default_rng(
                stable_int(f"{label}|validation", seed)
            )

            selected = choose_validation_regions(
                regions,
                args.val_batches_per_corpus,
                rng,
            )

            counts = {}
            for i in selected:
                counts[i] = counts.get(i, 0) + 1

            huber_weighted = 0.0
            squared_error = 0.0
            targets = 0
            successes = 0
            failures = 0

            for ridx, n_batches in counts.items():
                region = regions[ridx]
                region.load()

                try:
                    for _ in range(n_batches):
                        try:
                            batch = make_region_batch(
                                region=region,
                                split_name="val",
                                batch_size=args.val_batch_size,
                                rng=rng,
                                args=args,
                                displacement_center=displacement_center,
                                displacement_scale=displacement_scale,
                                allow_thinning=False,
                            )
                        except RuntimeError:
                            failures += 1
                            continue

                        (
                            x,
                            target,
                            original,
                            available,
                            ssl_mask,
                            tf,
                        ) = batch_to_device(batch, device)

                        prediction, _ = model(
                            x, tf, original, available
                        )

                        n_targets = int(ssl_mask.sum().item())
                        if n_targets == 0:
                            failures += 1
                            continue

                        residual = (
                            prediction[ssl_mask]
                            - target[ssl_mask]
                        )

                        loss = huber_loss_from_residual(
                            residual,
                            args.huber_delta,
                        )

                        huber_weighted += (
                            float(loss.item()) * n_targets
                        )
                        squared_error += float(
                            torch.sum(residual ** 2).item()
                        )
                        targets += n_targets
                        successes += 1
                finally:
                    region.unload()
                    gc.collect()

            if targets > 0:
                corpus_huber = huber_weighted / targets
                corpus_rmse = np.sqrt(squared_error / targets)
            else:
                corpus_huber = np.nan
                corpus_rmse = np.nan

            corpus_rows.append({
                "corpus": label,
                "validation_huber_loss": corpus_huber,
                "validation_rmse_normalized": corpus_rmse,
                "validation_rmse_scale_equivalent": (
                    corpus_rmse * displacement_scale
                    if np.isfinite(corpus_rmse)
                    else np.nan
                ),
                "successful_batches": successes,
                "failed_batches": failures,
                "masked_targets": targets,
            })

    if device.type == "cuda":
        torch.cuda.synchronize()

    seconds = time.perf_counter() - start

    finite_huber = [
        r["validation_huber_loss"]
        for r in corpus_rows
        if np.isfinite(r["validation_huber_loss"])
    ]
    finite_rmse = [
        r["validation_rmse_normalized"]
        for r in corpus_rows
        if np.isfinite(r["validation_rmse_normalized"])
    ]

    if not finite_huber:
        raise RuntimeError("Validation produced no valid corpus metrics.")

    return {
        "balanced_huber_loss": float(np.mean(finite_huber)),
        "balanced_rmse_normalized": float(np.mean(finite_rmse)),
        "seconds": seconds,
        "corpus_rows": corpus_rows,
    }


def load_normalization(path):
    with open(path, "r") as f:
        x = json.load(f)

    n = x["normalization"]
    center = float(n.get("center", n.get("median")))
    scale = float(n.get("scale", n.get("robust_std")))

    if not np.isfinite(center):
        raise RuntimeError(f"Invalid normalization center: {center}")
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError(f"Invalid normalization scale: {scale}")

    return center, scale


def build_model_configuration(template_checkpoint):
    template_cfg = dict(template_checkpoint["model"])

    if ARCH_MODE == "baseline":
        return {
            "d_model": int(template_cfg["d_model"]),
            "heads": int(template_cfg["heads"]),
            "layers": int(template_cfg["layers"]),
            "ff_dim": int(template_cfg["ff_dim"]),
            "latent_dim": int(template_cfg["latent_dim"]),
            "dropout": float(template_cfg.get("dropout", 0.10)),
        }

    cfg = {
        "d_model": LARGE_D_MODEL,
        "heads": LARGE_HEADS,
        "layers": LARGE_LAYERS,
        "ff_dim": LARGE_FF_DIM,
        "latent_dim": LARGE_LATENT_DIM,
        "dropout": LARGE_DROPOUT,
    }

    if cfg["d_model"] % cfg["heads"] != 0:
        raise RuntimeError(
            "d_model must be divisible by number of attention heads."
        )

    return cfg


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--corpus",
        action="append",
        required=True,
        help="Repeat: LABEL=/path/to/corpus/root",
    )
    parser.add_argument("--architecture-from", default="", help="Optional trusted original architecture-template .pt; by default use the published InFORM architecture settings")
    parser.add_argument("--normalization-json", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--resume-from",
        default="",
        help=(
            "Optional latest/best checkpoint to resume from. Restores model, "
            "optimizer, scheduler, epoch, best-validation, and early-stop state."
        ),
    )

    parser.add_argument("--scan-pixel-chunk", type=int, default=65536)
    parser.add_argument("--prefilter-valid-fraction", type=float, default=0.50)
    parser.add_argument("--split-nx", type=int, default=10)
    parser.add_argument("--split-ny", type=int, default=10)

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batches-per-corpus", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2048)

    parser.add_argument("--val-batch-size", type=int, default=512)
    parser.add_argument("--val-batches-per-corpus", type=int, default=32)

    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--scheduler-patience", type=int, default=1)
    parser.add_argument("--scheduler-threshold", type=float, default=1e-4)
    parser.add_argument("--minimum-learning-rate", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--huber-delta", type=float, default=1.0)

    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)

    parser.add_argument("--window-years", type=float, default=None)
    parser.add_argument("--min-epochs", type=int, default=24)
    parser.add_argument("--target-obs-per-year", type=float, default=12.0)
    parser.add_argument("--full-cadence-prob", type=float, default=0.40)
    parser.add_argument("--target-cadence-prob", type=float, default=0.40)

    parser.add_argument("--min-valid-fraction", type=float, default=0.90)
    parser.add_argument("--mask-fraction", type=float, default=0.30)
    parser.add_argument("--batch-retry-limit", type=int, default=10)
    parser.add_argument("--clip-abs", type=float, default=10.0)

    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    args = parser.parse_args()
    set_seed(args.seed)

    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{STAGE} training requires a CUDA GPU; supply all dataset paths through --corpus."
        )

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    section(f"{STAGE}: BALANCED MULTI-CORPUS PRETRAINING")

    # A template checkpoint is optional. Architecture settings are published
    # and do not need a locally stored FM-v0 checkpoint.
    if args.architecture_from:
        template_checkpoint = torch.load(
            args.architecture_from, map_location="cpu", weights_only=True
        )
    else:
        sample_dates = np.asarray(["2020-01-01", "2020-01-13"], dtype="datetime64[D]")
        _, inferred_feature_names = build_time_features(sample_dates)
        template_checkpoint = {
            "model": {"d_model":256,"heads":8,"layers":6,"ff_dim":1024,"latent_dim":128,"dropout":0.1},
            "time_feature_names": inferred_feature_names,
            "window_years": 4.0,
        }

    time_feature_names = template_checkpoint["time_feature_names"]
    args.window_years = (
        float(args.window_years)
        if args.window_years is not None
        else float(template_checkpoint.get("window_years", 4.0))
    )

    displacement_center, displacement_scale = load_normalization(
        args.normalization_json
    )

    model_cfg = build_model_configuration(template_checkpoint)

    model = MultiRegionInSARTransformer(
        time_dim=len(time_feature_names),
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["heads"],
        n_layers=model_cfg["layers"],
        ff_dim=model_cfg["ff_dim"],
        latent_dim=model_cfg["latent_dim"],
        dropout=model_cfg["dropout"],
    ).to(device)

    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
        threshold=args.scheduler_threshold,
        threshold_mode="abs",
        min_lr=args.minimum_learning_rate,
    )

    resume_checkpoint = None
    start_epoch = 1
    resumed_from = None

    if args.resume_from:
        resumed_from = str(Path(args.resume_from).expanduser().resolve())
        print("Loading resume checkpoint:", resumed_from, flush=True)
        resume_checkpoint = torch.load(
            resumed_from,
            map_location="cpu",
        )

        if resume_checkpoint.get("stage") != STAGE:
            raise RuntimeError(
                f"Resume checkpoint stage={resume_checkpoint.get('stage')} "
                f"does not match expected {STAGE}."
            )

        ckpt_model_cfg = resume_checkpoint.get("model", {})
        for key, value in model_cfg.items():
            if key in ckpt_model_cfg and ckpt_model_cfg[key] != value:
                raise RuntimeError(
                    f"Architecture mismatch for {key}: "
                    f"checkpoint={ckpt_model_cfg[key]} current={value}"
                )

        model.load_state_dict(resume_checkpoint["state_dict"])
        optimizer.load_state_dict(
            resume_checkpoint["optimizer_state_dict"]
        )
        scheduler.load_state_dict(
            resume_checkpoint["scheduler_state_dict"]
        )

        start_epoch = int(resume_checkpoint["epoch"]) + 1

    print("Architecture mode:", ARCH_MODE)
    print("Architecture template:", args.architecture_from or "built-in published configuration")
    print("Model weights: RANDOM INITIALIZATION")
    print("Model configuration:", model_cfg)
    print("Trainable parameters:", f"{n_params:,}")
    print(
        "Global normalization:",
        f"center={displacement_center:.10f}",
        f"scale={displacement_scale:.10f}",
    )
    print(
        "Normalized clipping:",
        "disabled" if args.clip_abs <= 0 else f"+/-{args.clip_abs:g}",
    )
    print("Learning rate:", args.learning_rate)
    print("GPU:", torch.cuda.get_device_name(0))

    scan_start = time.perf_counter()
    corpora = build_corpora(args)
    scan_seconds = time.perf_counter() - scan_start

    labels = list(corpora.keys())

    summary_rows = [
        r.summary()
        for regions in corpora.values()
        for r in regions
    ]

    pd.DataFrame(summary_rows).to_csv(
        output_root / f"{STAGE_LOWER}_region_summary.csv",
        index=False,
    )

    corpus_overview = []
    total_pixels = 0
    total_eligible = 0
    total_gib = 0.0

    for label, regions in corpora.items():
        pixels = int(sum(r.n_pixels for r in regions))
        eligible = int(sum(r.eligible.sum() for r in regions))
        gib_total = float(sum(r.expected_cache_gib for r in regions))

        total_pixels += pixels
        total_eligible += eligible
        total_gib += gib_total

        corpus_overview.append({
            "corpus": label,
            "regions": len(regions),
            "pixels": pixels,
            "eligible_pixels": eligible,
            "float32_gib": gib_total,
        })

    print()
    print(pd.DataFrame(corpus_overview).to_string(index=False))
    print()
    print("Total corpora:", len(corpora))
    print("Total usable regions:", sum(len(x) for x in corpora.values()))
    print("Total pixels:", f"{total_pixels:,}")
    print("Total eligible pixels:", f"{total_eligible:,}")
    print("Total displacement float32 size:", f"{total_gib:.2f} GiB")
    print("Metadata scan time:", elapsed(scan_seconds))

    expected_batches = len(corpora) * args.batches_per_corpus
    expected_histories = expected_batches * args.batch_size

    section("TRAINING PLAN")
    print("Corpora:", labels)
    print("Batches/corpus/epoch:", args.batches_per_corpus)
    print("Total requested batches/epoch:", expected_batches)
    print("Expected histories/epoch:", f"{expected_histories:,}")
    print("Max epochs:", args.epochs)
    print(
        "Max nominal history exposures:",
        f"{expected_histories * args.epochs:,}",
    )
    print(
        "Model-selection metric:",
        "unweighted mean validation Huber across corpora",
    )

    history = []
    validation_rows = []
    sampling_rows = []

    if resume_checkpoint is not None:
        best_val = float(
            resume_checkpoint.get("best_validation_loss", np.inf)
        )
        best_epoch = int(
            resume_checkpoint.get("best_epoch", -1)
        )
        early_stop_reference = float(
            resume_checkpoint.get(
                "early_stop_reference",
                best_val,
            )
        )
        epochs_without_improvement = int(
            resume_checkpoint.get(
                "epochs_without_improvement",
                0,
            )
        )
        print(
            f"Resuming at epoch {start_epoch}; "
            f"best epoch={best_epoch}; best val={best_val:.9f}; "
            f"current LR={optimizer.param_groups[0]['lr']:.6g}; "
            f"early-stop counter={epochs_without_improvement}",
            flush=True,
        )
    else:
        best_val = np.inf
        best_epoch = -1
        early_stop_reference = np.inf
        epochs_without_improvement = 0

    stopped_early = False

    best_checkpoint = output_root / f"{STAGE_LOWER}_best.pt"
    latest_checkpoint = output_root / f"{STAGE_LOWER}_latest.pt"

    total_training_start = time.perf_counter()

    if start_epoch > args.epochs:
        raise RuntimeError(
            f"Checkpoint is already at epoch {start_epoch - 1}, "
            f"but --epochs={args.epochs}. Set --epochs to a larger final epoch."
        )

    for epoch in range(start_epoch, args.epochs + 1):
        section(f"EPOCH {epoch}/{args.epochs}")

        # Epoch-specific RNG makes resumed epochs reproducible without needing
        # to serialize NumPy RNG state from the earlier run.
        rng = np.random.default_rng(
            args.seed + 2000 + epoch * 100003
        )

        train_result = train_epoch_balanced(
            model=model,
            optimizer=optimizer,
            corpora=corpora,
            device=device,
            rng=rng,
            args=args,
            displacement_center=displacement_center,
            displacement_scale=displacement_scale,
        )

        val_result = validate_balanced(
            model=model,
            corpora=corpora,
            device=device,
            args=args,
            displacement_center=displacement_center,
            displacement_scale=displacement_scale,
            seed=args.seed + 5000,
        )

        current_val = float(
            val_result["balanced_huber_loss"]
        )

        lr_before = float(optimizer.param_groups[0]["lr"])
        scheduler.step(current_val)
        lr_after = float(optimizer.param_groups[0]["lr"])

        if lr_after < lr_before:
            print(
                f"  -> LR reduced: {lr_before:.3e} to {lr_after:.3e}",
                flush=True,
            )

        print()
        print(
            f"Epoch {epoch:02d} | "
            f"train Huber={train_result['huber_loss']:.6f} | "
            f"balanced val Huber={current_val:.6f} | "
            f"train RMSE(norm)={train_result['rmse_normalized']:.6f} | "
            f"balanced val RMSE(norm)="
            f"{val_result['balanced_rmse_normalized']:.6f} | "
            f"time={elapsed(train_result['seconds'])} | "
            f"speed={train_result['samples_per_second']:,.1f} histories/s",
            flush=True,
        )

        history.append({
            "epoch": epoch,
            "learning_rate": lr_after,
            "train_huber_loss": train_result["huber_loss"],
            "train_rmse_normalized": train_result["rmse_normalized"],
            "balanced_val_huber_loss": current_val,
            "balanced_val_rmse_normalized": (
                val_result["balanced_rmse_normalized"]
            ),
            "train_seconds": train_result["seconds"],
            "validation_seconds": val_result["seconds"],
            "samples_per_second": train_result["samples_per_second"],
            "successful_batches": train_result["successful_batches"],
            "failed_batches": train_result["failed_batches"],
        })

        for row in val_result["corpus_rows"]:
            validation_rows.append({
                "epoch": epoch,
                **row,
            })

        for label, count in train_result["corpus_counts"].items():
            sampling_rows.append({
                "epoch": epoch,
                "corpus": label,
                "training_batches": count,
            })

        pd.DataFrame(history).to_csv(
            output_root / f"{STAGE_LOWER}_training_curve.csv",
            index=False,
        )

        pd.DataFrame(validation_rows).to_csv(
            output_root / f"{STAGE_LOWER}_validation_by_corpus.csv",
            index=False,
        )

        pd.DataFrame(sampling_rows).to_csv(
            output_root / f"{STAGE_LOWER}_sampling.csv",
            index=False,
        )

        improved = current_val < best_val
        if improved:
            best_val = current_val
            best_epoch = epoch

        if (
            current_val
            < early_stop_reference - args.early_stopping_min_delta
        ):
            early_stop_reference = current_val
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        checkpoint_payload = {
            "stage": STAGE,
            "pretraining_mode": (
                "balanced_multi_corpus_from_scratch_global_robust_norm"
            ),
            "architecture_mode": ARCH_MODE,
            "architecture_template": str(args.architecture_from) if args.architecture_from else "built-in published configuration",
            "resumed_from": resumed_from,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val,
            "early_stop_reference": early_stop_reference,
            "epochs_without_improvement": epochs_without_improvement,
            "corpora": labels,
            "regions_by_corpus": {
                label: [r.name for r in regions]
                for label, regions in corpora.items()
            },
            "normalization": {
                "center": displacement_center,
                "median": displacement_center,
                "scale": displacement_scale,
                "robust_std": displacement_scale,
                "source_json": str(args.normalization_json),
                "formula": (
                    "(d_reref - global_median) / global_robust_std"
                ),
                "clip_abs": (
                    None if args.clip_abs <= 0
                    else float(args.clip_abs)
                ),
            },
            "time_feature_names": time_feature_names,
            "time_periods_days": TIME_PERIODS_DAYS.tolist(),
            "window_years": args.window_years,
            "target_obs_per_year": args.target_obs_per_year,
            "minimum_valid_fraction": args.min_valid_fraction,
            "prefilter_valid_fraction": args.prefilter_valid_fraction,
            "mask_fraction": args.mask_fraction,
            "loss": {
                "name": "Huber",
                "delta": args.huber_delta,
            },
            "model": model_cfg,
            "parameter_count": n_params,
            "balanced_training": {
                "batches_per_corpus": args.batches_per_corpus,
                "batch_size": args.batch_size,
                "requested_batches_per_epoch": expected_batches,
                "expected_histories_per_epoch": expected_histories,
            },
            "balanced_validation": {
                "batches_per_corpus": args.val_batches_per_corpus,
                "batch_size": args.val_batch_size,
                "selection_metric": (
                    "unweighted mean corpus validation Huber"
                ),
            },
            "created": datetime.now().isoformat(),
        }

        torch.save(checkpoint_payload, latest_checkpoint)

        if improved:
            torch.save(checkpoint_payload, best_checkpoint)
            print(
                f"  -> saved NEW best {STAGE} checkpoint",
                flush=True,
            )

        print(
            f"Early stopping: {epochs_without_improvement}/"
            f"{args.early_stopping_patience}",
            flush=True,
        )

        if (
            args.early_stopping_patience > 0
            and epochs_without_improvement
            >= args.early_stopping_patience
        ):
            print("Early stopping triggered.", flush=True)
            stopped_early = True
            break

    total_training_seconds = (
        time.perf_counter() - total_training_start
    )

    peak_gpu_gib = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    final_summary = {
        "stage": STAGE,
        "architecture_mode": ARCH_MODE,
        "resumed_from": resumed_from,
        "model": model_cfg,
        "parameter_count": n_params,
        "corpora": labels,
        "corpus_overview": corpus_overview,
        "total_pixels": total_pixels,
        "total_eligible_pixels": total_eligible,
        "full_displacement_float32_gib": total_gib,
        "global_normalization_center": displacement_center,
        "global_normalization_scale": displacement_scale,
        "clip_abs": (
            None if args.clip_abs <= 0 else float(args.clip_abs)
        ),
        "batches_per_corpus": args.batches_per_corpus,
        "batch_size": args.batch_size,
        "expected_histories_per_epoch": expected_histories,
        "best_epoch": best_epoch,
        "best_balanced_validation_huber_loss": best_val,
        "stopped_early": stopped_early,
        "metadata_scan_seconds": scan_seconds,
        "training_seconds": total_training_seconds,
        "peak_gpu_memory_gib": peak_gpu_gib,
        "best_checkpoint": str(best_checkpoint),
        "created": datetime.now().isoformat(),
    }

    with open(
        output_root / f"{STAGE_LOWER}_summary.json",
        "w",
    ) as f:
        json.dump(final_summary, f, indent=2)

    section(f"{STAGE} COMPLETED")
    print("Best epoch:", best_epoch)
    print("Best balanced validation Huber:", best_val)
    print("Total training time:", elapsed(total_training_seconds))
    print("Peak GPU memory:", f"{peak_gpu_gib:.2f} GiB")
    print("Best checkpoint:", best_checkpoint)


if __name__ == "__main__":
    main()
