# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "h5py", "fsspec", "aiohttp", "requests"]
# ///
"""Build the reduced SEVIR VIL subset described in PROTOCOL section 3.2.

Selection, from the public catalogue only:
- severe storms: STORMEVENTS VIL entries whose event_type is Hail, Tornado or
  Thunderstorm Wind (all of them);
- ordinary storms: RANDOMEVENTS VIL entries whose catalogue maximum reaches the
  convective threshold, sampled without replacement with a fixed seed, in
  proportion to each split.
Splits by date: train before 2019-01-01, validation before 2019-07-01, test after.

Each event is read remotely from the public bucket (HTTP byte ranges, no full
file download), averaged over 3 x 3 pixel blocks (384 -> 128 px, 1 km -> 3 km)
and stored as uint8 with shape (frames=49, 128, 128). Output: one .npy per split
plus an index CSV and a JSON manifest with the selection parameters.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import fsspec
import h5py
import numpy as np
import pandas as pd

BUCKET = "https://sevir.s3.us-west-2.amazonaws.com"
SEVERE = ("Hail", "Tornado", "Thunderstorm Wind")
CONVECTIVE_THRESHOLD = 133  # VIL pixel value, about 3.5 kg m^-2 (SEVIR level 3)
VAL_START, TEST_START = pd.Timestamp("2019-01-01"), pd.Timestamp("2019-07-01")
BLOCK = 3


def split_of(t: pd.Timestamp) -> str:
    if t < VAL_START:
        return "train"
    return "val" if t < TEST_START else "test"


def select(catalog: pd.DataFrame, n_random: int, seed: int) -> pd.DataFrame:
    vil = catalog[catalog.img_type == "vil"].copy()
    vil["time"] = pd.to_datetime(vil.time_utc)
    vil["split"] = vil.time.map(split_of)
    storm = vil.file_name.str.contains("STORMEVENTS")
    severe = vil[storm & vil.event_type.isin(SEVERE)].assign(kind="severe")
    pool = vil[~storm & (vil.data_max >= CONVECTIVE_THRESHOLD) & vil.event_id.isna()]
    share = pool.split.value_counts(normalize=True)
    rng = np.random.default_rng(seed)
    parts = []
    for name, frac in share.items():
        candidates = pool[pool.split == name]
        k = min(len(candidates), round(n_random * frac))
        idx = rng.choice(len(candidates), size=k, replace=False)
        parts.append(candidates.iloc[np.sort(idx)])
    ordinary = pd.concat(parts).assign(kind="ordinary")
    chosen = pd.concat([severe, ordinary])
    return chosen.sort_values(["split", "file_name", "file_index"]).reset_index(drop=True)


def reduce_event(frames: np.ndarray) -> np.ndarray:
    """(384, 384, 49) uint8 -> (49, 128, 128) uint8 by 3 x 3 block means."""
    h, w, t = frames.shape
    x = frames.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK, t).astype(np.float32)
    x = x.mean(axis=(1, 3))
    return np.rint(x).astype(np.uint8).transpose(2, 0, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-random", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="events per split, 0 = all")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_csv(f"{BUCKET}/CATALOG.csv", low_memory=False)
    chosen = select(catalog, a.n_random, a.seed)
    if a.limit:
        chosen = chosen.groupby("split").head(a.limit).reset_index(drop=True)

    side = 384 // BLOCK
    for name, rows in chosen.groupby("split", sort=False):
        arr = np.lib.format.open_memmap(
            a.out / f"vil_{name}.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(rows), 49, side, side),
        )
        start = time.time()
        for i, (file_name, grp) in enumerate(rows.groupby("file_name", sort=False)):
            with (
                fsspec.open(f"{BUCKET}/data/{file_name}", "rb", block_size=2**22) as f,
                h5py.File(f) as h5,
            ):
                ids = h5["id"][:].astype(str)
                pos = {s: j for j, s in enumerate(ids)}
                for k, row in grp.iterrows():
                    j = pos[row.id]
                    arr[rows.index.get_loc(k)] = reduce_event(h5["vil"][j])
            print(
                f"{name}: file {i + 1}, {grp.shape[0]} events, {time.time() - start:.0f}s",
                flush=True,
            )
        arr.flush()

    keep = [
        "id",
        "split",
        "kind",
        "time_utc",
        "event_type",
        "event_id",
        "file_name",
        "file_index",
        "data_max",
        "pct_missing",
    ]
    chosen[keep].to_csv(a.out / "index.csv", index=False)
    manifest = {
        "source": f"{BUCKET}/CATALOG.csv",
        "field": "vil",
        "severe_types": SEVERE,
        "convective_threshold": CONVECTIVE_THRESHOLD,
        "n_random_requested": a.n_random,
        "seed": a.seed,
        "splits": {"val_start": str(VAL_START.date()), "test_start": str(TEST_START.date())},
        "reduction": f"{BLOCK}x{BLOCK} block mean, 384 -> {side} px, uint8 (49, {side}, {side})",
        "counts": chosen.groupby(["split", "kind"])
        .size()
        .unstack(fill_value=0)
        .to_dict(orient="index"),
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
