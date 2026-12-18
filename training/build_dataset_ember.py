#!/usr/bin/env python3
"""EMBER2024 JSONL -> float16 memmap feature cache (1537-d Availtr features).

Processes one weekly JSONL per task; writes shards then concatenates in
filename order so the last N files remain a time-based validation split.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from features import FEATURE_DIM


def process_file(args: tuple[str, str]) -> dict:
    path, shard_dir = args
    import features as F

    t0 = time.time()
    name = os.path.splitext(os.path.basename(path))[0]
    feat_path = os.path.join(shard_dir, name + ".feat.npy")
    lab_path = os.path.join(shard_dir, name + ".lab.npy")
    if os.path.exists(feat_path) and os.path.exists(lab_path):
        arr = np.load(feat_path, mmap_mode="r")
        lab = np.load(lab_path, mmap_mode="r")
        return {"file": os.path.basename(path), "shard": name, "rows": int(arr.shape[0]),
                "pos": int(lab.sum()), "bad": 0, "sec": 0.0, "cached": True}

    feats: list[np.ndarray] = []
    labels: list[int] = []
    bad = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            try:
                feats.append(F.featurize(rec))
            except Exception:
                bad += 1
                continue
            labels.append(1 if int(rec.get("label") or 0) == 1 else 0)

    if not feats:
        return {"file": os.path.basename(path), "rows": 0, "pos": 0, "bad": bad, "sec": 0.0}

    arr = np.asarray(feats, dtype=np.float16)
    lab = np.asarray(labels, dtype=np.uint8)
    np.save(feat_path, arr)
    np.save(lab_path, lab)
    return {"file": os.path.basename(path), "shard": name, "rows": int(arr.shape[0]),
            "pos": int(lab.sum()), "bad": bad, "sec": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="reuse existing shards if present")
    args = ap.parse_args()

    shards = os.path.join(args.out, "shards")
    os.makedirs(shards, exist_ok=True)
    files = sorted(os.path.join(args.root, f) for f in os.listdir(args.root) if f.endswith(".jsonl"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no jsonl files in {args.root}")

    print(f"[build] files={len(files)} dim={FEATURE_DIM} workers={args.workers} out={args.out}", flush=True)
    total_bytes = sum(os.path.getsize(f) for f in files)
    print(f"[build] source size = {total_bytes / 1024 ** 3:.2f} GiB", flush=True)

    t0 = time.time()
    results: list[dict] = []
    with Pool(processes=args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(process_file, [(f, shards) for f in files]), 1):
            results.append(res)
            print(
                f"[build] {i}/{len(files)} {res['file']} rows={res['rows']} pos={res['pos']} "
                f"bad={res['bad']} {res.get('sec', 0)}s elapsed={time.time() - t0:.0f}s",
                flush=True,
            )
            if i % 4 == 0 or i == len(files):
                partial = sorted([r for r in results if r.get("rows", 0) > 0], key=lambda r: r["file"])
                with open(os.path.join(args.out, "progress.json"), "w", encoding="utf-8") as pf:
                    json.dump({"done": i, "total": len(files),
                               "rows": sum(r["rows"] for r in partial),
                               "pos": sum(r["pos"] for r in partial)}, pf)

    results = sorted([r for r in results if r.get("rows", 0) > 0], key=lambda r: r["file"])
    n_total = sum(r["rows"] for r in results)
    feat_path = os.path.join(args.out, "features.f16")
    lab_path = os.path.join(args.out, "labels.u8")
    fm = np.lib.format.open_memmap(feat_path, mode="w+", dtype=np.float16, shape=(n_total, FEATURE_DIM))
    lm = np.lib.format.open_memmap(lab_path, mode="w+", dtype=np.uint8, shape=(n_total,))
    offset = 0
    for r in results:
        sf = np.load(os.path.join(shards, r["shard"] + ".feat.npy"))
        sl = np.load(os.path.join(shards, r["shard"] + ".lab.npy"))
        n = sf.shape[0]
        fm[offset:offset + n] = sf
        lm[offset:offset + n] = sl
        r["offset"] = offset
        offset += n
        if not args.resume:
            os.remove(os.path.join(shards, r["shard"] + ".feat.npy"))
            os.remove(os.path.join(shards, r["shard"] + ".lab.npy"))
    fm.flush()
    lm.flush()
    del fm, lm

    meta = {
        "dim": FEATURE_DIM,
        "total": int(n_total),
        "positive": int(sum(r["pos"] for r in results)),
        "files": results,
        "source_root": os.path.abspath(args.root),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[build] done total={n_total} pos={meta['positive']} "
          f"({meta['positive'] / max(1, n_total):.1%}) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()