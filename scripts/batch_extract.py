#!/usr/bin/env python3
"""批量把 theZoo 样本转成 1537 维 EMBER 口径特征。"""
import os, sys, pickle, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, "/home/user/thezoo-work/ember")
from extract_ember import features_of
from features import FEATURE_DIM

BASE = "/home/user/thezoo-work"
EXTRACTED = f"{BASE}/extracted"


def job(args):
    fam, rel = args
    p = os.path.join(EXTRACTED, rel)
    try:
        if os.path.getsize(p) < 64:
            return None
        v = features_of(p)
        if v is None or not np.any(v):
            return None
        return (float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).sum()),
                fam, rel, v.astype(np.float16))
    except Exception:
        return None


def main():
    tasks = []
    for fam in sorted(os.listdir(EXTRACTED)):
        d = os.path.join(EXTRACTED, fam)
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                tasks.append((fam, os.path.relpath(os.path.join(root, f), EXTRACTED)))
    print(f"待处理 {len(tasks)} 个文件", flush=True)

    X, fams, paths = [], [], []
    t0 = time.time()
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, tasks, chunksize=8), 1):
            if r is not None:
                _, fam, rel, v = r
                X.append(v)
                fams.append(fam)
                paths.append(rel)
            if i % 200 == 0:
                print(f"[{i}/{len(tasks)}] 有效 {len(X)}  ({time.time()-t0:.0f}s)", flush=True)

    X = np.stack(X).astype(np.float16)
    print(f"完成：{X.shape}，家族 {len(set(fams))}，耗时 {time.time()-t0:.0f}s")
    np.save(f"{BASE}/ember/thezoo_X.f16.npy", X)
    with open(f"{BASE}/ember/thezoo_meta.pkl", "wb") as fh:
        pickle.dump({"families": fams, "paths": paths, "dim": FEATURE_DIM,
                     "feature_names_layout": "Availtr V3.1 (hist/byteent/general/strings/keywords/header/sections/datadirs/rich/auth/impexp)"},
                    fh, protocol=5)
    print("已保存 thezoo_X.f16.npy + thezoo_meta.pkl")


if __name__ == "__main__":
    main()