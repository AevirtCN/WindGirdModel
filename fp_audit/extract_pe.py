#!/usr/bin/env python3
"""提取本机良性 PE 文件（.NET 程序集等）的 1537 维 EMBER2024 特征。"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "training"))
from extract_ember import features_of  # noqa: E402

pool = json.load(open(os.path.join(HERE, "pe_pool.json")))
n = len(pool)
X = np.zeros((n, 1537), dtype=np.float32)
ok = np.zeros(n, dtype=bool)
is_pe = np.zeros(n, dtype=np.int8)
t0 = time.time()
for i, o in enumerate(pool):
    try:
        v = features_of(o["path"])
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X[i] = v
        is_pe[i] = 1 if v[514] > 0.5 else 0
        ok[i] = True
    except Exception as e:
        print("ERR", o["path"], e, flush=True)
    if (i + 1) % 100 == 0:
        print(f"[fp-extract] {i + 1}/{n} ok={int(ok.sum())} is_pe={int(is_pe.sum())} {time.time() - t0:.0f}s", flush=True)
np.save(os.path.join(HERE, "pe_X.npy"), X)
np.save(os.path.join(HERE, "pe_ok.npy"), ok)
np.save(os.path.join(HERE, "pe_is_pe.npy"), is_pe)
print(f"[fp-extract] done ok={int(ok.sum())} is_pe={int(is_pe.sum())} {time.time() - t0:.0f}s", flush=True)