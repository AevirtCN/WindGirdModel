#!/usr/bin/env python3
"""把 Windows wheel 里的真实原生 PE（.pyd/.dll/.exe，391 个）作为第二组真实锚点，给全部 1537 维模型打分。"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_fp_audit import load_torch, score_all, dist_stats, fp_at, thr_for_fpr, model_table  # noqa: E402

X = np.load(os.path.join(HERE, "win_pe_X.npy")).astype(np.float16)
ok = np.load(os.path.join(HERE, "win_pe_ok.npy"))
pool = json.load(open(os.path.join(HERE, "win_pe_pool.json")))
cls = json.load(open(os.path.join(HERE, "win_pe_cls.json")))
X = X[ok]; pool = [o for o, k in zip(pool, ok) if k]; cls = [c for c, k in zip(cls, ok) if k]
print("winpe n =", len(X), flush=True)

r = json.load(open(os.path.join(HERE, "fp_results.json")))
for key, disp, kind, path, dim in model_table():
    if dim != 1537:
        continue
    model, _ = load_torch(key, path)
    p = score_all(model, X)
    st = dist_stats(p)
    st["fp"] = {str(t): fp_at(p, t) for t in (0.5, 0.7, 0.9, 0.95, 0.99)}
    st["thr"] = {"1e-2": thr_for_fpr(p, 1e-2), "1e-3": thr_for_fpr(p, 1e-3), "1e-4": thr_for_fpr(p, 1e-4)}
    r["models"][key]["slices"]["winpe"] = st
    order = np.argsort(-p)[:20]
    r["models"][key]["winpe_top"] = [{"name": pool[i]["name"], "pkg": pool[i]["cat"].split(":", 1)[1], "size": int(pool[i]["size"]), "managed": cls[i].get("managed"), "score": float(p[i])} for i in order]
    np.save(os.path.join(HERE, f"winpe_scores_{key}.npy"), p)
    print(f"[winpe] {disp:16s} fp@0.5={st['fp']['0.5']['k']}/{st['n']}  fp@0.9={st['fp']['0.9']['k']}  mean={st['mean']:.4f}", flush=True)
    del model

r["slices"]["winpe"] = {"n": int(len(X)), "label": "Windows wheel 原生 PE (.pyd/.dll/.exe, 391)", "dim": 1537}
r["winpe_meta"] = {"names": [o["name"] for o in pool], "pkgs": [o["cat"] for o in pool], "sizes": [o["size"] for o in pool], "managed": [c.get("managed") for c in cls]}
json.dump(r, open(os.path.join(HERE, "fp_results.json"), "w"), ensure_ascii=False, indent=1)
print("done")