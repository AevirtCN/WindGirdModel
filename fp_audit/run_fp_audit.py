#!/usr/bin/env python3
"""WindGird / Availtr 全量误报审计：12 个模型 × 多组良性测试集。

测试集（全部去重：EMBER2024 每周文件的前后两半是同一批文件的重复行，只取前半）：
  w64v  Win64  验证周（最后 4 周）良性      20,000   对 V3.1 族 / V3.2 族(V3.2*、Speedy) 干净；对 Turbo / M1 已被训练见过
  w32v  Win32  验证周（最后 4 周）良性      60,000   同上
  pdfv  PDF    验证周（最后 4 周）良性       2,000   对全部 1537 维模型干净
  pdft  PDF    训练周良性（验证周以外）     24,000   仅对 V3.1 族干净
  v3v   V3_1220 验证集良性（1220 维）       13,154   仅适用于 V3 / V3 mini
  pe    本机真实良性 PE（.NET 程序集）       3,063   对全部 1537 维模型干净（非 EMBER 来源）

用法：python3 fp_audit/run_fp_audit.py
产物：fp_audit/fp_results.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WORK, "training"))

from model import AvailtrV31Ultra  # noqa: E402
from model_v3 import build_v3  # noqa: E402

torch.set_num_threads(2)

# ----------------------------------------------------------------------------- slices
SLICE_META = {
    "w64v": {"label": "Win64 val 良性 (20k)", "dim": 1537},
    "w32v": {"label": "Win32 val 良性 (60k)", "dim": 1537},
    "pdfv": {"label": "PDF val 良性 (2k)", "dim": 1537},
    "pdft": {"label": "PDF train 良性 (24k)", "dim": 1537},
    "v3v": {"label": "V3_1220 val 良性 (13.2k)", "dim": 1220},
    "pe": {"label": "本机真实 PE 良性 (3.1k)", "dim": 1537},
}


def _benign_half_first(feat, lab, files):
    """每个周文件只取前半（去重），筛选标签==0 的行。返回 float16 矩阵。"""
    idx_parts = []
    for f in files:
        o, n = int(f["offset"]), int(f["rows"])
        h = n // 2
        y = np.asarray(lab[o:o + h])
        idx_parts.append(o + np.nonzero(y == 0)[0])
    idx = np.concatenate(idx_parts)
    return np.asarray(feat[idx]).astype(np.float16), idx


def load_slices():
    out = {}
    for cache, pre in (("win64", "w64"), ("win32", "w32"), ("pdf", "pdf")):
        meta = json.load(open(os.path.join(WORK, "cache", cache, "meta.json"), encoding="utf-8"))
        feat = np.load(os.path.join(WORK, "cache", cache, "features.f16"), mmap_mode="r")
        lab = np.load(os.path.join(WORK, "cache", cache, "labels.u8"), mmap_mode="r")
        files = meta["files"]
        xv, _ = _benign_half_first(feat, lab, files[-4:])
        out[pre + "v"] = xv
        if pre == "pdf":
            xt, _ = _benign_half_first(feat, lab, files[:-4])
            out["pdft"] = xt
        print(f"[slice] {pre}v benign unique = {len(xv)}", flush=True)

    # v3_1220 val（1220 维，已 log1p 的缓存；按 train_v3.py 的 val = 最后 val_rows 行）
    meta = json.load(open(os.path.join(WORK, "cache", "v3_1220", "meta.json"), encoding="utf-8"))
    feat = np.load(os.path.join(WORK, "cache", "v3_1220", "features.f16"), mmap_mode="r")
    lab = np.load(os.path.join(WORK, "cache", "v3_1220", "labels.u8"), mmap_mode="r")
    vs = int(meta["train_rows"])
    y = np.asarray(lab[vs:])
    idx = vs + np.nonzero(y == 0)[0]
    out["v3v"] = np.asarray(feat[idx]).astype(np.float16)
    print(f"[slice] v3v benign = {len(out['v3v'])}", flush=True)

    pool = json.load(open(os.path.join(HERE, "pe_pool.json")))
    X = np.load(os.path.join(HERE, "pe_X.npy")).astype(np.float16)
    ok = np.load(os.path.join(HERE, "pe_ok.npy"))
    out["pe"] = X[ok]
    out["_pe_names"] = [o["name"] for o, k in zip(pool, ok) if k]
    out["_pe_paths"] = [o["path"] for o, k in zip(pool, ok) if k]
    out["_pe_cats"] = [o["cat"] for o, k in zip(pool, ok) if k]
    out["_pe_sizes"] = [o["size"] for o, k in zip(pool, ok) if k]
    print(f"[slice] pe benign = {len(out['pe'])}", flush=True)
    return out


# ----------------------------------------------------------------------------- models
def load_torch(name, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if ck.get("quantized") == "dynamic_int8":
        dim = int(cfg.get("dim", 1537))
        if dim == 1220:
            m = build_v3(cfg.get("kind", "base"))
        else:
            m = AvailtrV31Ultra(width=cfg.get("width", 256), hidden=cfg.get("hidden", 1024), mid=cfg.get("mid", 512), dropout=cfg.get("dropout", 0.15))
        base = m
        m = torch.quantization.quantize_dynamic(base, {torch.nn.Linear}, dtype=torch.qint8)
        m.load_state_dict(ck["model"])
        m.eval()
        return m, dim
    dim = int(cfg.get("dim", 1537))
    if dim == 1220:
        m = build_v3(cfg.get("kind", "base"))
    else:
        m = AvailtrV31Ultra(width=cfg.get("width", 256), hidden=cfg.get("hidden", 1024), mid=cfg.get("mid", 512), dropout=cfg.get("dropout", 0.15))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, dim


def model_table():
    E = os.path.join(WORK, "models", "ember")
    V = os.path.join(WORK, "models", "v3")
    rows = [
        ("v3", "V3", "pt", os.path.join(V, "v3_best.pt"), 1220),
        ("v3_int8", "V3 int8", "int8", os.path.join(V, "v3_int8.pt"), 1220),
        ("v3_mini", "V3 mini", "pt", os.path.join(V, "v3_mini_best.pt"), 1220),
        ("v3_mini_int8", "V3 mini int8", "int8", os.path.join(V, "v3_mini_int8.pt"), 1220),
        ("v3.1_ultra", "V3.1 Ultra", "pt", os.path.join(E, "v3.1_ultra_best.pt"), 1537),
        ("v3.1_max", "V3.1 Max", "pt", os.path.join(E, "v3.1_max_best.pt"), 1537),
        ("v3.1", "V3.1", "pt", os.path.join(E, "v3.1_best.pt"), 1537),
        ("v3.1_lite", "V3.1 Lite", "pt", os.path.join(E, "v3.1_lite_best.pt"), 1537),
        ("v3.1_lite_int8", "V3.1 Lite int8", "int8", os.path.join(E, "v3.1_lite_int8.pt"), 1537),
        ("v3.2_ultra", "V3.2 Ultra", "pt", os.path.join(E, "v3.2_ultra_best.pt"), 1537),
        ("v3.2_max_init", "V3.2 Max(init)", "pt", os.path.join(E, "v3.2_max_init_best.pt"), 1537),
        ("v3.2_max", "V3.2 Max", "pt", os.path.join(E, "v3.2_max_best.pt"), 1537),
        ("v3.2", "V3.2", "pt", os.path.join(E, "v3.2_best.pt"), 1537),
        ("v3.2_turbo", "V3.2 Turbo", "pt", os.path.join(E, "v3.2_turbo_best.pt"), 1537),
        ("v3.2_speedy", "V3.2 Speedy", "pt", os.path.join(E, "v3.2_speedy_best.pt"), 1537),
        ("v3.2_speedy_int8", "V3.2 Speedy int8", "int8", os.path.join(E, "v3.2_speedy_int8.pt"), 1537),
        ("m1", "M1", "pt", os.path.join(E, "m1_best.pt"), 1537),
        ("m1_int8", "M1 int8", "int8", os.path.join(E, "m1_int8.pt"), 1537),
    ]
    return rows


# ----------------------------------------------------------------------------- scoring
@torch.no_grad()
def score_all(model, x, batch=8192):
    out = np.empty(len(x), dtype=np.float32)
    for s in range(0, len(x), batch):
        part = torch.from_numpy(np.asarray(x[s:s + batch], dtype=np.float32))
        out[s:s + batch] = torch.sigmoid(model(part)).numpy().reshape(-1)
    return out


def dist_stats(p):
    return {
        "n": int(len(p)), "mean": float(p.mean()), "median": float(np.median(p)),
        "p90": float(np.quantile(p, 0.9)), "p99": float(np.quantile(p, 0.99)),
        "p999": float(np.quantile(p, 0.999)), "max": float(p.max()),
    }


def fp_at(p, thr):
    k = int((p >= thr).sum())
    return {"k": k, "rate": float(k / len(p))}


def thr_for_fpr(p, max_fpr):
    """返回达到 benign FPR <= max_fpr 所需的最小阈值。"""
    s = np.sort(p)[::-1]
    allowed = int(np.floor(max_fpr * len(p)))
    if allowed >= len(s):
        return float(p.min())
    # 允许 allowed 个良性样本 >= thr；第 allowed+1 个最大分数的下一档
    thr = float(s[allowed])
    return thr


def main():
    S = load_slices()
    out = {"slices": {k: {"n": int(len(v)), **SLICE_META[k]} for k, v in S.items() if not k.startswith("_")}}
    models_res = {}
    t_all = time.time()
    for key, disp, kind, path, dim in model_table():
        t0 = time.time()
        model, mdim = load_torch(key, path)
        assert mdim == dim, (key, mdim, dim)
        mres = {"display": disp, "kind": kind, "dim": dim, "ckpt": os.path.relpath(path, WORK), "slices": {}}
        for sk in ["w64v", "w32v", "pdfv", "pdft", "pe"] if dim == 1537 else ["v3v"]:
            x = S[sk]
            p = score_all(model, x)
            st = dist_stats(p)
            st["fp"] = {str(t): fp_at(p, t) for t in (0.5, 0.7, 0.9, 0.95, 0.99)}
            st["thr"] = {"1e-2": thr_for_fpr(p, 1e-2), "1e-3": thr_for_fpr(p, 1e-3), "1e-4": thr_for_fpr(p, 1e-4)}
            mres["slices"][sk] = st
            if sk == "pe":
                order = np.argsort(-p)[:20]
                mres["pe_top"] = [{"name": S["_pe_names"][i], "cat": S["_pe_cats"][i], "size": S["_pe_sizes"][i],
                                   "score": float(p[i])} for i in order]
                np.save(os.path.join(HERE, f"pe_scores_{key}.npy"), p)
            if sk in ("w64v", "w32v", "pdfv"):
                np.save(os.path.join(HERE, f"scores_{sk}_{key}.npy"), p)
        models_res[key] = mres
        sl = mres["slices"]
        tag = ", ".join(f"{k} fp@0.5={v['fp']['0.5']['k']}/{v['n']}" for k, v in sl.items())
        print(f"[audit] {disp:16s} done {time.time() - t0:.0f}s  {tag}", flush=True)
        del model
    out["models"] = models_res
    out["pe_meta"] = {"names": S["_pe_names"], "cats": S["_pe_cats"], "sizes": S["_pe_sizes"], "paths": S["_pe_paths"]}
    json.dump(out, open(os.path.join(HERE, "fp_results.json"), "w"), ensure_ascii=False, indent=1)
    print(f"[audit] ALL DONE {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()