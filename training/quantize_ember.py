#!/usr/bin/env python3
"""Generic dynamic int8 quantizer + validation for an Availtr checkpoint."""
from __future__ import annotations

import argparse, json, os, time
import numpy as np
import torch
from features import FEATURE_DIM
from model import AvailtrV31Ultra, count_params
from train_ember import MemmapData, roc_auc, binary_metrics

def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    m = AvailtrV31Ultra(width=cfg.get("width", 256), hidden=cfg.get("hidden", 1024), mid=cfg.get("mid", 512), dropout=cfg.get("dropout", 0.15))
    m.load_state_dict(ck["model"])
    return m, ck

def evaluate(model, data, idx, batch=8192):
    model.eval(); scores = np.empty(len(idx), dtype=np.float32); t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            x = torch.from_numpy(np.asarray(data.feat[idx[s:s+batch]], dtype=np.float32))
            scores[s:s+len(x)] = torch.sigmoid(model(x)).numpy()
    dt = time.time() - t0
    y = np.asarray(data.lab[idx]).astype(np.int8)
    return binary_metrics(y, scores), dt / max(1, len(idx)) * 1000

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=40000)
    args = ap.parse_args()
    m, ck = load(args.ckpt)
    meta = json.load(open(os.path.join(args.cache, "meta.json"), encoding="utf-8"))
    data = MemmapData(os.path.join(args.cache, "features.f16"), os.path.join(args.cache, "labels.u8"), FEATURE_DIM)
    val_start = int(meta["files"][-4]["offset"])
    rng = np.random.default_rng(20261218)
    take = min(args.sample, data.n - val_start)
    idx = np.sort(rng.choice(np.arange(val_start, data.n), size=take, replace=False))
    res, ms = evaluate(m, data, idx)
    print(f"[fp32] auc={res['auc']:.5f} tpr@1e-3={res['tpr_at_fpr_1e3']:.4f} {ms:.2f} ms/1k", flush=True)
    qm = torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
    resq, msq = evaluate(qm, data, idx)
    print(f"[int8] auc={resq['auc']:.5f} tpr@1e-3={resq['tpr_at_fpr_1e3']:.4f} {msq:.2f} ms/1k", flush=True)
    print(f"[delta] auc {resq['auc']-res['auc']:+.5f} speed x{ms/max(1e-9,msq):.2f}", flush=True)
    torch.save({"model": qm.state_dict(), "config": ck.get("config", {}), "quantized": "dynamic_int8",
                "fp32_auc": res["auc"], "int8_auc": resq["auc"], "fp32_metrics": res, "int8_metrics": resq}, args.out)
    print(f"[save] {args.out} {os.path.getsize(args.out)/1024**2:.1f} MB", flush=True)

if __name__ == "__main__":
    main()
